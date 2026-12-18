import { useEffect, useMemo, useRef, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { summarize, wilson, type Analysis, type AnalysisSummary, type RepResult, type SimSpec } from '../../../lib/lmm/montecarlo';
import { runMonteCarlo, type MonteCarloHandle } from '../../../lib/lmm/mcClient';

/**
 * The simulation arena: one data-generating process, several analyses of every simulated dataset, side by side.
 * Pages configure it with a starting design, the analyses to compare and the sliders to expose; the reader runs it
 * and sees, for each analysis, how often it rejects H0 (false positives when the true effect is 0, power
 * otherwise), whether its estimates are biased, and whether its standard errors and intervals are honest.
 *
 *   <SimulationArena client:visible
 *     spec={{ nSubj: 30, nItem: 20, reps: 1, layout: 'within', beta: [500, 0],
 *             subj: { int: 60, slope: 40, cor: 0 }, item: { int: 40, slope: 30, cor: 0 }, sigma: 100 }}
 *     analyses={[{ id: 'max', label: 'Maximal', kind: 'lmer', formula: 'y ~ c + (1 + c | subj) + (1 + c | item)' }, ...]}
 *     controls={['nSubj', 'nItem', 'effect', 'subj.slope', 'item.slope']} />
 */

export type ControlKey =
  | 'nSubj'
  | 'nItem'
  | 'reps'
  | 'effect'
  | 'subj.int'
  | 'subj.slope'
  | 'subj.cor'
  | 'item.int'
  | 'item.slope'
  | 'item.cor'
  | 'sigma';

interface ControlDef {
  label: string;
  min: number;
  max: number;
  step: number;
  unit?: string;
  get: (s: SimSpec) => number;
  set: (s: SimSpec, v: number) => SimSpec;
}

const CONTROLS: Record<ControlKey, ControlDef> = {
  nSubj: { label: 'Participants', min: 4, max: 80, step: 2, get: (s) => s.nSubj, set: (s, v) => ({ ...s, nSubj: v }) },
  nItem: { label: 'Items', min: 2, max: 60, step: 2, get: (s) => s.nItem, set: (s, v) => ({ ...s, nItem: v }) },
  reps: { label: 'Trials per cell', min: 1, max: 40, step: 1, get: (s) => s.reps, set: (s, v) => ({ ...s, reps: v }) },
  effect: { label: 'True effect', min: 0, max: 100, step: 5, unit: 'ms', get: (s) => s.beta[1], set: (s, v) => ({ ...s, beta: [s.beta[0], v] }) },
  'subj.int': { label: 'Participant intercept SD', min: 0, max: 150, step: 5, unit: 'ms', get: (s) => s.subj.int, set: (s, v) => ({ ...s, subj: { ...s.subj, int: v } }) },
  'subj.slope': { label: 'Participant slope SD', min: 0, max: 120, step: 5, unit: 'ms', get: (s) => s.subj.slope, set: (s, v) => ({ ...s, subj: { ...s.subj, slope: v } }) },
  'subj.cor': { label: 'Participant intercept–slope r', min: -0.9, max: 0.9, step: 0.1, get: (s) => s.subj.cor, set: (s, v) => ({ ...s, subj: { ...s.subj, cor: v } }) },
  'item.int': { label: 'Item intercept SD', min: 0, max: 150, step: 5, unit: 'ms', get: (s) => s.item.int, set: (s, v) => ({ ...s, item: { ...s.item, int: v } }) },
  'item.slope': { label: 'Item slope SD', min: 0, max: 120, step: 5, unit: 'ms', get: (s) => s.item.slope, set: (s, v) => ({ ...s, item: { ...s.item, slope: v } }) },
  'item.cor': { label: 'Item intercept–slope r', min: -0.9, max: 0.9, step: 0.1, get: (s) => s.item.cor, set: (s, v) => ({ ...s, item: { ...s.item, cor: v } }) },
  sigma: { label: 'Residual SD', min: 20, max: 250, step: 10, unit: 'ms', get: (s) => s.sigma, set: (s, v) => ({ ...s, sigma: v }) },
};

const pct = (v: number, d = 1) => (Number.isFinite(v) ? `${(100 * v).toFixed(d)}%` : '–');
const num = (v: number, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');

interface RunState {
  key: string;
  spec: SimSpec;
  nsim: number;
  results: (RepResult[] | undefined)[];
  done: number;
  running: boolean;
  started: number;
  elapsed: number;
  error?: string;
}

export default function SimulationArena(props: {
  spec: SimSpec;
  analyses: Analysis[];
  controls?: ControlKey[];
  /** Choices for the number of simulated experiments. */
  nsimOptions?: number[];
  alpha?: number;
  seed?: number;
}) {
  const { analyses, controls = [], alpha = 0.05, seed = 1 } = props;
  const nsimOptions = props.nsimOptions ?? [100, 250, 500, 1000];
  const [spec, setSpec] = useState<SimSpec>(props.spec);
  const [nsim, setNsim] = useState(nsimOptions[1] ?? nsimOptions[0]);
  const [run, setRun] = useState<RunState | null>(null);
  const handle = useRef<MonteCarloHandle | null>(null);
  const buffer = useRef<RunState | null>(null);

  useEffect(() => () => handle.current?.cancel(), []);

  const specKey = JSON.stringify(spec);
  const stale = run !== null && run.key !== specKey;

  const start = () => {
    handle.current?.cancel();
    const state: RunState = { key: specKey, spec, nsim, results: new Array(nsim), done: 0, running: true, started: performance.now(), elapsed: 0 };
    buffer.current = state;
    setRun({ ...state });
    let pending = false;
    const flush = () => {
      pending = false;
      const b = buffer.current;
      if (b) setRun({ ...b, results: [...b.results], elapsed: performance.now() - b.started });
    };
    const schedule = () => {
      if (!pending) {
        pending = true;
        setTimeout(flush, 150);
      }
    };
    handle.current = runMonteCarlo({
      spec,
      analyses,
      nsim,
      seed,
      onResult: (i, res) => {
        state.results[i] = res;
        state.done++;
        schedule();
      },
      onDone: () => {
        state.running = false;
        flush();
      },
      onError: (message) => {
        state.running = false;
        state.error = message;
        flush();
      },
    });
  };

  const stop = () => {
    handle.current?.cancel();
    if (buffer.current) buffer.current.running = false;
    setRun((r) => (r ? { ...r, running: false } : r));
  };

  const truth = run ? run.spec.beta[1] : spec.beta[1];
  const powerMode = truth !== 0;
  const summaries: AnalysisSummary[] | null = useMemo(() => {
    if (!run || run.done === 0) return null;
    return summarize(analyses, run.results.filter((r): r is RepResult[] => !!r), run.spec.beta[1], alpha);
  }, [run, analyses, alpha]);

  const nObs = useMemo(() => {
    const perPair = spec.nItem > 0 ? spec.nSubj * spec.nItem * spec.reps : spec.nSubj * 2 * spec.reps;
    return perPair;
  }, [spec]);

  return (
    <div className="arena">
      {controls.length > 0 && (
        <div className="demo-controls">
          {controls.map((k) => {
            const c = CONTROLS[k];
            return (
              <Slider
                key={k}
                label={c.label}
                value={c.get(spec)}
                min={c.min}
                max={c.max}
                step={c.step}
                unit={c.unit}
                format={(v) => (c.step < 1 ? v.toFixed(1) : String(v))}
                onChange={(v) => setSpec((s) => c.set(s, v))}
              />
            );
          })}
        </div>
      )}
      <div className="demo-readout">
        <span>
          Design: <b>{spec.nSubj}</b> participants{spec.nItem > 0 && <> × <b>{spec.nItem}</b> items</>}, <b>{nObs}</b> observations
          per experiment
        </span>
        <span>
          True effect: <b>{spec.beta[1]}</b> ms {spec.beta[1] === 0 ? '(H0 true: rejections are false positives)' : '(rejections are hits: power)'}
        </span>
      </div>

      <div className="arena-run">
        <Segmented
          label="Simulated experiments"
          options={nsimOptions.map((n) => ({ value: String(n), label: String(n) }))}
          value={String(nsim)}
          onChange={(v) => setNsim(Number(v))}
        />
        <div className="arena-buttons">
          {run?.running ? (
            <button type="button" className="demo-button" onClick={stop}>
              Stop
            </button>
          ) : (
            <button type="button" className="demo-button arena-go" onClick={start}>
              {run ? 'Run again' : 'Run the simulation'}
            </button>
          )}
          {run && (
            <span className="arena-progress" aria-live="polite">
              <progress max={run.nsim} value={run.done} /> {run.done} / {run.nsim} experiments · {(run.elapsed / 1000).toFixed(1)} s
              {!run.running && run.done < run.nsim && ' (stopped)'}
            </span>
          )}
        </div>
      </div>
      {run?.error && <p className="demo-note">The simulation stopped with an error: {run.error}</p>}
      {stale && <p className="demo-note arena-stale">The settings changed since the last run: the results below are for the old settings. Run again to update them.</p>}

      <div className={stale ? 'arena-results is-stale' : 'arena-results'}>
        <RatePlot analyses={analyses} summaries={summaries} alpha={alpha} powerMode={powerMode} />
        {summaries && <ResultsTable analyses={analyses} summaries={summaries} truth={truth} powerMode={powerMode} alpha={alpha} />}
      </div>
    </div>
  );
}

function RatePlot(props: { analyses: Analysis[]; summaries: AnalysisSummary[] | null; alpha: number; powerMode: boolean }) {
  const { analyses, summaries, alpha, powerMode } = props;
  const W = 680;
  const rowH = 34;
  const m = { top: 26, right: 24, bottom: 40, left: 210 };
  const H = m.top + rowH * analyses.length + m.bottom;
  const his = summaries?.map((s) => wilson(s.rejectRate, s.n)[1]) ?? [];
  const xmax = powerMode ? 1 : Math.min(1, Math.max(0.2, Math.ceil((Math.max(0, ...his) + 0.02) * 10) / 10));
  const sx = linearScale([0, xmax], [m.left, W - m.right]);
  const ticks = niceTicks(0, xmax, 5);
  const ref = powerMode ? 0.8 : alpha;
  const y = (j: number) => m.top + rowH * (j + 0.5);
  return (
    <svg
      className="demo-plot"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={powerMode ? 'Power of each analysis with 95% intervals' : 'False-positive rate of each analysis with 95% intervals'}
    >
      {ticks.map((v) => (
        <g key={v}>
          <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
          <text x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
        {powerMode ? 'Power: proportion of experiments with p < ' + alpha : 'False-positive rate: proportion of experiments with p < ' + alpha}
      </text>
      <line x1={sx(ref)} x2={sx(ref)} y1={m.top - 6} y2={H - m.bottom} stroke="var(--c-decide)" strokeWidth={1.5} strokeDasharray="4 3" />
      <text x={sx(ref)} y={m.top - 10} className="tick" textAnchor="middle">
        {powerMode ? '80% power' : `nominal ${Math.round(alpha * 100)}%`}
      </text>
      {analyses.map((a, j) => {
        const s = summaries?.find((x) => x.id === a.id);
        const [lo, hi] = s && s.n ? wilson(s.rejectRate, s.n) : [NaN, NaN];
        const inflated = !powerMode && s && s.n >= 20 && lo > alpha;
        return (
          <g key={a.id}>
            <title>
              {s && s.n
                ? `${a.label}: ${pct(s.rejectRate)} (95% interval ${pct(lo)} to ${pct(hi)}), ${s.n} experiments`
                : `${a.label}: not run yet`}
            </title>
            <rect x={0} y={y(j) - rowH / 2} width={W} height={rowH} fill="transparent" />
            <text x={m.left - 12} y={y(j) + 4} className="tick arena-label" textAnchor="end">
              {a.label}
            </text>
            {s && s.n > 0 && (
              <>
                <line x1={sx(lo)} x2={sx(Math.min(hi, xmax))} y1={y(j)} y2={y(j)} stroke="var(--text-muted)" strokeWidth={2} strokeLinecap="round" />
                <circle cx={sx(Math.min(s.rejectRate, xmax))} cy={y(j)} r={6} fill={inflated ? 'var(--c-pitfall)' : 'var(--accent)'} stroke="var(--bg-elev)" strokeWidth={2} />
                {(() => {
                  // Value label right of the interval. If the long flag does not fit, fall back to a short
                  // one, then to the value alone, and only then to the left of the interval.
                  const right = sx(Math.min(hi, xmax)) + 8;
                  const options = inflated
                    ? [`${pct(s.rejectRate)} · too many false positives`, `${pct(s.rejectRate)} · too many`, pct(s.rejectRate)]
                    : [pct(s.rejectRate)];
                  const fitting = options.find((t) => right + t.length * 6.2 <= W - 4);
                  const fits = fitting !== undefined;
                  const text = fitting ?? options[options.length - 1];
                  return (
                    <text x={fits ? right : sx(lo) - 8} y={y(j) + 4} className="tick" textAnchor={fits ? 'start' : 'end'}>
                      {text}
                    </text>
                  );
                })()}
              </>
            )}
          </g>
        );
      })}
      {!summaries && (
        <text x={(m.left + W - m.right) / 2} y={m.top + (rowH * analyses.length) / 2} className="label" textAnchor="middle">
          Press “Run the simulation” to analyse simulated experiments with each method.
        </text>
      )}
    </svg>
  );
}

function ResultsTable(props: { analyses: Analysis[]; summaries: AnalysisSummary[]; truth: number; powerMode: boolean; alpha: number }) {
  const { analyses, summaries, truth, powerMode } = props;
  return (
    <div className="arena-table-wrap">
      <table className="demo-table arena-table">
        <thead>
          <tr>
            <th>Analysis</th>
            <th>{powerMode ? 'Power' : 'False positives'}</th>
            <th>Mean estimate (truth {truth})</th>
            <th>SD of estimates</th>
            <th>Mean reported SE</th>
            <th>95% CI coverage</th>
            <th>Singular fits</th>
          </tr>
        </thead>
        <tbody>
          {summaries.map((s) => (
            <tr key={s.id}>
              <td>{s.label}</td>
              <td>
                {pct(s.rejectRate)} <span className="arena-se">± {pct(1.96 * s.rejectSE)}</span>
              </td>
              <td>{num(s.meanEstimate)}</td>
              <td>{num(s.sdEstimate)}</td>
              <td className={s.n >= 50 && s.meanSE < 0.85 * s.sdEstimate ? 'arena-warn' : undefined}>{num(s.meanSE)}</td>
              <td className={s.n >= 50 && wilson(s.coverage, s.n)[1] < 0.95 ? 'arena-warn' : undefined}>{pct(s.coverage)}</td>
              <td>{Number.isFinite(s.singularRate) && s.singularRate > 0 ? pct(s.singularRate, 0) : '–'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {summaries.map((s) => {
        const a = analyses.find((x) => x.id === s.id);
        if (!a || a.kind !== 'select' || !s.choiceRates) return null;
        return (
          <p className="demo-note" key={s.id}>
            <b>{s.label}</b> ended at:{' '}
            {s.choiceRates.map((r, f) => `${a.names?.[f] ?? `model ${f + 1}`} ${pct(r, 0)}`).join(' · ')}
          </p>
        );
      })}
      {summaries.some((s) => s.failed > 0) && (
        <p className="demo-note">
          Fits that failed to converge are left out:{' '}
          {summaries
            .filter((s) => s.failed > 0)
            .map((s) => `${s.label} ${s.failed}`)
            .join(', ')}
          .
        </p>
      )}
      <p className="demo-note">
        An honest method has a mean reported SE close to the SD of its estimates and covers the truth in about 95% of
        experiments. Values in red fall clearly short (beyond Monte Carlo noise). The ± is the Monte Carlo uncertainty (95%)
        of the rate: run more experiments to shrink it.
      </p>
    </div>
  );
}
