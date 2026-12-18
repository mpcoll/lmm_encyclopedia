import { useMemo, useState } from 'react';
import { Segmented, Slider, linearScale, niceTicks } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { wilson } from '../../../lib/lmm/montecarlo';
import { acfWithin } from '../../../lib/lmm/autocorr';
import { useChunkedRuns } from '../estimation/useChunkedRuns';
import { autocorrLayout, simulateAutocorr, type AutocorrSpec, type Order } from './autocorrsim';
import { Scatter, r1 } from './plots';

/**
 * Serial dependence between trials: the ACF of the conditional residuals pooled within participants, residuals over
 * time for a few participants, and a small live Monte Carlo of false-positive rates for a randomized condition, a
 * condition in blocks, and a time trend, when the noise is AR(1) but the model assumes independent trials.
 */
const S = 16;
const T = 40;
const NSIM = 100;

interface Row {
  cInt: number;
  cSlope: number;
  trialInt: number;
}

export default function AutocorrDemo() {
  const [phi, setPhi] = useState(0.5);
  const [order, setOrder] = useState<Order>('blocks');
  const [seed, setSeed] = useState(1);
  const [mcKey, setMcKey] = useState('');
  const spec: AutocorrSpec = { subjects: S, trials: T, phi, order };
  const key = `${phi}-${order}`;

  const layout = useMemo(() => autocorrLayout(spec), [order]); // eslint-disable-line react-hooks/exhaustive-deps
  const models = useMemo(() => {
    const d = { ...layout, y: new Array(S * T).fill(0) };
    return {
      int: LmerModel.fromDesign(buildDesign('y ~ c + trial + (1 | subj)', d), true),
      slope: LmerModel.fromDesign(buildDesign('y ~ c + trial + (1 + c | subj)', d), true),
    };
  }, [layout]);

  const one = useMemo(() => {
    const y = simulateAutocorr(spec, 1000 + seed);
    const fit = models.int.withResponse(y).fit('y ~ c + trial + (1 | subj)');
    const acf = acfWithin(fit.residuals, layout.subj, 10);
    return { fit, acf, tab: coefTable(fit) };
  }, [models, phi, seed]); // eslint-disable-line react-hooks/exhaustive-deps

  const { results, done } = useChunkedRuns<Row>(mcKey, mcKey ? NSIM : 0, (r) => {
    const y = simulateAutocorr(spec, 1 + r);
    const ti = coefTable(models.int.withResponse(y).fit('int'), 'satterthwaite', 2);
    const ts = coefTable(models.slope.withResponse(y).fit('slope'), 'satterthwaite', 2);
    return { cInt: ti[1].p, cSlope: ts[1].p, trialInt: ti[2].p };
  });
  const stale = mcKey !== '' && mcKey !== key;

  // ACF plot.
  const W = 420;
  const H = 260;
  const m = { top: 12, right: 12, bottom: 42, left: 50 };
  const lags = one.acf.slice(1);
  const band = 1.96 / Math.sqrt(S * T);
  const yMax = Math.max(0.3, ...lags.map((a) => Math.abs(a.acf))) * 1.1;
  const sx = (k: number) => r1(linearScale([0.5, 10.5], [m.left, W - m.right])(k));
  const syr = linearScale([-yMax * 0.5, yMax], [H - m.bottom, m.top]);
  const sy = (v: number) => r1(syr(v));

  // Residuals over trials for three participants.
  const show = [0, 1, 2];
  const resid = one.fit.residuals;
  const series = show.map((j, k) => {
    const idx = Array.from({ length: T }, (_, t) => j * T + t);
    return { x: idx.map((_, t) => t + 1), y: idx.map((i) => resid[i]), color: ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)'][k], r: 1.8, opacity: 0.8 };
  });
  const cOf = (j: number) => Array.from({ length: T }, (_, t) => layout.c[j * T + t]);

  const rate = (k: keyof Row) => {
    const n = results.length;
    const x = results.filter((r) => r[k] < 0.05).length;
    const [lo, hi] = wilson(x / Math.max(1, n), n);
    return { p: n ? x / n : NaN, lo, hi, n };
  };
  const rows: { k: keyof Row; label: string }[] = [
    { k: 'cInt', label: 'Condition, y ~ c + trial + (1 | subj)' },
    { k: 'cSlope', label: 'Condition, y ~ c + trial + (1 + c | subj)' },
    { k: 'trialInt', label: 'Time trend (trial), y ~ c + trial + (1 | subj)' },
  ];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Lag-1 autocorrelation of the noise (φ)" value={phi} min={0} max={0.9} step={0.1} format={(v) => v.toFixed(1)} onChange={setPhi} />
        <Segmented
          label="Order of conditions within a participant"
          options={[
            { value: 'random', label: 'Randomized trials' },
            { value: 'blocks', label: 'Blocks of 10 trials' },
            { value: 'halves', label: 'Two halves' },
          ]}
          value={order}
          onChange={setOrder}
        />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New dataset
        </button>
      </div>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">ACF of the residuals, pooled within participants</p>
          <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Autocorrelation of the residuals at lags 1 to 10">
            {niceTicks(-yMax * 0.5, yMax, 5).map((v) => (
              <g key={v}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className={v === 0 ? 'axis' : 'grid'} />
                <text x={m.left - 5} y={sy(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
              </g>
            ))}
            <rect x={m.left} width={W - m.left - m.right} y={sy(band)} height={sy(-band) - sy(band)} fill="var(--text-muted)" opacity={0.15} />
            {lags.map((a) => (
              <g key={a.lag}>
                <line x1={sx(a.lag)} x2={sx(a.lag)} y1={sy(0)} y2={sy(a.acf)} stroke="var(--accent)" strokeWidth={4} />
                <text x={sx(a.lag)} y={H - m.bottom + 14} className="tick" textAnchor="middle">
                  {a.lag}
                </text>
              </g>
            ))}
            {phi > 0 && (
              <path
                d={lags.map((a, i) => `${i ? 'L' : 'M'}${sx(a.lag)},${sy(phi ** a.lag)}`).join('')}
                fill="none"
                stroke="var(--text)"
                strokeDasharray="5 4"
                strokeWidth={1.4}
              />
            )}
            <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
              Lag (trials)
            </text>
            <text transform={`translate(13 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
              Autocorrelation
            </text>
          </svg>
          <p className="demo-note">Bars: residuals of y ~ c + trial + (1 | subj). Dashed: the true φ^lag. Grey band: ±1.96/√N.</p>
        </div>
        <div>
          <p className="demo-panel-title">Residuals over the session, 3 participants</p>
          <Scatter series={series} lines={series.map((s) => ({ x: s.x, y: s.y, color: s.color, width: 1 }))} hline={0} xDomain={[0, T + 1]} xLabel="Trial" yLabel="Residual (ms)">
            {(sxx, syy) => (
              <g>
                {cOf(0).map((cv, t) =>
                  cv > 0 ? <rect key={t} x={sxx(t + 0.5)} width={Math.max(0, sxx(t + 1.5) - sxx(t + 0.5))} y={syy(1e9)} height={6} fill="var(--text-muted)" opacity={0.5} /> : null,
                )}
              </g>
            )}
          </Scatter>
          <p className="demo-note">Grey marks along the top: trials in condition B for the first participant (blue).</p>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          Lag-1 ACF of the residuals <b>{one.acf[1].acf.toFixed(2)}</b> (true φ {phi.toFixed(1)})
        </span>
        <span>
          This dataset: effect of condition <b>{one.tab[1].estimate.toFixed(1)}</b> ms, p <b>{one.tab[1].p < 0.001 ? '< 0.001' : one.tab[1].p.toFixed(3)}</b>
        </span>
      </div>

      <h4>False positives in {NSIM} simulated experiments (no true effects)</h4>
      <div className="arena-run">
        <button type="button" className="demo-button" onClick={() => setMcKey(key)}>
          Run {NSIM} experiments
        </button>
        {mcKey && !stale && !done && (
          <span className="arena-progress">
            <progress max={NSIM} value={results.length} /> {results.length} / {NSIM}
          </span>
        )}
        {stale && <span className="arena-stale">Settings changed: run again.</span>}
      </div>
      {mcKey && !stale && results.length > 0 && (
        <div className="arena-table-wrap">
          <table className="demo-table">
            <thead>
              <tr>
                <th>Test (model)</th>
                <th>False-positive rate (nominal 5%)</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ k, label }) => {
                const r = rate(k);
                return (
                  <tr key={k}>
                    <td>{label}</td>
                    <td>
                      {(100 * r.p).toFixed(0)}% <span className="arena-se">({(100 * r.lo).toFixed(0)}–{(100 * r.hi).toFixed(0)}%)</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
