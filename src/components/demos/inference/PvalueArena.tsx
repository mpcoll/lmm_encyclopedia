import { useMemo, useState } from 'react';
import { Segmented, Slider } from '../ui';
import { PvalueRunner, type PvalueRep } from '../../../lib/lmm/pvalues';
import type { SimSpec } from '../../../lib/lmm/montecarlo';
import { useChunkedRuns } from '../estimation/useChunkedRuns';
import { RateDots, pct } from './pvalueParts';

/**
 * The p-value showdown: simulated participants × items experiments, each analysed with the maximal model and tested
 * four ways (Wald z, LRT, Satterthwaite t, Kenward–Roger t). Runs on the main thread in small slices after the
 * reader presses Run.
 */
export default function PvalueArena() {
  const [nSubj, setNSubj] = useState(8);
  const [nItem, setNItem] = useState(12);
  const [effect, setEffect] = useState(0);
  const [nsim, setNsim] = useState<'100' | '200' | '500'>('200');
  const [run, setRun] = useState<{ token: number; spec: SimSpec | null; nsim: number }>({ token: 0, spec: null, nsim: 0 });

  const spec: SimSpec = {
    nSubj,
    nItem,
    reps: 1,
    layout: 'within',
    beta: [500, effect],
    subj: { int: 60, slope: 50, cor: 0 },
    item: { int: 40, slope: 40, cor: 0 },
    sigma: 100,
  };
  const runSpec = run.spec;
  const key = `${run.token}|${JSON.stringify(runSpec)}`;
  const runner = useMemo(
    () => (runSpec ? new PvalueRunner(runSpec, { full: 'y ~ c + (1 + c | subj) + (1 + c | item)', reduced: 'y ~ 1 + (1 + c | subj) + (1 + c | item)' }) : null),
    [key], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const { results, done } = useChunkedRuns<PvalueRep>(key, runner ? run.nsim : 0, (r) => runner!.replicate(1 + r));
  const stale = runSpec && JSON.stringify(runSpec) !== JSON.stringify(spec);

  const ok = results.filter((r) => r.converged);
  const count = (f: (r: PvalueRep) => number) => {
    const ps = ok.map(f).filter(Number.isFinite);
    return { k: ps.filter((p) => p < 0.05).length, n: ps.length };
  };
  const median = (v: number[]) => {
    const s = v.filter(Number.isFinite).sort((a, b) => a - b);
    return s.length ? s[s.length >> 1] : NaN;
  };
  const power = (runSpec?.beta[1] ?? effect) > 0;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={4} max={30} step={2} onChange={setNSubj} />
        <Slider label="Items" value={nItem} min={4} max={32} step={2} onChange={setNItem} />
        <Slider label="True effect" value={effect} min={0} max={80} step={10} unit="ms" onChange={setEffect} />
        <Segmented
          label="Experiments"
          options={[
            { value: '100', label: '100' },
            { value: '200', label: '200' },
            { value: '500', label: '500' },
          ]}
          value={nsim}
          onChange={setNsim}
        />
        <button type="button" className="demo-button" onClick={() => setRun((r) => ({ token: r.token + 1, spec, nsim: Number(nsim) }))}>
          {run.token && !done && !stale ? 'Restart' : 'Run the simulation'}
        </button>
        {run.token > 0 && !done && (
          <button type="button" className="demo-button" onClick={() => setRun((r) => ({ token: r.token + 1, spec: null, nsim: 0 }))}>
            Stop
          </button>
        )}
      </div>
      {results.length === 0 && !runSpec ? (
        <p className="demo-note">Set the design and press “Run the simulation”. Each experiment takes from a few tens of milliseconds (small designs) to about half a second (30 × 32).</p>
      ) : (
        <RateDots
          power={power}
          labelWidth={210}
          rows={[
            { label: 'Wald z', ...count((r) => r.wald) },
            { label: 'Likelihood-ratio test (ML)', ...count((r) => r.lrt) },
            { label: 'Satterthwaite t', ...count((r) => r.satterthwaite) },
            { label: 'Kenward–Roger t', ...count((r) => r.kr) },
          ]}
        />
      )}
      <div className="demo-readout">
        <span>
          Experiments: <b>{results.length}</b>
          {runSpec && !done ? ` of ${run.nsim}…` : ''}
        </span>
        {runSpec && (
          <span>
            Design run: <b>{runSpec.nSubj} × {runSpec.nItem}</b>, effect <b>{runSpec.beta[1]}</b> ms{stale ? ' (sliders changed: press Run)' : ''}
          </span>
        )}
        <span>
          Median df: Satterthwaite <b>{median(ok.map((r) => r.dfSat)).toFixed(1)}</b>, Kenward–Roger <b>{median(ok.map((r) => r.dfKR)).toFixed(1)}</b>
        </span>
        <span>
          Singular fits: <b>{pct(ok.length ? ok.filter((r) => r.singular).length / ok.length : NaN, 0)}</b>
        </span>
      </div>
    </div>
  );
}
