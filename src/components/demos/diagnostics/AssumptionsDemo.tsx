import { useMemo, useState } from 'react';
import { Segmented } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { qT2 } from '../../../lib/lmm/distributions';
import { wilson } from '../../../lib/lmm/montecarlo';
import { useChunkedRuns } from '../estimation/useChunkedRuns';
import { BETA0, formulaFor, simulateViolation, type Violation, type ViolationSpec } from './assumptionsim';
import { Histogram } from './plots';

/**
 * A live Monte Carlo: break one assumption at a time and count false positives for a within-participant condition
 * and a participant-level covariate (both with true effect 0), and the coverage of the intercept's 95% CI.
 */
const T = 40;

const options: { value: Violation; label: string }[] = [
  { value: 'none', label: 'None (correct model)' },
  { value: 'skewedRE', label: 'Skewed participant effects' },
  { value: 'bimodalRE', label: 'Two subgroups of participants' },
  { value: 'skewedResid', label: 'Skewed noise' },
  { value: 'heavyResid', label: 'Heavy-tailed noise' },
  { value: 'heteroCond', label: 'Noise 3× larger in one condition' },
  { value: 'heteroSubj', label: 'Noise differs between participants' },
  { value: 'ar1', label: 'Autocorrelated trials (blocked condition)' },
  { value: 'omitSlope', label: 'Random slope left out' },
];

interface Row {
  pc: number;
  pw: number;
  cover: boolean;
}

export default function AssumptionsDemo() {
  const [violation, setViolation] = useState<Violation>('omitSlope');
  const [subjects, setSubjects] = useState<'12' | '30'>('12');
  const [nsim, setNsim] = useState<'100' | '300'>('100');
  const [runKey, setRunKey] = useState('');
  const key = `${violation}-${subjects}-${nsim}`;
  const spec: ViolationSpec = useMemo(
    () => ({ violation, subjects: Number(subjects), trials: T, effect: 0, order: violation === 'ar1' ? 'blocked' : 'random' }),
    [violation, subjects],
  );
  const model = useMemo(() => LmerModel.fromDesign(buildDesign(formulaFor(violation), simulateViolation(spec, 0).data), true), [spec, violation]);

  const N = Number(nsim);
  const { results, done } = useChunkedRuns<Row>(runKey, runKey ? N : 0, (r) => {
    const { data } = simulateViolation(spec, 1 + r);
    const tab = coefTable(model.withResponse(data.y as number[]).fit('m'), 'satterthwaite', 2);
    return { pc: tab[1].p, pw: tab[2].p, cover: Math.abs(tab[0].estimate - BETA0) <= qT2(0.05, tab[0].df) * tab[0].se };
  });
  const stale = runKey !== '' && runKey !== key;
  const show = runKey !== '' && !stale && results.length > 0;
  const n = results.length;
  const rate = (x: number) => {
    const [lo, hi] = wilson(x / Math.max(1, n), n);
    return (
      <>
        {((100 * x) / Math.max(1, n)).toFixed(1)}% <span className="arena-se">({(100 * lo).toFixed(0)}–{(100 * hi).toFixed(0)}%)</span>
      </>
    );
  };

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Assumption violated" options={options} value={violation} onChange={setViolation} />
      </div>
      <div className="demo-controls" style={{ marginTop: '0.5rem' }}>
        <Segmented
          label="Participants"
          options={[
            { value: '12', label: '12' },
            { value: '30', label: '30' },
          ]}
          value={subjects}
          onChange={setSubjects}
        />
        <Segmented
          label="Simulated experiments"
          options={[
            { value: '100', label: '100' },
            { value: '300', label: '300' },
          ]}
          value={nsim}
          onChange={setNsim}
        />
      </div>
      <p className="demo-note">
        Fitted model: <code>{formulaFor(violation)}</code>
      </p>
      <div className="arena-run">
        <button type="button" className="demo-button" onClick={() => setRunKey(key)}>
          Run {N} experiments
        </button>
        {runKey && !stale && !done && (
          <span className="arena-progress">
            <progress max={N} value={n} /> {n} / {N}
          </span>
        )}
        {stale && <span className="arena-stale">Settings changed: run again.</span>}
      </div>
      {show && (
        <>
          <div className="arena-table-wrap">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>After {n} experiments</th>
                  <th>Rate (95% Monte Carlo interval)</th>
                  <th>Should be</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>False positives, condition (within participants)</td>
                  <td>{rate(results.filter((r) => r.pc < 0.05).length)}</td>
                  <td>5%</td>
                </tr>
                <tr>
                  <td>False positives, participant covariate (between)</td>
                  <td>{rate(results.filter((r) => r.pw < 0.05).length)}</td>
                  <td>5%</td>
                </tr>
                <tr>
                  <td>95% CI of the intercept contains the truth</td>
                  <td>{rate(results.filter((r) => r.cover).length)}</td>
                  <td>95%</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="demo-pair">
            <div>
              <p className="demo-panel-title">p-values for the condition</p>
              <Histogram values={results.map((r) => r.pc)} domain={[0, 1]} bins={20} density hline={1} xLabel="p-value" yLabel="Density" />
            </div>
            <div>
              <p className="demo-panel-title">p-values for the participant covariate</p>
              <Histogram values={results.map((r) => r.pw)} domain={[0, 1]} bins={20} density hline={1} color="var(--c-decide)" xLabel="p-value" yLabel="Density" />
            </div>
          </div>
          <p className="demo-note">Dashed line: the flat distribution of p-values that a valid test gives when there is no effect.</p>
        </>
      )}
    </div>
  );
}
