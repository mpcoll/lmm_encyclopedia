import { useMemo, useState } from 'react';
import { Slider, Segmented } from '../ui';
import { lmer, type LmerFit } from '../../../lib/lmm/fit';
import { coefTable, lrt } from '../../../lib/lmm/inference';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * Three strategies for the random-effects structure, applied to one simulated experiment: keep the maximal model;
 * start maximal and simplify only if it is singular or fails to converge; and backward selection by REML
 * likelihood-ratio tests (Matuschek et al., 2017). The four candidate models are the same sequence as on the
 * compare page; the table shows each fit, each test and the model each strategy ends with.
 */
const MODELS = [
  { name: 'Maximal', f: 'y ~ c + (1 + c | subj) + (1 + c | item)' },
  { name: 'Zero-correlation', f: 'y ~ c + (1 + c || subj) + (1 + c || item)' },
  { name: 'Participant slopes, item intercepts', f: 'y ~ c + (1 + c || subj) + (1 | item)' },
  { name: 'Intercepts only', f: 'y ~ c + (1 | subj) + (1 | item)' },
];
const pFmt = (p: number) => (p < 0.001 ? '< .001' : p.toFixed(p < 0.01 ? 3 : 2).replace(/^0\./, '.'));

export default function StrategyStepsDemo() {
  const [subjSlope, setSubjSlope] = useState(30);
  const [itemSlope, setItemSlope] = useState(20);
  const [effect, setEffect] = useState(0);
  const [alpha, setAlpha] = useState<'0.2' | '0.05'>('0.2');
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const spec: SimSpec = {
      nSubj: 24,
      nItem: 16,
      reps: 1,
      layout: 'within',
      beta: [500, effect],
      subj: { int: 60, slope: subjSlope, cor: 0 },
      item: { int: 40, slope: itemSlope, cor: 0 },
      sigma: 100,
    };
    const lay = simLayout(spec);
    const data = layoutData(spec, lay, simulateY(spec, lay, seed));
    const fits: LmerFit[] = MODELS.map((m) => lmer(m.f, data));
    const tests = fits.map((f, k) => (k === 0 ? null : lrt(f, fits[k - 1], false)));
    const a = Number(alpha);
    // Backward selection: move to the next model while the LRT against the current one has p ≥ α
    // (or the current model did not converge).
    let sel = 0;
    while (sel + 1 < fits.length && (!fits[sel].converged || (tests[sel + 1] as { p: number }).p >= a)) sel++;
    // Simplify only on failure: the first model in the sequence that converges without a singular fit.
    let fail = fits.findIndex((f) => f.converged && !f.singular);
    if (fail < 0) fail = fits.length - 1;
    return {
      rows: fits.map((f, k) => ({ fit: f, c: coefTable(f)[1], test: tests[k] })),
      choice: { maximal: 0, onFailure: fail, selection: sel },
    };
  }, [subjSlope, itemSlope, effect, alpha, seed]);

  const marks = (k: number) =>
    [
      res.choice.maximal === k ? 'keep it maximal' : null,
      res.choice.onFailure === k ? 'simplify only on failure' : null,
      res.choice.selection === k ? `selection (α = ${alpha.replace(/^0/, '')})` : null,
    ].filter(Boolean) as string[];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participant slope SD" value={subjSlope} min={0} max={100} step={5} unit="ms" onChange={setSubjSlope} />
        <Slider label="Item slope SD" value={itemSlope} min={0} max={100} step={5} unit="ms" onChange={setItemSlope} />
        <Slider label="True effect" value={effect} min={0} max={60} step={5} unit="ms" onChange={setEffect} />
        <Segmented
          label="α for the likelihood-ratio tests"
          options={[
            { value: '0.2', label: '.20 (lenient)' },
            { value: '0.05', label: '.05 (strict)' },
          ]}
          value={alpha}
          onChange={setAlpha}
        />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New experiment
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Model</th>
              <th>Fit</th>
              <th>LRT against the step above</th>
              <th>Effect of c (SE)</th>
              <th>p</th>
              <th>Chosen by</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r, k) => {
              const chosen = marks(k);
              return (
                <tr key={k} style={chosen.length ? { background: 'var(--bg-elev)' } : undefined}>
                  <td>{k + 1}</td>
                  <td>
                    {MODELS[k].name}
                    <div className="demo-note">
                      <code>{MODELS[k].f.replace('y ~ c + ', '')}</code>
                    </div>
                  </td>
                  <td>{!r.fit.converged ? 'did not converge' : r.fit.singular ? 'singular' : 'fine'}</td>
                  <td>
                    {r.test
                      ? `χ²(${r.test.df}) = ${r.test.chisq.toFixed(2)}, p = ${pFmt(r.test.p)}`
                      : '–'}
                  </td>
                  <td>
                    {r.c.estimate.toFixed(1)} ({r.c.se.toFixed(1)})
                  </td>
                  <td>{pFmt(r.c.p)}</td>
                  <td>{chosen.length ? <b>{chosen.join(', ')}</b> : ''}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Selection moves down one step while the likelihood-ratio test (REML fits, as <code>anova(…, refit = FALSE)</code>) gives
        p ≥ α, and stops at the first model whose simplification the test rejects.
      </p>
    </div>
  );
}
