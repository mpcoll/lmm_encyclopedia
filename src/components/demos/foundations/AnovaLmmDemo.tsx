import { useMemo, useState } from 'react';
import { Slider, Checkbox, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { anovaTerms } from '../../../lib/lmm/inference';
import { rmAnova } from '../../../lib/lmm/rmanova';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Repeated-measures ANOVA and a random-intercept mixed model on the same data: twelve participants, one value per
 * participant and condition (A, B, C). With complete data the two F tests are identical (unless the participant
 * variance is estimated at zero). Deleting a few cells makes the ANOVA drop whole participants while the mixed model
 * keeps every observation; extra noise in condition C breaks sphericity, which the Greenhouse–Geisser correction
 * addresses and the random-intercept model, like the uncorrected ANOVA, assumes away.
 */
const S = 12;
const K = 3;
const CONDS = ['A', 'B', 'C'];
const SIGMA = 30;

export default function AnovaLmmDemo() {
  const [tau, setTau] = useState(40);
  const [effect, setEffect] = useState(10);
  const [extra, setExtra] = useState(0);
  const [missing, setMissing] = useState(false);
  const [seed, setSeed] = useState(2);

  const draws = useMemo(() => {
    const rand = mulberry32(900 + seed);
    const z = normal(rand);
    const zs = Array.from({ length: S }, () => z());
    const ze = Array.from({ length: S }, () => Array.from({ length: K }, () => z()));
    // Four cells to delete, in four different participants.
    const order = Array.from({ length: S }, (_, s) => [rand(), s]).sort((a, b) => a[0] - b[0]).map((v) => v[1]);
    const holes = order.slice(0, 4).map((s) => [s, Math.floor(rand() * K)] as [number, number]);
    return { zs, ze, holes };
  }, [seed]);

  const res = useMemo(() => {
    const Y = draws.zs.map((zs, s) =>
      CONDS.map((_, k) => {
        const sd = k === 2 ? Math.sqrt(SIGMA ** 2 + extra ** 2) : SIGMA;
        return 500 + effect * k + tau * zs + sd * draws.ze[s][k];
      }),
    );
    if (missing) for (const [s, k] of draws.holes) Y[s][k] = NaN;
    const aov = rmAnova(Y);
    const data = { y: [] as number[], cond: [] as string[], subj: [] as string[] };
    Y.forEach((r, s) =>
      r.forEach((v, k) => {
        if (!Number.isFinite(v)) return;
        data.y.push(v);
        data.cond.push(CONDS[k]);
        data.subj.push(`s${String(s + 1).padStart(2, '0')}`);
      }),
    );
    const fit = lmer('y ~ cond + (1 | subj)', data, { contrasts: { cond: 'sum' } });
    const lmm = anovaTerms(fit)[0];
    return { Y, aov, lmm, nObs: data.y.length, tauHat: fit.varcorr[0].sd[0], sigmaHat: fit.sigma, singular: fit.singular };
  }, [draws, tau, effect, extra, missing]);

  const W = 640;
  const H = 280;
  const mg = { top: 14, right: 20, bottom: 40, left: 60 };
  const vals = res.Y.flat().filter(Number.isFinite);
  const lo = Math.min(...vals) - 10;
  const hi = Math.max(...vals) + 10;
  const sy = linearScale([lo, hi], [H - mg.bottom, mg.top]);
  const sx = (k: number) => mg.left + 70 + (k * (W - mg.left - mg.right - 140)) / (K - 1);
  const yt = niceTicks(lo, hi, 5);
  const condMeans = CONDS.map((_, k) => {
    const v = res.Y.map((r) => r[k]).filter(Number.isFinite);
    return v.reduce((a, b) => a + b, 0) / v.length;
  });

  const same = !missing && !res.singular;
  const rows = [
    { label: 'rmANOVA, sphericity assumed', n: res.aov.nUsed, F: res.aov.F, df: `${res.aov.df1}, ${res.aov.df2}`, p: res.aov.p },
    {
      label: 'rmANOVA, Greenhouse–Geisser',
      n: res.aov.nUsed,
      F: res.aov.F,
      df: `${fmt(res.aov.df1 * res.aov.eps, 2)}, ${fmt(res.aov.df2 * res.aov.eps, 3)}`,
      p: res.aov.pGG,
    },
    { label: 'Mixed model (1 | subj), Satterthwaite', n: S, F: res.lmm.F, df: `${res.lmm.numDF}, ${fmt(res.lmm.denDF, 3)}`, p: res.lmm.p },
  ];

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Each participant's value in conditions A, B and C, joined by lines, with the condition means">
        {yt.map((v) => (
          <g key={v}>
            <line x1={mg.left} x2={W - mg.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={mg.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {res.Y.map((r, s) => (
          <g key={s}>
            {r.slice(1).map((v, k) =>
              Number.isFinite(v) && Number.isFinite(r[k]) ? (
                <line key={k} x1={sx(k)} x2={sx(k + 1)} y1={sy(r[k])} y2={sy(v)} stroke="var(--text-muted)" strokeWidth={1} opacity={0.6} />
              ) : null,
            )}
            {r.map((v, k) =>
              Number.isFinite(v) ? <circle key={k} cx={sx(k)} cy={sy(v)} r={2.8} fill="var(--text-muted)" /> : null,
            )}
            {r.some((v) => !Number.isFinite(v)) &&
              r.map((v, k) =>
                Number.isFinite(v) ? <circle key={`m${k}`} cx={sx(k)} cy={sy(v)} r={5} fill="none" stroke="var(--c-pitfall)" strokeWidth={1.4} /> : null,
              )}
          </g>
        ))}
        {condMeans.slice(1).map((v, k) => (
          <line key={k} x1={sx(k)} x2={sx(k + 1)} y1={sy(condMeans[k])} y2={sy(v)} stroke="var(--accent)" strokeWidth={3} />
        ))}
        {CONDS.map((c, k) => (
          <text key={c} x={sx(k)} y={H - mg.bottom + 18} className="label" textAnchor="middle">
            Condition {c}
          </text>
        ))}
        <text transform={`translate(14 ${(mg.top + H - mg.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Mean RT (ms)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>one participant</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>condition means</span>
        {missing && <span>ringed points: participants with a missing cell (dropped by the ANOVA)</span>}
      </div>
      <div className="demo-controls">
        <Slider label="Between-participant SD" value={tau} min={0} max={80} step={5} unit="ms" onChange={setTau} />
        <Slider label="Step between conditions" value={effect} min={0} max={30} step={2} unit="ms" onChange={setEffect} />
        <Slider label="Extra noise in condition C" value={extra} min={0} max={60} step={5} unit="ms" onChange={setExtra} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem', flexWrap: 'wrap' }}>
        <Checkbox label="Delete 4 observations at random" checked={missing} onChange={setMissing} />
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Test of condition</th>
              <th>Participants used</th>
              <th>F</th>
              <th>df</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td>{r.label}</td>
                <td>{r.n}</td>
                <td>{r.F.toFixed(4)}</td>
                <td>{r.df}</td>
                <td>{r.p < 0.0001 ? '< .0001' : r.p.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          Greenhouse–Geisser ε: <b>{res.aov.eps.toFixed(2)}</b> (1 = sphericity holds in the sample)
        </span>
        <span>
          Mixed model: participant SD <b>{res.tauHat.toFixed(1)}</b> ms, residual SD <b>{res.sigmaHat.toFixed(1)}</b> ms,{' '}
          <b>{res.nObs}</b> observations
        </span>
      </div>
      <p className="demo-note">
        {same
          ? 'Complete data and a positive participant variance: the mixed model reproduces the sphericity-assumed ANOVA exactly.'
          : missing
            ? 'With missing cells the ANOVA analyses only complete participants, while the mixed model uses every observation, so the two tests differ.'
            : 'The participant variance was estimated at zero (a singular fit): the mixed model then pools the participant and residual variation, and its F differs from the ANOVA.'}
      </p>
    </div>
  );
}
