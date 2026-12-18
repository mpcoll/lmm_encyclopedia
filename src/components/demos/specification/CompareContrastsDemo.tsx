import { useMemo, useState } from 'react';
import { Segmented, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { contest1D, anovaTerms } from '../../../lib/lmm/inference';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { invert } from '../../../lib/lmm/contrasts';
import { pText } from './contrastText';

/**
 * A 2 x 2 design (congruency within participants x age group between participants), one simulated dataset, four
 * codings side by side. The model rt ~ cond * group + (1 + cond | subj) is fitted once (deviation coding); the
 * coefficients of every other coding are exact linear combinations of it (beta_s = inv(X_s) X_dev beta_dev, with
 * Satterthwaite df for each combination), which is what refitting with that coding gives.
 */
const N_PER_GROUP = 20;
const N_TRIAL = 10;
const BASE = 600;
const GROUP_DIFF = 80;

type Truth = 'same' | 'larger' | 'crossover';
const TRUTHS: Record<Truth, { label: string; young: number; older: number }> = {
  same: { label: 'Same effect in both groups', young: 40, older: 40 },
  larger: { label: 'Larger effect in older adults', young: 20, older: 60 },
  crossover: { label: 'Opposite effects (average 0)', young: 30, older: -30 },
};

/** Codes of each scheme: [congruent, incongruent] and [young, older]. */
const SCHEMES = [
  {
    id: 'treat',
    label: 'Treatment (0/1)',
    c: [0, 1],
    g: [0, 1],
    means: ['young, congruent mean', 'congruency effect in young', 'older − young, congruent trials', 'older − young difference in the congruency effect'],
  },
  {
    id: 'dev',
    label: 'Deviation (±0.5)',
    c: [-0.5, 0.5],
    g: [-0.5, 0.5],
    means: ['grand mean', 'average congruency effect', 'average older − young difference', 'older − young difference in the congruency effect'],
  },
  {
    id: 'sum',
    label: 'Sum (±1)',
    c: [1, -1],
    g: [1, -1],
    means: ['grand mean', '−1/2 × average congruency effect', '−1/2 × average older − young difference', '1/4 × difference in the congruency effect'],
  },
  {
    id: 'mixed',
    label: 'Mixed: condition ±0.5, group 0/1',
    c: [-0.5, 0.5],
    g: [0, 1],
    means: ['young mean', 'congruency effect in young', 'average older − young difference', 'older − young difference in the congruency effect'],
  },
] as const;
const TERMS = ['Intercept', 'condition', 'group', 'condition × group'];

/** Cell order: young-congruent, young-incongruent, older-congruent, older-incongruent. */
const cellX = (c: readonly number[], g: readonly number[]) =>
  [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ].map(([ci, gi]) => [1, c[ci], g[gi], c[ci] * g[gi]]);

function simulate(truth: Truth, seed: number) {
  const rnd = normal(mulberry32(seed));
  const t = TRUTHS[truth];
  const rt: number[] = [];
  const c: number[] = [];
  const g: number[] = [];
  const subj: string[] = [];
  for (let s = 0; s < 2 * N_PER_GROUP; s++) {
    const older = s >= N_PER_GROUP ? 1 : 0;
    const u0 = 50 * rnd();
    const u1 = 40 * rnd();
    for (let ci = 0; ci < 2; ci++) {
      for (let k = 0; k < N_TRIAL; k++) {
        const effect = older ? t.older : t.young;
        rt.push(BASE + GROUP_DIFF * older + ci * (effect + u1) + u0 + 80 * rnd());
        c.push(ci - 0.5);
        g.push(older - 0.5);
        subj.push(`s${s + 1}`);
      }
    }
  }
  return { rt, c, g, subj };
}

export default function CompareContrastsDemo() {
  const [truth, setTruth] = useState<Truth>('larger');
  const [seed, setSeed] = useState(4);

  const res = useMemo(() => {
    const data = simulate(truth, seed);
    const fit = lmer('rt ~ c * g + (1 + c | subj)', data);
    const Xdev = cellX([-0.5, 0.5], [-0.5, 0.5]);
    const mu = Xdev.map((r) => r.reduce((s, x, j) => s + x * fit.beta[j], 0));
    const cols = SCHEMES.map((sc) => {
      const Xs = cellX(sc.c, sc.g);
      const Hs = invert(Xs);
      // L = H_s X_dev: coefficient j of scheme s as a combination of the deviation-coded coefficients.
      const L = Hs.map((h) => [0, 1, 2, 3].map((j) => h.reduce((s, w, cell) => s + w * Xdev[cell][j], 0)));
      return L.map((l) => contest1D(fit, l));
    });
    const anova = anovaTerms(fit);
    return { mu, cols, anova, singular: fit.singular };
  }, [truth, seed]);

  const t = TRUTHS[truth];
  const trueMu = [BASE, BASE + t.young, BASE + GROUP_DIFF, BASE + GROUP_DIFF + t.older];

  // ---- interaction plot ----
  const W = 640;
  const H = 260;
  const m = { top: 14, right: 120, bottom: 36, left: 64 };
  const all = [...res.mu, ...trueMu];
  const lo = Math.min(...all) - 15;
  const hi = Math.max(...all) + 15;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const xs = [m.left + 80, W - m.right - 80];
  const ticks = niceTicks(lo, hi, 5);
  const groups = [
    { name: 'young', idx: [0, 1], dash: undefined as string | undefined },
    { name: 'older', idx: [2, 3], dash: '6 4' },
  ];

  return (
    <div>
      <Segmented label="True pattern" options={(Object.keys(TRUTHS) as Truth[]).map((k) => ({ value: k, label: TRUTHS[k].label }))} value={truth} onChange={setTruth} />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Interaction plot: mean RT in congruent and incongruent trials for young and older adults">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 8} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <text x={18} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 18 ${(m.top + H - m.bottom) / 2})`}>
          Mean RT (ms)
        </text>
        <text x={xs[0]} y={H - 10} className="label" textAnchor="middle">
          congruent
        </text>
        <text x={xs[1]} y={H - 10} className="label" textAnchor="middle">
          incongruent
        </text>
        {groups.map((gr) => (
          <g key={gr.name}>
            <line x1={xs[0]} x2={xs[1]} y1={sy(res.mu[gr.idx[0]])} y2={sy(res.mu[gr.idx[1]])} stroke="var(--accent)" strokeWidth={2} strokeDasharray={gr.dash} />
            {gr.idx.map((i, k) => (
              <g key={i}>
                <circle cx={xs[k]} cy={sy(trueMu[i])} r={5} fill="none" stroke="var(--text-muted)" />
                <circle cx={xs[k]} cy={sy(res.mu[i])} r={4} fill="var(--accent)" />
              </g>
            ))}
            <text x={xs[1] + 12} y={sy(res.mu[gr.idx[1]]) + 4} className="label" style={{ fill: 'var(--text)' }}>
              {gr.name} ({gr.dash ? 'dashed' : 'solid'})
            </text>
          </g>
        ))}
      </svg>
      <p className="demo-note">Filled dots: estimated condition means; open circles: true means.</p>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table cc-compare">
          <thead>
            <tr>
              <th>Coefficient</th>
              {SCHEMES.map((sc) => (
                <th key={sc.id}>{sc.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {TERMS.map((term, j) => (
              <tr key={term}>
                <th scope="row">{term}</th>
                {SCHEMES.map((sc, s) => {
                  const r = res.cols[s][j];
                  return (
                    <td key={sc.id}>
                      <b>{r.estimate.toFixed(1)}</b>
                      {j > 0 && <span className="cc-p"> p {pText(r.p)}</span>}
                      <div className="cc-means">{sc.means[j]}</div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>ANOVA table (pymer4 anova(), lmerTest anova()), the same for every coding:</span>
        {res.anova.map((a) => (
          <span key={a.term}>
            {a.term === 'c' ? 'condition' : a.term === 'g' ? 'group' : 'condition × group'} F(1, {a.denDF.toFixed(0)}) = <b>{a.F.toFixed(2)}</b>, p <b>{pText(a.p)}</b>
          </span>
        ))}
      </div>
    </div>
  );
}
