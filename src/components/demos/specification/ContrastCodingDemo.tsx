import { useMemo, useRef, useState } from 'react';
import { Segmented, linearScale, niceTicks } from '../ui';
import { lmer, type LmerFit } from '../../../lib/lmm/fit';
import { coefTable, anovaTerms, type CoefRow } from '../../../lib/lmm/inference';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { codingMatrix, hypothesisMatrix, codingFromHypothesis, type Scheme } from '../../../lib/lmm/contrasts';
import { describeComparison, describeIntercept, frac, pText } from './contrastText';

/**
 * One dataset, five codings of the same three-level factor. A priming experiment (unrelated, related and identical
 * primes, within participants) is fitted live with rt ~ prime + (1 + prime | subj) under the chosen coding; the plot
 * shows what each coefficient measures on the condition means, and the table the lmer output. Fits are cached per
 * sample, coding and level order, so each combination is fitted once.
 */
const LEVELS = ['unrelated', 'related', 'identical'];
const TRUE_MU = [620, 600, 560];
const N_SUBJ = 24;
const N_TRIAL = 20;

type Choice = 'treatment' | 'deviation' | 'sum' | 'helmert' | 'sdif';
const CHOICES: { value: Choice; label: string }[] = [
  { value: 'treatment', label: 'Treatment' },
  { value: 'deviation', label: 'Deviation' },
  { value: 'sum', label: 'Sum' },
  { value: 'helmert', label: 'Helmert' },
  { value: 'sdif', label: 'Custom: successive differences' },
];

function simulate(seed: number) {
  const rnd = normal(mulberry32(seed));
  const rt: number[] = [];
  const subj: string[] = [];
  const prime: string[] = [];
  for (let s = 0; s < N_SUBJ; s++) {
    const u0 = 50 * rnd();
    const uRel = 30 * rnd();
    const uIdent = 40 * rnd();
    for (let k = 0; k < 3; k++) {
      const u = u0 + (k === 1 ? uRel : k === 2 ? uIdent : 0);
      for (let t = 0; t < N_TRIAL; t++) {
        rt.push(TRUE_MU[k] + u + 80 * rnd());
        subj.push(`s${s + 1}`);
        prime.push(LEVELS[k]);
      }
    }
  }
  return { rt, subj, prime };
}

interface Result {
  levels: string[];
  coding: number[][];
  H: number[][];
  names: string[];
  fit: LmerFit;
  rows: CoefRow[];
  F: { F: number; numDF: number; denDF: number; p: number };
  mu: number[];
}

export default function ContrastCodingDemo() {
  const [scheme, setScheme] = useState<Choice>('treatment');
  const [first, setFirst] = useState('unrelated');
  const [seed, setSeed] = useState(11);
  const cache = useRef(new Map<string, Result>());
  const data = useMemo(() => simulate(seed), [seed]);

  const res = useMemo((): Result => {
    const key = `${seed}|${scheme}|${first}`;
    const hit = cache.current.get(key);
    if (hit) return hit;
    const levels = [first, ...LEVELS.filter((l) => l !== first)];
    const coding =
      scheme === 'sdif'
        ? codingFromHypothesis([
            [-1, 1, 0],
            [0, -1, 1],
          ])
        : codingMatrix(scheme as Scheme, 3);
    const names = scheme === 'treatment' ? levels.slice(1) : ['1', '2'];
    const fit = lmer('rt ~ prime + (1 + prime | subj)', data, { contrasts: { prime: { matrix: coding, names } }, levels: { prime: levels } });
    const H = hypothesisMatrix(coding);
    const mu = coding.map((c) => fit.beta[0] + c[0] * fit.beta[1] + c[1] * fit.beta[2]);
    const a = anovaTerms(fit)[0];
    const out: Result = { levels, coding, H, names: fit.coefNames, fit, rows: coefTable(fit), F: { F: a.F, numDF: a.numDF, denDF: a.denDF, p: a.p }, mu };
    cache.current.set(key, out);
    return out;
  }, [seed, scheme, first, data]);

  const comps = [1, 2].map((j) => describeComparison(res.H[j], res.H[0], res.levels));

  // ---- plot ----
  const W = 640;
  const H = 320;
  const m = { top: 18, right: 150, bottom: 40, left: 64 };
  const xs = [m.left + 60, m.left + 60 + (W - m.left - m.right - 120) / 2, W - m.right - 60];
  const lo = Math.min(...res.mu) - 25;
  const hi = Math.max(...res.mu) + 25;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const ticks = niceTicks(lo, hi, 5);
  const grand = res.mu.reduce((s, v) => s + v, 0) / 3;
  const intercept = res.fit.beta[0];

  // Arrow positions: between the levels involved, nudged apart if two arrows would overlap.
  // Arrows sit just left of the level(s) they add (right of the level, for comparisons with the grand mean).
  const arrowX = comps.map((c) => {
    const mean = (idx: number[]) => idx.reduce((s, i) => s + xs[i], 0) / idx.length;
    if (c.vsIntercept) return xs[c.toLevels[0]] + 26;
    const to = mean(c.toLevels);
    return to + (mean(c.fromLevels) < to ? -30 : 30);
  });
  if (Math.abs(arrowX[0] - arrowX[1]) < 30) {
    arrowX[0] -= 16;
    arrowX[1] += 16;
  }

  return (
    <div>
      <Segmented label="Coding scheme" options={CHOICES} value={scheme} onChange={setScheme} />
      <Segmented label="First level (the reference, for treatment coding)" options={LEVELS.map((l) => ({ value: l, label: l }))} value={first} onChange={setFirst} />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Condition means of the three prime types, with the intercept and what each coefficient measures drawn as arrows">
        <defs>
          <marker id="cc-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--c-decide)" />
          </marker>
        </defs>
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
        {res.levels.map((l, i) => (
          <text key={l} x={xs[i]} y={H - 14} className="label" textAnchor="middle">
            {l}
            {i === 0 ? ' (first)' : ''}
          </text>
        ))}
        {/* grand mean */}
        <line x1={m.left} x2={W - m.right} y1={sy(grand)} y2={sy(grand)} stroke="var(--text-muted)" strokeDasharray="5 4" />
        <text x={W - m.right + 6} y={sy(grand) + (Math.abs(intercept - grand) < 4 ? 14 : 4)} className="tick">
          grand mean {grand.toFixed(1)}
        </text>
        {/* intercept */}
        <line x1={m.left} x2={W - m.right} y1={sy(intercept)} y2={sy(intercept)} stroke="var(--accent)" strokeWidth={2} opacity={0.8} />
        <text x={W - m.right + 6} y={sy(intercept) - 4} className="tick" style={{ fill: 'var(--text)', fontWeight: 600 }}>
          Intercept {intercept.toFixed(1)}
        </text>
        {/* comparisons */}
        {comps.map((c, j) => {
          const to = c.toValue(res.mu);
          const from = c.fromValue(res.mu);
          const x = arrowX[j];
          const seg = (idx: number[], v: number) => {
            if (c.vsIntercept && idx.length > 1) return null;
            const x0 = Math.min(...idx.map((i) => xs[i]), x) - 6;
            const x1 = Math.max(...idx.map((i) => xs[i]), x) + 6;
            return <line x1={x0} x2={x1} y1={sy(v)} y2={sy(v)} stroke="var(--c-decide)" strokeDasharray="2 3" />;
          };
          return (
            <g key={j}>
              {seg(c.toLevels, to)}
              {seg(c.fromLevels, from)}
              <line x1={x} x2={x} y1={sy(from)} y2={sy(to)} stroke="var(--c-decide)" strokeWidth={2} markerEnd="url(#cc-arrow)" />
              <text x={x + 6} y={(sy(from) + sy(to)) / 2 + 4} className="tick" style={{ fill: 'var(--text)', paintOrder: 'stroke', stroke: 'var(--bg-elev)', strokeWidth: 3 }}>
                {res.names[j + 1]}
                {Math.abs(c.scale - 1) > 1e-9 ? ` = ${frac(c.scale)} × arrow` : ''}
              </text>
            </g>
          );
        })}
        {/* condition means */}
        {res.mu.map((v, i) => (
          <g key={i}>
            <circle cx={xs[i]} cy={sy(v)} r={5} fill="var(--text)" />
            <text x={xs[i] - 10} y={sy(v) - 8} className="tick" textAnchor="end" style={{ paintOrder: 'stroke', stroke: 'var(--bg-elev)', strokeWidth: 3 }}>
              {v.toFixed(1)}
            </text>
          </g>
        ))}
      </svg>
      <p className="demo-note">
        Dots: the model's condition means. Arrows: what each coefficient measures, pointing from the levels it subtracts to the levels it adds (dotted lines mark averages of
        several levels).
      </p>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Coefficient</th>
              <th>Codes</th>
              <th>Estimates</th>
              <th>Estimate</th>
              <th>SE</th>
              <th>df</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r, j) => (
              <tr key={j}>
                <td>
                  <code>{r.name}</code>
                </td>
                <td style={{ whiteSpace: 'nowrap' }}>{j === 0 ? '1 / 1 / 1' : res.coding.map((c) => frac(c[j - 1])).join(' / ')}</td>
                <td>{j === 0 ? describeIntercept(res.H[0], res.levels) : comps[j - 1].text}</td>
                <td>{r.estimate.toFixed(1)}</td>
                <td>{r.se.toFixed(1)}</td>
                <td>{r.df.toFixed(0)}</td>
                <td style={{ whiteSpace: 'nowrap' }}>{j === 0 ? '' : pText(r.p)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note">Codes: the values of the coefficient's column for {res.levels.join(' / ')} (the coding matrix). Estimates: the comparison of condition means the coefficient makes (the hypothesis matrix).</p>
      <div className="demo-readout">
        <span>
          The same under every coding: residual SD <b>{res.fit.sigma.toFixed(2)}</b>
        </span>
        <span>
          test of prime: F(<b>{res.F.numDF}</b>, <b>{res.F.denDF.toFixed(1)}</b>) = <b>{res.F.F.toFixed(2)}</b>, p <b>{pText(res.F.p)}</b>
        </span>
        <span>
          condition means <b>{LEVELS.map((l) => res.mu[res.levels.indexOf(l)].toFixed(1)).join(' / ')}</b>
        </span>
      </div>
    </div>
  );
}
