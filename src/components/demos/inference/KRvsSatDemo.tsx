import { useMemo, useState } from 'react';
import { Segmented, Slider, linearScale, niceTicks } from '../ui';
import { lmer, type LmerFit } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { krContrast } from '../../../lib/lmm/kenwardroger';
import { qT2 } from '../../../lib/lmm/distributions';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * One dataset from a few sites of equal or unequal size, and the test of the average treatment effect three ways:
 * Wald z, Satterthwaite t, Kenward–Roger t (adjusted SE and df). Shows the 95% confidence intervals they imply.
 */
const UNEQUAL = [4, 30, 8, 20, 6, 14, 24, 10, 5, 16, 12, 28];
const EFFECT = 30;
const INT_SD = 50;
const SIGMA = 100;

function simulateSites(K: number, unequal: boolean, slopeSD: number, seed: number) {
  const sizes = unequal ? UNEQUAL.slice(0, K) : new Array(K).fill(14);
  const z = normal(mulberry32(Math.imul(seed + 17, 0x9e3779b1) >>> 0));
  const y: number[] = [];
  const c: number[] = [];
  const site: string[] = [];
  sizes.forEach((n, j) => {
    const u0 = INT_SD * z();
    const u1 = slopeSD * z();
    for (let i = 0; i < n; i++) {
      const ci = i % 2 === 0 ? -0.5 : 0.5;
      y.push(500 + u0 + (EFFECT + u1) * ci + SIGMA * z());
      c.push(ci);
      site.push(`site${String(j + 1).padStart(2, '0')}`);
    }
  });
  return { data: { y, c, site }, sizes };
}

interface Row {
  label: string;
  se: number;
  df: number;
  crit: number;
  lo: number;
  hi: number;
  p: number;
}

export default function KRvsSatDemo() {
  const [K, setK] = useState(5);
  const [layout, setLayout] = useState<'equal' | 'unequal'>('unequal');
  const [slopeSD, setSlopeSD] = useState(40);
  const [seed, setSeed] = useState(1);

  const out = useMemo(() => {
    const { data, sizes } = simulateSites(K, layout === 'unequal', slopeSD, seed);
    let fit: LmerFit;
    try {
      fit = lmer('y ~ c + (1 + c | site)', data, { optimizer: { method: 'bfgs' } });
    } catch {
      return null;
    }
    const est = fit.beta[1];
    const sat = coefTable(fit)[1];
    const kr = krContrast(fit, [0, 1]);
    const row = (label: string, se: number, df: number, p: number): Row => {
      const crit = Number.isFinite(df) ? qT2(0.05, df) : 1.959964;
      return { label, se, df, crit, lo: est - crit * se, hi: est + crit * se, p };
    };
    const rows = [
      row('Wald z', fit.se[1], Infinity, coefTable(fit, 'wald')[1].p),
      row('Satterthwaite t', sat.se, sat.df, sat.p),
      row('Kenward–Roger t', kr.se, kr.df, kr.p),
    ];
    return { fit, est, rows, sizes, seUnadj: kr.seUnadjusted, slopeHat: fit.varcorr[0].sd[1] };
  }, [K, layout, slopeSD, seed]);

  const W = 640;
  const m = { top: 14, right: 20, bottom: 42, left: 140 };
  const rowH = 34;
  const H = m.top + m.bottom + 3 * rowH;
  const lo = out ? Math.min(-20, ...out.rows.map((r) => r.lo)) : -100;
  const hi = out ? Math.max(EFFECT + 20, ...out.rows.map((r) => r.hi)) : 100;
  const span = Math.min(Math.max(hi - lo, 40), 600);
  const dom: [number, number] = [Math.max(lo, (lo + hi) / 2 - span / 2), Math.min(hi, (lo + hi) / 2 + span / 2)];
  const sx = linearScale(dom, [m.left, W - m.right]);
  const clamp = (v: number) => Math.max(m.left, Math.min(W - m.right, sx(v)));

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of sites" value={K} min={3} max={12} step={1} onChange={setK} />
        <Segmented
          label="Site sizes"
          options={[
            { value: 'equal', label: 'Equal (14 each)' },
            { value: 'unequal', label: 'Unequal' },
          ]}
          value={layout}
          onChange={setLayout}
        />
        <Slider label="Between-site SD of the effect" value={slopeSD} min={0} max={80} step={5} onChange={setSlopeSD} />
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New dataset
        </button>
      </div>
      {out ? (
        <>
          <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="95% confidence intervals for the average effect from three methods">
            {niceTicks(dom[0], dom[1], 6).map((v) => (
              <g key={v}>
                <line className="grid" x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} />
                <text className="tick" x={sx(v)} y={H - m.bottom + 15} textAnchor="middle">
                  {v}
                </text>
              </g>
            ))}
            {dom[0] < 0 && dom[1] > 0 && <line x1={sx(0)} x2={sx(0)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeWidth={1.2} />}
            {out.rows.map((r, i) => {
              const y = m.top + (i + 0.5) * rowH;
              return (
                <g key={r.label}>
                  <text className="label" x={m.left - 10} y={y + 4} textAnchor="end">
                    {r.label}
                  </text>
                  <line x1={clamp(r.lo)} x2={clamp(r.hi)} y1={y} y2={y} stroke="var(--accent)" strokeWidth={2.5} strokeLinecap="round" />
                  <circle cx={sx(out.est)} cy={y} r={4.5} fill="var(--accent)" />
                </g>
              );
            })}
            <text className="label" x={(m.left + W - m.right) / 2} y={H - 6} textAnchor="middle">
              Average effect of the treatment, with 95% confidence interval (true value {EFFECT})
            </text>
          </svg>
          <div className="arena-table-wrap">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>SE</th>
                  <th>df</th>
                  <th>Critical value</th>
                  <th>95% CI</th>
                  <th>p</th>
                </tr>
              </thead>
              <tbody>
                {out.rows.map((r) => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td>{r.se.toFixed(2)}</td>
                    <td>{Number.isFinite(r.df) ? r.df.toFixed(2) : '∞'}</td>
                    <td>{r.crit.toFixed(2)}</td>
                    <td>
                      [{r.lo.toFixed(1)}, {r.hi.toFixed(1)}]
                    </td>
                    <td>{r.p < 0.001 ? '< .001' : r.p.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="demo-readout">
            <span>
              Estimate: <b>{out.est.toFixed(1)}</b>
            </span>
            <span>
              Site sizes: <b>{out.sizes.join(', ')}</b>
            </span>
            <span>
              Estimated SD of the effect: <b>{out.slopeHat.toFixed(1)}</b>
              {out.fit.singular ? ' (singular fit)' : ''}
            </span>
            <span>
              KR inflates the SE by <b>{((100 * (out.rows[2].se - out.seUnadj)) / out.seUnadj).toFixed(1)}%</b>
            </span>
          </div>
        </>
      ) : (
        <p className="demo-note">This dataset could not be fitted; press New dataset.</p>
      )}
    </div>
  );
}
