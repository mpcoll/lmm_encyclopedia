/**
 * Shared pieces for the demos of the "Testing fixed effects" pages: a dot chart of rejection rates with 95%
 * Monte Carlo intervals, reference densities (normal, t, χ²) and a seeded few-participants design.
 */
import { linearScale, niceTicks } from '../ui';
import { wilson } from '../../../lib/lmm/montecarlo';

/** log Γ(x) (Lanczos), for the densities below. */
export function logGamma(x: number): number {
  const g = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x;
  const tmp = x + 5.5 - (x + 0.5) * Math.log(x + 5.5);
  let ser = 1.000000000190015;
  for (const c of g) ser += c / ++y;
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

export const dnorm = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
export function dt(x: number, df: number): number {
  if (!Number.isFinite(df) || df > 1e6) return dnorm(x);
  return Math.exp(logGamma((df + 1) / 2) - logGamma(df / 2) - 0.5 * Math.log(df * Math.PI) - ((df + 1) / 2) * Math.log(1 + (x * x) / df));
}
export function dchisq(x: number, df: number): number {
  if (x <= 0) return 0;
  return Math.exp((df / 2 - 1) * Math.log(x) - x / 2 - (df / 2) * Math.log(2) - logGamma(df / 2));
}

export const pct = (v: number, d = 1) => (Number.isFinite(v) ? `${(100 * v).toFixed(d)}%` : '–');

export interface RateRow {
  label: string;
  /** Number of p-values below alpha, and number of p-values. */
  k: number;
  n: number;
  /** Shown in muted text after the value, e.g. "reference". */
  note?: string;
}

/** Horizontal dot chart of rejection rates with 95% Wilson intervals and a dashed line at the nominal level. */
export function RateDots(props: { rows: RateRow[]; alpha?: number; power?: boolean; labelWidth?: number; width?: number }) {
  const { rows, alpha = 0.05, power = false, labelWidth = 230, width = 640 } = props;
  const W = width;
  const m = { top: 22, right: 110, bottom: 40, left: labelWidth };
  const rowH = 30;
  const H = m.top + m.bottom + rows.length * rowH;
  const stats = rows.map((r) => {
    const rate = r.n ? r.k / r.n : NaN;
    const [lo, hi] = r.n ? wilson(rate, r.n) : [NaN, NaN];
    return { ...r, rate, lo, hi };
  });
  const top = Math.max(0, ...stats.map((s) => (Number.isFinite(s.hi) ? s.hi : 0)));
  const xmax = power ? 1 : Math.max(0.15, Math.ceil(top * 20) / 20);
  const sx = linearScale([0, xmax], [m.left, W - m.right]);
  const ticks = niceTicks(0, xmax, 5);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={power ? 'Power of each method' : 'False-positive rate of each method'}>
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid" x1={sx(t)} x2={sx(t)} y1={m.top} y2={H - m.bottom} />
          <text className="tick" x={sx(t)} y={H - m.bottom + 16} textAnchor="middle">
            {Math.round(t * 100)}%
          </text>
        </g>
      ))}
      {!power && (
        <g>
          <line x1={sx(alpha)} x2={sx(alpha)} y1={m.top - 6} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="4 3" />
          <text className="tick" x={sx(alpha)} y={m.top - 10} textAnchor="middle">
            nominal {Math.round(alpha * 100)}%
          </text>
        </g>
      )}
      {stats.map((s, i) => {
        const y = m.top + (i + 0.5) * rowH;
        const inflated = !power && s.n >= 50 && s.lo > alpha;
        return (
          <g key={s.label}>
            <text className="label" x={m.left - 10} y={y + 4} textAnchor="end">
              {s.label}
            </text>
            {Number.isFinite(s.rate) && (
              <>
                <line x1={sx(s.lo)} x2={sx(Math.min(s.hi, xmax))} y1={y} y2={y} stroke="var(--text-muted)" strokeWidth={2} strokeLinecap="round" />
                <circle cx={sx(Math.min(s.rate, xmax))} cy={y} r={5} fill={inflated ? 'var(--c-pitfall)' : 'var(--accent)'} stroke="var(--bg-elev)" strokeWidth={1.5} />
                <text className="tick" x={sx(Math.min(s.hi, xmax)) + 6} y={y + 4} textAnchor="start" fill="var(--text)">
                  {pct(s.rate)}
                  {inflated ? ' · too many' : ''}
                  {s.note ? ` (${s.note})` : ''}
                </text>
              </>
            )}
          </g>
        );
      })}
      <text className="label" x={(m.left + W - m.right) / 2} y={H - 6} textAnchor="middle">
        {power ? `Power: datasets with p < ${alpha}` : `False positives: datasets with p < ${alpha} (true effect 0)`}
      </text>
    </svg>
  );
}
