import { linearScale, niceTicks } from '../ui';

/**
 * A small line chart for the Design & data demos: several curves over a shared x axis (linear or log), each labelled
 * directly at its right end, optional dashed reference lines and highlighted points. Text is drawn in text colours;
 * curves are told apart by their labels and dash patterns, not by colour alone.
 */
export interface Curve {
  x: number[];
  y: number[];
  label?: string;
  color?: string;
  dashed?: boolean;
  width?: number;
  /** Fade the curve (context curves behind the highlighted one). */
  faint?: boolean;
}

export interface HLine {
  y: number;
  label?: string;
  color?: string;
  /** Put the label under the line (default: above). */
  below?: boolean;
}

export interface Marker {
  x: number;
  y: number;
  label?: string;
  color?: string;
}

const logTicks = (lo: number, hi: number) => {
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
    }
  return out;
};

export default function CurvePlot(props: {
  curves: Curve[];
  xDomain: [number, number];
  yDomain: [number, number];
  xLabel: string;
  yLabel: string;
  logX?: boolean;
  width?: number;
  height?: number;
  hlines?: HLine[];
  markers?: Marker[];
  yFormat?: (v: number) => string;
  /** Right margin reserved for the curve labels. */
  labelSpace?: number;
  ariaLabel: string;
}) {
  const { curves, xDomain, yDomain, xLabel, yLabel, logX, width = 640, height = 280, hlines, markers, yFormat, labelSpace = 90, ariaLabel } = props;
  const W = width;
  const H = height;
  const m = { top: 14, right: labelSpace, bottom: 42, left: 56 };
  const tx = logX ? Math.log10 : (v: number) => v;
  const sx0 = linearScale([tx(xDomain[0]), tx(xDomain[1])], [m.left, W - m.right]);
  const sx = (v: number) => sx0(tx(v));
  const syRaw = linearScale(yDomain, [H - m.bottom, m.top]);
  const sy = (v: number) => Math.max(m.top - 2, Math.min(H - m.bottom + 2, syRaw(v)));
  const xt = logX ? logTicks(xDomain[0], xDomain[1]) : niceTicks(xDomain[0], xDomain[1], 6);
  const yt = niceTicks(yDomain[0], yDomain[1], 5);
  const f = yFormat ?? ((v: number) => String(v));

  // Direct labels at the right end of each curve, nudged apart so they do not overlap.
  const labels = curves
    .map((c, i) => ({ i, text: c.label, y: sy(c.y[c.y.length - 1]) }))
    .filter((l) => l.text)
    .sort((a, b) => a.y - b.y);
  for (let k = 1; k < labels.length; k++) if (labels[k].y - labels[k - 1].y < 13) labels[k].y = labels[k - 1].y + 13;

  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {f(v)}
          </text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
          {v}
        </text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {hlines?.map((h, i) => (
        <g key={`h${i}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color ?? 'var(--c-decide)'} strokeWidth={1.3} strokeDasharray="4 3" />
          {h.label && (
            <text x={m.left + 6} y={h.below ? sy(h.y) + 14 : sy(h.y) - 5} className="tick">
              {h.label}
            </text>
          )}
        </g>
      ))}
      {curves.map((c, i) => {
        let d = '';
        c.x.forEach((xv, j) => {
          const yv = c.y[j];
          if (!Number.isFinite(yv)) return;
          d += `${d ? 'L' : 'M'}${sx(xv).toFixed(1)},${sy(yv).toFixed(1)}`;
        });
        return (
          <path
            key={i}
            d={d}
            fill="none"
            stroke={c.color ?? 'var(--accent)'}
            strokeWidth={c.width ?? 1.8}
            strokeDasharray={c.dashed ? '5 4' : undefined}
            opacity={c.faint ? 0.45 : 1}
          />
        );
      })}
      {labels.map((l) => (
        <text key={`l${l.i}`} x={W - m.right + 6} y={l.y + 4} className="tick" style={curves[l.i].faint ? undefined : { fill: 'var(--text)' }}>
          {l.text}
        </text>
      ))}
      {markers?.map((p, i) => (
        <g key={`m${i}`}>
          <circle cx={sx(p.x)} cy={sy(p.y)} r={5} fill={p.color ?? 'var(--accent)'} stroke="var(--bg-elev)" strokeWidth={2} />
          {p.label && (
            <text x={sx(p.x) + 8} y={sy(p.y) - 8} className="tick" style={{ fill: 'var(--text)' }}>
              {p.label}
            </text>
          )}
        </g>
      ))}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
        {xLabel}
      </text>
      <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
        {yLabel}
      </text>
    </svg>
  );
}
