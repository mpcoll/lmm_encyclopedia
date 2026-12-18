import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { nelderMead, boxBFGS, type MinimizeResult } from '../../../lib/lmm/optimize';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * Two optimizers on the same two-parameter criterion: y ~ c + (1 | subj) + (1 | item) has θ = (θ_subj, θ_item).
 * The REML criterion is drawn as filled contour bands over a grid of θ; every evaluation of each optimizer is drawn
 * as a dot, and the path of its best point so far as a line. A loose stopping tolerance shows how optimizers can
 * stop at different points of a flat criterion.
 */
const GRID = 46;

interface Trace {
  pts: [number, number, number][];
  res: MinimizeResult;
}

function traced(run: (f: (x: number[]) => number) => MinimizeResult, model: LmerModel): Trace {
  const pts: [number, number, number][] = [];
  const res = run((x) => {
    const v = model.evaluate(x)?.objective ?? Infinity;
    pts.push([x[0], x[1], v]);
    return v;
  });
  return { pts, res };
}

export default function OptimizerPathsDemo() {
  const [nSubj, setNSubj] = useState(16);
  const [nItem, setNItem] = useState(6);
  const [itemSD, setItemSD] = useState(20);
  const [tol, setTol] = useState<'strict' | 'loose'>('strict');
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const spec: SimSpec = {
      nSubj,
      nItem,
      reps: 2,
      layout: 'within',
      beta: [500, 20],
      subj: { int: 60, slope: 0, cor: 0 },
      item: { int: itemSD, slope: 0, cor: 0 },
      sigma: 100,
    };
    const lay = simLayout(spec);
    const data = layoutData(spec, lay, simulateY(spec, lay, seed));
    const formula = 'y ~ c + (1 | subj) + (1 | item)';
    const model = LmerModel.fromDesign(buildDesign(formula, data), true);
    const lower = [0, 0];
    const start = [1, 1];
    const ftol = tol === 'strict' ? 1e-10 : 1e-3;
    const nm = traced((f) => nelderMead(f, start, { lower, ftol, xtol: tol === 'strict' ? 1e-8 : 1e-2, maxRestarts: tol === 'strict' ? 8 : 0 }), model);
    // As the site's fitter does: the criterion depends on each θ here only through θ², so the quasi-Newton search runs
    // without the bounds θ ≥ 0 (at θ = 0 the criterion is flat, and a bounded search could stop there) and the signs
    // are dropped afterwards.
    const bfRaw = traced((f) => boxBFGS(f, start, { ftol, gtol: tol === 'strict' ? 1e-5 : 2e-3 }), model);
    const bf: Trace = {
      pts: bfRaw.pts.map(([a, b, v]) => [Math.abs(a), Math.abs(b), v]),
      res: { ...bfRaw.res, x: bfRaw.res.x.map(Math.abs) },
    };
    // Grid of the criterion, relative to the best value found.
    const best = Math.min(nm.res.value, bf.res.value);
    const xMax = Math.max(1.4, 1.3 * Math.max(nm.res.x[0], bf.res.x[0]));
    const yMax = Math.max(1.4, 1.3 * Math.max(nm.res.x[1], bf.res.x[1]));
    const grid: number[][] = [];
    for (let i = 0; i < GRID; i++) {
      const row: number[] = [];
      for (let j = 0; j < GRID; j++) {
        const t1 = (xMax * (j + 0.5)) / GRID;
        const t2 = (yMax * (i + 0.5)) / GRID;
        row.push((model.evaluate([t1, t2])?.objective ?? Infinity) - best);
      }
      grid.push(row);
    }
    const summarize = (t: Trace) => {
      const s = model.evaluate(t.res.x)!;
      const sigma = model.sigmaOf(s);
      return { evals: t.res.evals, theta: t.res.x, crit: t.res.value, sdSubj: t.res.x[0] * sigma, sdItem: t.res.x[1] * sigma, beta: s.beta[1], sigma };
    };
    return { nm, bf, grid, xMax, yMax, best, rows: [summarize(nm), summarize(bf)] };
  }, [nSubj, nItem, itemSD, tol, seed]);

  const W = 640;
  const H = 400;
  const m = { top: 14, right: 16, bottom: 44, left: 60 };
  const sx = linearScale([0, res.xMax], [m.left, W - m.right]);
  const sy = linearScale([0, res.yMax], [H - m.bottom, m.top]);
  const cw = (W - m.left - m.right) / GRID;
  const ch = (H - m.top - m.bottom) / GRID;
  // Contour bands: criterion within 0.5, 1, 2, 4, 8, 16 of the minimum.
  const bands = [0.5, 1, 2, 4, 8, 16];
  const bandOf = (v: number) => bands.findIndex((b) => v <= b);
  const path = (pts: [number, number, number][]) => {
    let bestV = Infinity;
    const keep: [number, number][] = [];
    for (const [a, b, v] of pts)
      if (v < bestV) {
        bestV = v;
        keep.push([a, b]);
      }
    return keep.map(([a, b], k) => `${k ? 'L' : 'M'}${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join('');
  };
  const series = [
    { t: res.nm, name: 'Nelder–Mead', color: 'var(--c-decide)', shape: 'circle' },
    { t: res.bf, name: 'Quasi-Newton (BFGS)', color: 'var(--accent)', shape: 'square' },
  ];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={4} max={40} step={2} onChange={setNSubj} />
        <Slider label="Items" value={nItem} min={2} max={30} step={1} onChange={setNItem} />
        <Slider label="True item SD" value={itemSD} min={0} max={80} step={5} unit="ms" onChange={setItemSD} />
      </div>
      <div className="demo-row">
        <Segmented
          label="Stopping rule"
          options={[
            { value: 'strict', label: 'Strict (default)' },
            { value: 'loose', label: 'Loose' },
          ]}
          value={tol}
          onChange={setTol}
        />
        <div className="spin-buttons" style={{ alignSelf: 'flex-end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
            New dataset
          </button>
        </div>
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="REML criterion over two covariance parameters, with the evaluations of two optimizers">
        {res.grid.map((row, i) =>
          row.map((v, j) => {
            const b = bandOf(v);
            if (b < 0) return null;
            return (
              <rect
                key={`${i}-${j}`}
                x={m.left + j * cw}
                y={H - m.bottom - (i + 1) * ch}
                width={cw}
                height={ch}
                shapeRendering="crispEdges"
                fill="var(--c-math)"
                opacity={0.42 - 0.06 * b}
              />
            );
          }),
        )}
        {niceTicks(0, res.xMax, 6).map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" opacity={0.5} />
            <text x={sx(v)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(0, res.yMax, 5).map((v) => (
          <g key={`y${v}`}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" opacity={0.5} />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {series.map((sr) => (
          <g key={sr.name}>
            {sr.t.pts.map(([a, b], k) =>
              sr.shape === 'circle' ? (
                <circle key={k} cx={sx(Math.min(a, res.xMax))} cy={sy(Math.min(b, res.yMax))} r={1.8} fill={sr.color} opacity={0.55} />
              ) : (
                <rect key={k} x={sx(Math.min(a, res.xMax)) - 1.8} y={sy(Math.min(b, res.yMax)) - 1.8} width={3.6} height={3.6} fill={sr.color} opacity={0.55} />
              ),
            )}
            <path d={path(sr.t.pts)} fill="none" stroke={sr.color} strokeWidth={1.6} />
            <circle cx={sx(sr.t.res.x[0])} cy={sy(sr.t.res.x[1])} r={5} fill="none" stroke={sr.color} strokeWidth={2} />
          </g>
        ))}
        <circle cx={sx(1)} cy={sy(1)} r={4} fill="var(--text)" />
        <text x={sx(1) + 7} y={sy(1) - 6} className="tick" style={{ fill: 'var(--text)' }}>
          start (θ = 1, 1)
        </text>
        <text x={(m.left + W - m.right) / 2} y={H - 8} className="label" textAnchor="middle">
          θ participants (participant SD / residual SD)
        </text>
        <text transform={`translate(16 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          θ items (item SD / residual SD)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>Nelder–Mead (dots: every evaluation; line: best point so far)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>Quasi-Newton BFGS (squares)</span>
        <span>Shaded bands: criterion within 0.5, 1, 2, 4, 8 and 16 of the minimum (darker = closer)</span>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Optimizer</th>
              <th>Evaluations</th>
              <th>θ (participants, items)</th>
              <th>Criterion − best</th>
              <th>Participant SD</th>
              <th>Item SD</th>
              <th>Effect of c</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r, k) => (
              <tr key={k}>
                <td>{series[k].name}</td>
                <td>{r.evals}</td>
                <td>
                  {r.theta[0].toFixed(3)}, {r.theta[1].toFixed(3)}
                </td>
                <td>{(r.crit - res.best).toExponential(1)}</td>
                <td>{r.sdSubj.toFixed(2)}</td>
                <td>{r.sdItem.toFixed(2)}</td>
                <td>{r.beta.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
