/**
 * Derivative-free minimization with simple bounds: Nelder–Mead, with points projected into the box and restarts
 * from the best point until a restart no longer improves the objective (restarts make Nelder–Mead much more
 * reliable). lme4 uses BOBYQA by default; on the smooth, low-dimensional profiled deviance both reach the same
 * optimum to the tolerances the tests check.
 */

export interface MinimizeOptions {
  lower?: number[];
  upper?: number[];
  /** Initial simplex step per coordinate. Default 0.2 (on the scale of the relative covariance factor). */
  step?: number;
  /** Stop when the spread of objective values in the simplex is below this. Default 1e-10. */
  ftol?: number;
  /** Stop when the simplex is smaller than this in every coordinate. Default 1e-8. */
  xtol?: number;
  maxEvals?: number;
  maxRestarts?: number;
}

export interface MinimizeResult {
  x: number[];
  value: number;
  evals: number;
  converged: boolean;
}

export function nelderMead(fn: (x: number[]) => number, x0: number[], opts: MinimizeOptions = {}): MinimizeResult {
  const d = x0.length;
  const lower = opts.lower ?? x0.map(() => -Infinity);
  const upper = opts.upper ?? x0.map(() => Infinity);
  const ftol = opts.ftol ?? 1e-10;
  const xtol = opts.xtol ?? 1e-8;
  const maxEvals = opts.maxEvals ?? 2000 * (d + 1);
  const maxRestarts = opts.maxRestarts ?? 8;
  let evals = 0;
  const clamp = (x: number[]) => x.map((v, i) => Math.min(upper[i], Math.max(lower[i], v)));
  const f = (x: number[]) => {
    evals++;
    const v = fn(x);
    return Number.isFinite(v) ? v : Infinity;
  };

  if (d === 0) return { x: [], value: f([]), evals, converged: true };

  let best = clamp(x0);
  let bestVal = f(best);
  let step = opts.step ?? 0.2;
  let converged = false;

  for (let restart = 0; restart <= maxRestarts && evals < maxEvals; restart++) {
    // Initial simplex around the current best point; step away from a bound if it would leave the box.
    const pts: number[][] = [best];
    const vals: number[] = [bestVal];
    for (let i = 0; i < d; i++) {
      const p = [...best];
      const h = step * Math.max(1, Math.abs(best[i]));
      p[i] = best[i] + h <= upper[i] ? best[i] + h : best[i] - h;
      const c = clamp(p);
      pts.push(c);
      vals.push(f(c));
    }
    let localConverged = false;
    while (evals < maxEvals) {
      const order = vals.map((_, i) => i).sort((a, b) => vals[a] - vals[b]);
      const P = order.map((i) => pts[i]);
      const V = order.map((i) => vals[i]);
      pts.splice(0, pts.length, ...P);
      vals.splice(0, vals.length, ...V);
      const spreadF = V[d] - V[0];
      let spreadX = 0;
      for (let i = 1; i <= d; i++) for (let j = 0; j < d; j++) spreadX = Math.max(spreadX, Math.abs(P[i][j] - P[0][j]));
      if (spreadF <= ftol * (1 + Math.abs(V[0])) && spreadX <= xtol * (1 + Math.max(...P[0].map(Math.abs)))) {
        localConverged = true;
        break;
      }
      // Centroid of all but the worst point.
      const cen = new Array(d).fill(0);
      for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) cen[j] += P[i][j] / d;
      const at = (t: number) => clamp(cen.map((c, j) => c + t * (P[d][j] - c)));
      const xr = at(-1);
      const fr = f(xr);
      if (fr < V[0]) {
        const xe = at(-2);
        const fe = f(xe);
        if (fe < fr) (pts[d] = xe), (vals[d] = fe);
        else (pts[d] = xr), (vals[d] = fr);
      } else if (fr < V[d - 1]) {
        pts[d] = xr;
        vals[d] = fr;
      } else {
        const outside = fr < V[d];
        const xc = at(outside ? -0.5 : 0.5);
        const fc = f(xc);
        if (fc < (outside ? fr : V[d])) {
          pts[d] = xc;
          vals[d] = fc;
        } else {
          // Shrink toward the best point.
          for (let i = 1; i <= d; i++) {
            pts[i] = clamp(P[i].map((v, j) => P[0][j] + 0.5 * (v - P[0][j])));
            vals[i] = f(pts[i]);
          }
        }
      }
    }
    const i0 = vals.indexOf(Math.min(...vals));
    const improvement = bestVal - vals[i0];
    if (vals[i0] <= bestVal) {
      best = pts[i0];
      bestVal = vals[i0];
    }
    if (localConverged && restart > 0 && improvement <= ftol * (1 + Math.abs(bestVal)) * 10) {
      converged = true;
      break;
    }
    step = Math.max(step * 0.5, 1e-3);
  }
  return { x: best, value: bestVal, evals, converged };
}
