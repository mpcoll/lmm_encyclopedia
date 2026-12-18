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
  /** 'nelder-mead' (default for single fits) or 'bfgs' (box-constrained quasi-Newton, used for refits). */
  method?: 'nelder-mead' | 'bfgs';
}

/** Minimize with the method named in the options. */
export function minimize(fn: (x: number[]) => number, x0: number[], opts: MinimizeOptions = {}): MinimizeResult {
  return opts.method === 'bfgs' ? boxBFGS(fn, x0, opts) : nelderMead(fn, x0, opts);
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

/**
 * Quasi-Newton (BFGS) minimization with simple bounds, for smooth objectives: the gradient is taken by central
 * differences (one-sided at a bound), variables sitting at a bound with the gradient pushing outward are held
 * fixed, and steps are projected back into the box with a backtracking line search. On the profiled deviance it
 * needs several times fewer evaluations than Nelder–Mead, which matters when a model is refitted hundreds of
 * times in a simulation. Returns the same result type as nelderMead.
 */
export function boxBFGS(fn: (x: number[]) => number, x0: number[], opts: MinimizeOptions & { gtol?: number } = {}): MinimizeResult {
  // A quasi-Newton path can run into a bound and stop there although the optimum is inside the box (the profiled
  // deviance is not convex). When the result sits on a bound, restart once from a point moved off it and keep the
  // better of the two.
  const first = bfgsOnce(fn, x0, opts);
  const lower = opts.lower ?? x0.map(() => -Infinity);
  const upper = opts.upper ?? x0.map(() => Infinity);
  const onBound = first.x.some((v, i) => v <= lower[i] || v >= upper[i]);
  if (!onBound) return first;
  const moved = first.x.map((v, i) => {
    if (v <= lower[i]) return lower[i] + (x0[i] > lower[i] ? Math.max(0.5 * (x0[i] - lower[i]), 0.1) : 0.1);
    if (v >= upper[i]) return upper[i] - (x0[i] < upper[i] ? Math.max(0.5 * (upper[i] - x0[i]), 0.1) : 0.1);
    return v;
  });
  const second = bfgsOnce(fn, moved, opts);
  const best = second.value < first.value ? second : first;
  return { ...best, evals: first.evals + second.evals };
}

function bfgsOnce(fn: (x: number[]) => number, x0: number[], opts: MinimizeOptions & { gtol?: number }): MinimizeResult {
  const d = x0.length;
  const lower = opts.lower ?? x0.map(() => -Infinity);
  const upper = opts.upper ?? x0.map(() => Infinity);
  const ftol = opts.ftol ?? 1e-10;
  const gtol = opts.gtol ?? 1e-5;
  const maxEvals = opts.maxEvals ?? 500 * (d + 1);
  let evals = 0;
  const clamp = (x: number[]) => x.map((v, i) => Math.min(upper[i], Math.max(lower[i], v)));
  const f = (x: number[]) => {
    evals++;
    const v = fn(x);
    return Number.isFinite(v) ? v : Infinity;
  };
  if (d === 0) return { x: [], value: f([]), evals, converged: true };

  const grad = (x: number[], fx: number): number[] => {
    const g = new Array(d).fill(0);
    for (let i = 0; i < d; i++) {
      const h = 1e-5 * Math.max(1, Math.abs(x[i]));
      const up = x[i] + h <= upper[i];
      const dn = x[i] - h >= lower[i];
      const xp = [...x];
      const xm = [...x];
      if (up && dn) {
        xp[i] += h;
        xm[i] -= h;
        g[i] = (f(xp) - f(xm)) / (2 * h);
      } else if (up) {
        // At the lower bound: second-order one-sided difference.
        xp[i] += h;
        const x2 = [...x];
        x2[i] += 2 * h;
        g[i] = (-3 * fx + 4 * f(xp) - f(x2)) / (2 * h);
      } else {
        xm[i] -= h;
        const x2 = [...x];
        x2[i] -= 2 * h;
        g[i] = (3 * fx - 4 * f(xm) + f(x2)) / (2 * h);
      }
      if (!Number.isFinite(g[i])) g[i] = 0;
    }
    return g;
  };

  let x = clamp(x0);
  let fx = f(x);
  let g = grad(x, fx);
  let H: number[][] = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => (i === j ? 1 : 0)));
  const resetH = () => {
    H = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => (i === j ? 1 : 0)));
  };
  let converged = false;
  let stall = 0;

  while (evals < maxEvals) {
    // Variables held at a bound: at the bound with the negative gradient pointing out of the box.
    const atBound = x.map((v, i) => (v <= lower[i] && g[i] > 0) || (v >= upper[i] && g[i] < 0));
    let pgNorm = 0;
    for (let i = 0; i < d; i++) if (!atBound[i]) pgNorm = Math.max(pgNorm, Math.abs(g[i]));
    if (pgNorm <= gtol * (1 + Math.abs(fx)) * 1e-2 || pgNorm <= gtol) {
      converged = true;
      break;
    }
    const p = new Array(d).fill(0);
    for (let i = 0; i < d; i++) {
      if (atBound[i]) continue;
      let s = 0;
      for (let j = 0; j < d; j++) if (!atBound[j]) s -= H[i][j] * g[j];
      p[i] = s;
    }
    let slope = 0;
    for (let i = 0; i < d; i++) slope += p[i] * g[i];
    if (!(slope < 0)) {
      // Not a descent direction: fall back to steepest descent.
      resetH();
      for (let i = 0; i < d; i++) p[i] = atBound[i] ? 0 : -g[i];
      slope = -p.reduce((s, v) => s + v * v, 0);
    }
    // Backtracking (Armijo) line search along the projected path.
    let alpha = 1;
    let xn = x;
    let fn2 = fx;
    let accepted = false;
    for (let it = 0; it < 30 && evals < maxEvals; it++) {
      xn = clamp(x.map((v, i) => v + alpha * p[i]));
      fn2 = f(xn);
      let dir = 0;
      for (let i = 0; i < d; i++) dir += g[i] * (xn[i] - x[i]);
      if (fn2 <= fx + 1e-4 * Math.min(dir, 0)) {
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      if (stall++ > 0) {
        converged = pgNorm < 1e-2;
        break;
      }
      resetH();
      continue;
    }
    const gn = grad(xn, fn2);
    const s = xn.map((v, i) => v - x[i]);
    const yv = gn.map((v, i) => v - g[i]);
    const sy = s.reduce((a, v, i) => a + v * yv[i], 0);
    const df = fx - fn2;
    x = xn;
    g = gn;
    fx = fn2;
    if (sy > 1e-12) {
      // BFGS update of the inverse Hessian.
      const Hy = H.map((row) => row.reduce((a, v, j) => a + v * yv[j], 0));
      const yHy = yv.reduce((a, v, i) => a + v * Hy[i], 0);
      for (let i = 0; i < d; i++)
        for (let j = 0; j < d; j++) H[i][j] += ((sy + yHy) * s[i] * s[j]) / (sy * sy) - (Hy[i] * s[j] + s[i] * Hy[j]) / sy;
    }
    if (df <= ftol * (1 + Math.abs(fx))) {
      if (stall++ > 2) {
        converged = true;
        break;
      }
    } else stall = 0;
  }
  return { x, value: fx, evals, converged };
}
