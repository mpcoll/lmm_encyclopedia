/**
 * Small dense linear algebra for the mixed-model fitter. Matrices are row-major Float64Arrays with explicit sizes;
 * everything here is O(n^3) at most and meant for the sizes the site's demos use (a few hundred columns).
 */

export interface Mat {
  rows: number;
  cols: number;
  data: Float64Array;
}

export function zeros(rows: number, cols: number): Mat {
  return { rows, cols, data: new Float64Array(rows * cols) };
}

export function identity(n: number): Mat {
  const m = zeros(n, n);
  for (let i = 0; i < n; i++) m.data[i * n + i] = 1;
  return m;
}

export function get(m: Mat, i: number, j: number): number {
  return m.data[i * m.cols + j];
}

export function fromRows(rows: number[][]): Mat {
  const r = rows.length;
  const c = r ? rows[0].length : 0;
  const m = zeros(r, c);
  rows.forEach((row, i) => row.forEach((v, j) => (m.data[i * c + j] = v)));
  return m;
}

export function toRows(m: Mat): number[][] {
  return Array.from({ length: m.rows }, (_, i) => Array.from(m.data.subarray(i * m.cols, (i + 1) * m.cols)));
}

export function copy(m: Mat): Mat {
  return { rows: m.rows, cols: m.cols, data: new Float64Array(m.data) };
}

/** C = A B. */
export function matmul(a: Mat, b: Mat): Mat {
  if (a.cols !== b.rows) throw new Error(`matmul: ${a.rows}x${a.cols} times ${b.rows}x${b.cols}`);
  const c = zeros(a.rows, b.cols);
  const { data: A } = a;
  const { data: B } = b;
  const C = c.data;
  const n = b.cols;
  for (let i = 0; i < a.rows; i++) {
    for (let k = 0; k < a.cols; k++) {
      const aik = A[i * a.cols + k];
      if (aik === 0) continue;
      const bo = k * n;
      const co = i * n;
      for (let j = 0; j < n; j++) C[co + j] += aik * B[bo + j];
    }
  }
  return c;
}

/** C = A' B. */
export function crossprod(a: Mat, b: Mat): Mat {
  if (a.rows !== b.rows) throw new Error('crossprod: row mismatch');
  const c = zeros(a.cols, b.cols);
  const C = c.data;
  for (let k = 0; k < a.rows; k++) {
    for (let i = 0; i < a.cols; i++) {
      const aki = a.data[k * a.cols + i];
      if (aki === 0) continue;
      for (let j = 0; j < b.cols; j++) C[i * b.cols + j] += aki * b.data[k * b.cols + j];
    }
  }
  return c;
}

export function matvec(a: Mat, x: ArrayLike<number>): Float64Array {
  const y = new Float64Array(a.rows);
  for (let i = 0; i < a.rows; i++) {
    let s = 0;
    const o = i * a.cols;
    for (let j = 0; j < a.cols; j++) s += a.data[o + j] * x[j];
    y[i] = s;
  }
  return y;
}

/** A' x. */
export function tmatvec(a: Mat, x: ArrayLike<number>): Float64Array {
  const y = new Float64Array(a.cols);
  for (let i = 0; i < a.rows; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const o = i * a.cols;
    for (let j = 0; j < a.cols; j++) y[j] += a.data[o + j] * xi;
  }
  return y;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Lower Cholesky factor of a symmetric positive-definite matrix, in place on a copy (only the lower triangle of the
 * input is read). Returns null if the matrix is not positive definite.
 */
export function cholesky(a: Mat): Mat | null {
  // Envelope (profile) Cholesky: L has no fill-in left of the first nonzero of each row of A, so the inner
  // products start at the later of the two rows' first nonzeros. For lme4's ordering (the grouping factor with
  // the most levels first, block-diagonal) this skips most of the work.
  const n = a.rows;
  const L = zeros(n, n);
  const A = a.data;
  const Ld = L.data;
  const first = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let f = i;
    for (let k = 0; k < i; k++)
      if (A[i * n + k] !== 0) {
        f = k;
        break;
      }
    first[i] = f;
  }
  for (let j = 0; j < n; j++) {
    const jo = j * n;
    const fj = first[j];
    let d = A[jo + j];
    for (let k = fj; k < j; k++) d -= Ld[jo + k] * Ld[jo + k];
    if (!(d > 0)) return null;
    const ljj = Math.sqrt(d);
    Ld[jo + j] = ljj;
    for (let i = j + 1; i < n; i++) {
      const fi = first[i];
      if (fi > j) continue; // L[i, j] = 0 outside the envelope
      const io = i * n;
      let s = A[io + j];
      for (let k = fi > fj ? fi : fj; k < j; k++) s -= Ld[io + k] * Ld[jo + k];
      Ld[io + j] = s / ljj;
    }
  }
  return L;
}

/** Solve L x = b for lower-triangular L (b may be a vector). */
export function forwardSolve(L: Mat, b: ArrayLike<number>): Float64Array {
  const n = L.rows;
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    const io = i * n;
    for (let k = 0; k < i; k++) s -= L.data[io + k] * x[k];
    x[i] = s / L.data[io + i];
  }
  return x;
}

/** Solve L' x = b for lower-triangular L. */
export function backSolveT(L: Mat, b: ArrayLike<number>): Float64Array {
  const n = L.rows;
  const x = Float64Array.from(b as ArrayLike<number>);
  for (let i = n - 1; i >= 0; i--) {
    x[i] /= L.data[i * n + i];
    const xi = x[i];
    for (let k = 0; k < i; k++) x[k] -= L.data[i * n + k] * xi;
  }
  return x;
}

/** Solve L X = B column by column, for a matrix B. */
export function forwardSolveMat(L: Mat, B: Mat): Mat {
  const n = L.rows;
  const X = copy(B);
  const m = B.cols;
  const Xd = X.data;
  for (let i = 0; i < n; i++) {
    const io = i * n;
    const xo = i * m;
    for (let k = 0; k < i; k++) {
      const lik = L.data[io + k];
      if (lik === 0) continue;
      const ko = k * m;
      for (let j = 0; j < m; j++) Xd[xo + j] -= lik * Xd[ko + j];
    }
    const lii = L.data[io + i];
    for (let j = 0; j < m; j++) Xd[xo + j] /= lii;
  }
  return X;
}

/** Inverse of an SPD matrix from its lower Cholesky factor: (L L')^{-1}. */
export function cholInverse(L: Mat): Mat {
  const n = L.rows;
  const inv = zeros(n, n);
  const e = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    e.fill(0);
    e[j] = 1;
    const col = backSolveT(L, forwardSolve(L, e));
    for (let i = 0; i < n; i++) inv.data[i * n + j] = col[i];
  }
  return inv;
}

/** Sum of log diagonal entries, times 2: log det(L L'). */
export function logDetChol(L: Mat): number {
  let s = 0;
  for (let i = 0; i < L.rows; i++) s += Math.log(L.data[i * L.rows + i]);
  return 2 * s;
}

/** Solve a small symmetric positive-definite system A x = b. Throws if A is not positive definite. */
export function solveSPD(a: Mat, b: ArrayLike<number>): Float64Array {
  const L = cholesky(a);
  if (!L) throw new Error('solveSPD: matrix is not positive definite');
  return backSolveT(L, forwardSolve(L, b));
}

/**
 * Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations. Returns eigenvalues in decreasing order and
 * eigenvectors as the columns of `vectors`. Adequate for the small matrices used in F tests (a few rows).
 */
export function symEigen(a: Mat, tol = 1e-14, maxSweeps = 100): { values: number[]; vectors: Mat } {
  const n = a.rows;
  const A = copy(a).data;
  const V = identity(n).data;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i * n + j] ** 2;
    if (off < tol * tol) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k * n + p];
          const akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p * n + k];
          const aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k * n + p];
          const vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j * n + j] - A[i * n + i]);
  const vectors = zeros(n, n);
  order.forEach((src, dst) => {
    for (let k = 0; k < n; k++) vectors.data[k * n + dst] = V[k * n + src];
  });
  return { values: order.map((i) => A[i * n + i]), vectors };
}
