/**
 * Three-level nested data for the nested-random-effects page: pupils in classes in schools, with a treatment
 * randomized to classes within each school. The same data can be labelled with class IDs that are unique across
 * schools ("A1", "A2", …, "H4") or reused in every school ("1", "2", "3", "4"), which is what turns a nested
 * formula like (1 | school) + (1 | class) into a crossed one.
 *
 *   y = β0 + β1 · treat + school[s] + class[s, k] + ε,
 *   school ~ N(0, τ_school²), class ~ N(0, τ_class²), ε ~ N(0, σ²), treat = ±0.5 (half the classes of each school).
 */
import type { Data } from './design';
import { LmerModel, type LmerFit } from './fit';
import { buildDesign } from './design';
import { coefTable } from './inference';
import { mulberry32, normal } from './random';

export interface NestedSpec {
  nSchool: number;
  /** Classes per school (even, so that half can be treated). */
  nClass: number;
  /** Pupils per class. */
  nPupil: number;
  /** Intercept and treatment effect. */
  beta: [number, number];
  sdSchool: number;
  sdClass: number;
  sigma: number;
}

export type ClassLabels = 'unique' | 'reused';

export interface NestedLayout {
  n: number;
  school: Int32Array;
  /** Class index within its school (0 … nClass − 1). */
  klass: Int32Array;
  treat: Float64Array;
}

const schoolName = (s: number) => (s < 26 ? String.fromCharCode(65 + s) : `S${s + 1}`);

/** Who is where, and which classes are treated: half of the classes of each school, chosen at random by layoutSeed. */
export function nestedLayout(spec: NestedSpec, layoutSeed = 1): NestedLayout {
  const rand = mulberry32(layoutSeed);
  const treated: boolean[][] = [];
  for (let s = 0; s < spec.nSchool; s++) {
    const idx = Array.from({ length: spec.nClass }, (_, k) => k);
    for (let k = idx.length - 1; k > 0; k--) {
      const j = Math.floor(rand() * (k + 1));
      [idx[k], idx[j]] = [idx[j], idx[k]];
    }
    const t = new Array(spec.nClass).fill(false);
    idx.slice(0, spec.nClass / 2).forEach((k) => (t[k] = true));
    treated.push(t);
  }
  const n = spec.nSchool * spec.nClass * spec.nPupil;
  const school = new Int32Array(n);
  const klass = new Int32Array(n);
  const treat = new Float64Array(n);
  let r = 0;
  for (let s = 0; s < spec.nSchool; s++)
    for (let k = 0; k < spec.nClass; k++)
      for (let p = 0; p < spec.nPupil; p++, r++) {
        school[r] = s;
        klass[r] = k;
        treat[r] = treated[s][k] ? 0.5 : -0.5;
      }
  return { n, school, klass, treat };
}

/** The layout as a data table, with class labels unique across schools or reused in every school. */
export function nestedData(lay: NestedLayout, labels: ClassLabels, y?: ArrayLike<number>): Data {
  return {
    y: y ? Array.from(y) : new Array(lay.n).fill(0),
    treat: Array.from(lay.treat),
    school: Array.from(lay.school, schoolName),
    class: Array.from(lay.klass, (k, r) => (labels === 'unique' ? `${schoolName(lay.school[r])}${k + 1}` : `${k + 1}`)),
  };
}

/** Simulate one outcome vector. */
export function nestedY(spec: NestedSpec, lay: NestedLayout, seed: number): Float64Array {
  const z = normal(mulberry32(seed));
  const sch = Array.from({ length: spec.nSchool }, () => spec.sdSchool * z());
  const cls = Array.from({ length: spec.nSchool * spec.nClass }, () => spec.sdClass * z());
  const y = new Float64Array(lay.n);
  for (let r = 0; r < lay.n; r++) {
    y[r] = spec.beta[0] + spec.beta[1] * lay.treat[r] + sch[lay.school[r]] + cls[lay.school[r] * spec.nClass + lay.klass[r]] + spec.sigma * z();
  }
  return y;
}

export interface NestedRep {
  p: number;
  estimate: number;
  se: number;
  df: number;
  singular: boolean;
}

/**
 * Fits several formulas to replicate after replicate of the same design (models built once, refitted to each new
 * outcome), and returns the test of `treat` from each. Deterministic in the seed.
 */
export class NestedRunner {
  private models: { formula: string; model: LmerModel; index: number }[];
  readonly layout: NestedLayout;

  constructor(
    readonly spec: NestedSpec,
    readonly formulas: string[],
    readonly labels: ClassLabels,
    layoutSeed = 1,
  ) {
    this.layout = nestedLayout(spec, layoutSeed);
    const data = nestedData(this.layout, labels);
    this.models = formulas.map((formula) => {
      const design = buildDesign(formula, data);
      return { formula, model: LmerModel.fromDesign(design, true), index: design.xNames.indexOf('treat') };
    });
  }

  fits(seed: number): LmerFit[] {
    const y = nestedY(this.spec, this.layout, seed);
    return this.models.map((m) => m.model.withResponse(y).fit(m.formula));
  }

  replicate(seed: number): NestedRep[] {
    return this.fits(seed).map((fit, i) => {
      const row = coefTable(fit, 'satterthwaite', 2)[this.models[i].index];
      return { p: row.p, estimate: row.estimate, se: row.se, df: row.df, singular: fit.singular };
    });
  }
}
