import { describe, expect, it } from 'vitest';
import { NestedRunner, nestedData, nestedLayout, nestedY, type NestedSpec } from '../nested';
import { lmer } from '../fit';
import { coefTable } from '../inference';

const spec: NestedSpec = { nSchool: 8, nClass: 4, nPupil: 10, beta: [500, 0], sdSchool: 30, sdClass: 20, sigma: 50 };

/**
 * Expected values from lme4 1.1-35 / lmerTest 3.1-3 on the same data (layout seed 1, outcome seed 5, reused class
 * labels), exported to CSV and fitted with lmer(); REML criterion from REMLcrit().
 */
const R = {
  nested: { sdClassSchool: 15.3649, sdSchool: 8.5664, sigma: 51.8023, se: 7.9406226, df: 22.9996473, reml: 3445.308 },
  crossed: { sdSchool: 11.3659, sdClass: 7.6902, sigma: 53.0323, se: 5.929193, df: 307.999999, reml: 3448.349 },
  schoolOnly: { sdSchool: 11.316, sigma: 53.461, se: 5.977107, df: 311, reml: 3450.395 },
};

describe('nested designs', () => {
  const lay = nestedLayout(spec, 1);
  const data = nestedData(lay, 'reused', nestedY(spec, lay, 5));

  it('treats half of the classes of every school', () => {
    for (let s = 0; s < spec.nSchool; s++) {
      let treated = 0;
      for (let r = 0; r < lay.n; r++) if (lay.school[r] === s && lay.treat[r] > 0) treated++;
      expect(treated).toBe((spec.nClass / 2) * spec.nPupil);
    }
  });

  it('(1 | school/class) matches lme4', () => {
    const fit = lmer('y ~ treat + (1 | school/class)', data);
    expect(fit.ngrps).toEqual({ 'class:school': 32, school: 8 });
    const vc = Object.fromEntries(fit.varcorr.map((v) => [v.group, v.sd[0]]));
    expect(vc['class:school']).toBeCloseTo(R.nested.sdClassSchool, 3);
    expect(vc.school).toBeCloseTo(R.nested.sdSchool, 3);
    expect(fit.sigma).toBeCloseTo(R.nested.sigma, 3);
    expect(fit.objective).toBeCloseTo(R.nested.reml, 2);
    const row = coefTable(fit)[1];
    expect(row.se).toBeCloseTo(R.nested.se, 4);
    expect(row.df).toBeCloseTo(R.nested.df, 2);
  });

  it('reused labels make (1 | school) + (1 | class) a crossed model, as in lme4', () => {
    const fit = lmer('y ~ treat + (1 | school) + (1 | class)', data);
    expect(fit.ngrps).toEqual({ school: 8, class: 4 });
    const vc = Object.fromEntries(fit.varcorr.map((v) => [v.group, v.sd[0]]));
    expect(vc.school).toBeCloseTo(R.crossed.sdSchool, 3);
    expect(vc.class).toBeCloseTo(R.crossed.sdClass, 3);
    expect(fit.sigma).toBeCloseTo(R.crossed.sigma, 3);
    expect(fit.objective).toBeCloseTo(R.crossed.reml, 2);
    const row = coefTable(fit)[1];
    expect(row.se).toBeCloseTo(R.crossed.se, 4);
    expect(row.df).toBeCloseTo(R.crossed.df, 1);
  });

  it('school-only model matches lme4', () => {
    const fit = lmer('y ~ treat + (1 | school)', data);
    expect(fit.varcorr[0].sd[0]).toBeCloseTo(R.schoolOnly.sdSchool, 2);
    expect(fit.sigma).toBeCloseTo(R.schoolOnly.sigma, 2);
    expect(fit.objective).toBeCloseTo(R.schoolOnly.reml, 2);
    expect(coefTable(fit)[1].se).toBeCloseTo(R.schoolOnly.se, 4);
  });

  it('with unique labels, (1 | school) + (1 | class) is the nested model', () => {
    const unique = nestedData(lay, 'unique', data.y as number[]);
    const a = lmer('y ~ treat + (1 | school) + (1 | class)', unique);
    const b = lmer('y ~ treat + (1 | school/class)', data);
    expect(a.objective).toBeCloseTo(b.objective, 6);
    expect(coefTable(a)[1].se).toBeCloseTo(coefTable(b)[1].se, 5);
  });

  it('NestedRunner reproduces direct fits', () => {
    const f = ['y ~ treat + (1 | school/class)', 'y ~ treat + (1 | school) + (1 | class)'];
    const run = new NestedRunner(spec, f, 'reused', 1).replicate(5);
    expect(run[0].se).toBeCloseTo(R.nested.se, 3);
    expect(run[1].se).toBeCloseTo(R.crossed.se, 3);
  });
});
