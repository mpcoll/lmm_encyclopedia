import { describe, expect, it } from 'vitest';
import { buildDesign } from '../design';
import { LmerModel } from '../fit';
import { blmerFit } from '../penalized';

// Reference values from R 4.3, blme 1.0-8 (lme4 1.1-35): blmer(y ~ c + (1 + c | site), d) with the default
// cov.prior = wishart; data: 5 sites x 20, c = -0.5/+0.5 alternating.
const y = [138.882, 141.026, 120.528, 134.94, 85.657, 156.356, 198.724, 135.033, 72.185, 111.109, 236.303, 155.971, 212.984, 268.279, 141.511, 111.159, 207.81, 230.438, -10.581, 263.472, 84.237, 182.053, -6.53, -71.359, 155.004, 36.408, 46.15, 170.269, 22.301, 13.105, 203.262, 95.013, 198.142, -91.945, -13.208, -9.355, 78.775, 39.294, 141.281, -102.878, 60.847, 99.52, 119.258, 205.455, 324.312, 102.217, 71.971, 231.49, 111.655, 296.783, 20.369, 268.338, -4.051, 368.262, 140.36, 138.724, 87.486, 250.836, 179.838, 144.766, 101.96, 124.939, -9.798, 191.558, 158.266, 136.552, 109.846, 106.914, 6.412, 168.336, 214.785, 152.091, 28.618, 26.433, -17.182, 42.853, 2.267, 60.44, 122.967, 153.325, 11.804, 144.19, 155.478, 285.471, 208.365, 219.287, 372.602, 166.235, 236.418, 196.238, 208.05, 212.48, 103.923, 213.415, 144.058, 51.374, 295.149, 301.633, 29.719, 51.19];
const data = {
  y,
  site: y.map((_, i) => `s${Math.floor(i / 20) + 1}`),
  c: y.map((_, i) => (i % 2 === 0 ? -0.5 : 0.5)),
};

describe('blmerFit (blme default Wishart prior)', () => {
  it('random intercepts and slopes', () => {
    const m = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | site)', data), true);
    const f = blmerFit(m, 'm');
    expect(f.theta[0]).toBeCloseTo(0.770798636, 4);
    expect(f.theta[1]).toBeCloseTo(0.5361677567, 4);
    expect(f.theta[2]).toBeCloseTo(0.7127822723, 4);
    expect(f.sigma).toBeCloseTo(83.15806631, 2);
    expect(f.beta[1]).toBeCloseTo(23.41128, 3);
    expect(f.se[0]).toBeCloseTo(29.84738753, 2);
    expect(f.se[1]).toBeCloseTo(37.10628897, 2);
    expect(f.priorDeviance).toBeCloseTo(1.7967, 3);
  });
  it('random intercepts only', () => {
    const m = LmerModel.fromDesign(buildDesign('y ~ c + (1 | site)', data), true);
    const f = blmerFit(m, 'm');
    expect(f.theta[0]).toBeCloseTo(0.7369635883, 4);
    expect(f.sigma).toBeCloseTo(86.77639461, 2);
    expect(f.se[1]).toBeCloseTo(17.35527892, 3);
  });
});
