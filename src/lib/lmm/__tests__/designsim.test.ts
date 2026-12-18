import { describe, expect, it } from 'vitest';
import { simulateOrder, type OrderSpec } from '../designsim';

const base: OrderSpec = {
  nSubj: 24, trialsPerCond: 40, design: 'fixed', beta0: 600, effect: 0, sdInt: 0, sdEffect: 0, practice: 80, sdPractice: 0, shape: 'linear', sigma: 0,
};
const diff = (d: ReturnType<typeof simulateOrder>) => {
  let a = 0, b = 0, na = 0, nb = 0;
  d.rt.forEach((v, i) => (d.cond[i] < 0 ? ((a += v), na++) : ((b += v), nb++)));
  return b / nb - a / na;
};

describe('simulateOrder', () => {
  it('fixed order: B − A equals minus the practice difference between the blocks', () => {
    // Linear practice over 80 trials: the blocks differ by 80 × 40/79 ms on average.
    expect(diff(simulateOrder(base, 1))).toBeCloseTo((-80 * 40) / 79, 8);
    // Exponential, time constant 20 trials: 0.3908 × 80 ms (computed independently).
    expect(diff(simulateOrder({ ...base, shape: 'levels-off' }, 1))).toBeCloseTo(-31.2616, 3);
  });
  it('counterbalanced and random orders balance the conditions over the session', () => {
    for (const design of ['counterbalanced', 'random'] as const) {
      const d = simulateOrder({ ...base, design }, 3);
      const n = d.cond.length;
      expect(d.cond.filter((c) => c > 0).length).toBe(n / 2);
      if (design === 'counterbalanced') {
        expect(diff(d)).toBeCloseTo(0, 8);
        const cross = d.cond.reduce((s, c, i) => s + c * (d.half as number[])[i], 0);
        expect(cross).toBe(0); // half of session uncorrelated with condition
      }
    }
  });
});
