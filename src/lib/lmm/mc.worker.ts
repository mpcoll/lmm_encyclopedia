/// <reference lib="webworker" />
/**
 * Web Worker for Monte Carlo experiments (see montecarlo.ts and mcClient.ts). Protocol:
 *   in:  { type: 'init', spec, analyses }   then   { type: 'run', seeds }
 *   out: { type: 'rep', seed, results } per replicate, { type: 'idle' } after each batch, { type: 'error', message }
 */
import { MonteCarloRunner, type Analysis, type SimSpec } from './montecarlo';

let runner: MonteCarloRunner | null = null;

self.onmessage = (e: MessageEvent) => {
  const msg = e.data as { type: 'init'; spec: SimSpec; analyses: Analysis[] } | { type: 'run'; seeds: number[] };
  try {
    if (msg.type === 'init') {
      runner = new MonteCarloRunner(msg.spec, msg.analyses);
      return;
    }
    if (!runner) throw new Error('Worker used before init');
    for (const seed of msg.seeds) self.postMessage({ type: 'rep', seed, results: runner.replicate(seed) });
    self.postMessage({ type: 'idle' });
  } catch (err) {
    self.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
