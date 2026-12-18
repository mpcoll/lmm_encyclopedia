/**
 * Runs a Monte Carlo experiment in the browser, spread over several Web Workers, and streams the replicates back as
 * they finish. Falls back to the main thread (in small slices, so the page stays responsive) where workers are
 * unavailable. Replicate r uses seed `seed + r`, so the results do not depend on how the work was split.
 */
import { MonteCarloRunner, type Analysis, type RepResult, type SimSpec } from './montecarlo';

export interface MonteCarloOptions {
  spec: SimSpec;
  analyses: Analysis[];
  nsim: number;
  /** First seed. Default 1. */
  seed?: number;
  /** Replicates sent to a worker at a time. Default 4. */
  batch?: number;
  /** Number of workers. Default: logical cores − 1, between 1 and 6. */
  workers?: number;
  onResult: (index: number, results: RepResult[]) => void;
  onDone?: () => void;
  onError?: (message: string) => void;
}

export interface MonteCarloHandle {
  cancel(): void;
}

function defaultWorkers(): number {
  const cores = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 2;
  return Math.max(1, Math.min(6, cores - 1));
}

export function runMonteCarlo(opts: MonteCarloOptions): MonteCarloHandle {
  const seed0 = opts.seed ?? 1;
  const batch = opts.batch ?? 4;
  let next = 0;
  let received = 0;
  let stopped = false;
  const take = (): number[] => {
    const seeds: number[] = [];
    while (seeds.length < batch && next < opts.nsim) seeds.push(seed0 + next++);
    return seeds;
  };
  const finish = () => {
    if (!stopped && received >= opts.nsim) {
      stopped = true;
      cleanup();
      opts.onDone?.();
    }
  };

  let cleanup = () => {};

  if (typeof Worker !== 'undefined') {
    const pool: Worker[] = [];
    try {
      const n = Math.min(opts.workers ?? defaultWorkers(), Math.ceil(opts.nsim / batch));
      for (let w = 0; w < n; w++) {
        const worker = new Worker(new URL('./mc.worker.ts', import.meta.url), { type: 'module' });
        worker.onmessage = (e: MessageEvent) => {
          if (stopped) return;
          const msg = e.data;
          if (msg.type === 'rep') {
            received++;
            opts.onResult(msg.seed - seed0, msg.results);
            finish();
          } else if (msg.type === 'idle') {
            const seeds = take();
            if (seeds.length) worker.postMessage({ type: 'run', seeds });
          } else if (msg.type === 'error') {
            stopped = true;
            cleanup();
            opts.onError?.(msg.message);
          }
        };
        worker.onerror = (e) => {
          if (stopped) return;
          stopped = true;
          cleanup();
          opts.onError?.(e.message || 'The simulation worker failed');
        };
        worker.postMessage({ type: 'init', spec: opts.spec, analyses: opts.analyses });
        pool.push(worker);
      }
      cleanup = () => pool.forEach((w) => w.terminate());
      for (const w of pool) {
        const seeds = take();
        if (seeds.length) w.postMessage({ type: 'run', seeds });
      }
      return {
        cancel() {
          stopped = true;
          cleanup();
        },
      };
    } catch {
      pool.forEach((w) => w.terminate());
      next = 0;
    }
  }

  // Main-thread fallback.
  let runner: MonteCarloRunner;
  try {
    runner = new MonteCarloRunner(opts.spec, opts.analyses);
  } catch (err) {
    queueMicrotask(() => opts.onError?.(err instanceof Error ? err.message : String(err)));
    return { cancel() {} };
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  const step = () => {
    if (stopped) return;
    const t0 = Date.now();
    while (next < opts.nsim && Date.now() - t0 < 30) {
      const i = next++;
      received++;
      opts.onResult(i, runner.replicate(seed0 + i));
    }
    finish();
    if (!stopped) timer = setTimeout(step, 0);
  };
  cleanup = () => clearTimeout(timer);
  timer = setTimeout(step, 0);
  return {
    cancel() {
      stopped = true;
      cleanup();
    },
  };
}
