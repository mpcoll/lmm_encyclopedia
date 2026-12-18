import { useEffect, useRef, useState } from 'react';

/**
 * Run `n` cheap replicates on the main thread in small time slices, so the page stays responsive and the results
 * fill in progressively. Restarts whenever `key` changes; `run(r)` must be deterministic in r (seeded).
 */
export function useChunkedRuns<T>(key: string, n: number, run: (r: number) => T, sliceMs = 30): { results: T[]; done: boolean } {
  const [state, setState] = useState<{ key: string; results: T[] }>({ key: '', results: [] });
  const runRef = useRef(run);
  runRef.current = run;
  useEffect(() => {
    let cancelled = false;
    const results: T[] = [];
    let timer: ReturnType<typeof setTimeout> | undefined;
    const step = () => {
      if (cancelled) return;
      const t0 = performance.now();
      while (results.length < n && performance.now() - t0 < sliceMs) results.push(runRef.current(results.length));
      setState({ key, results: [...results] });
      if (results.length < n) timer = setTimeout(step, 0);
    };
    // A short delay so dragging a slider does not start a run at every tick.
    timer = setTimeout(step, 120);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [key, n]);
  const results = state.key === key ? state.results : [];
  return { results, done: results.length >= n };
}
