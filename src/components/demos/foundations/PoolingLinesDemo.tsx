import { useMemo, useState } from 'react';
import { Slider, Segmented, Checkbox, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { simulateGrowth, olsByGroup, olsLine } from '../../../lib/lmm/growth';

/**
 * No, complete and partial pooling of regression lines. Twelve simulated participants are observed on 2 to 10 days of
 * a sleep-restriction study (the design of lme4's sleepstudy, with dropout). Each small panel shows one participant's
 * data with three estimates of their line: their own least-squares line (no pooling), the line fitted to everyone's
 * data (complete pooling), and the mixed model's line (partial pooling, conditional modes of a live lmer fit).
 */
const N_OBS = [2, 2, 3, 3, 4, 5, 6, 7, 8, 10, 10, 10];
const DAYS = 10;
const B0 = 250; // ms at day 0
const B1 = 10; // ms per day
const TAU0 = 25; // SD of participant intercepts, ms

type Show = 'none' | 'complete' | 'partial' | 'all';

export default function PoolingLinesDemo() {
  const [tau1, setTau1] = useState(6);
  const [sigma, setSigma] = useState(30);
  const [seed, setSeed] = useState(22);
  const [show, setShow] = useState<Show>('all');
  const [truth, setTruth] = useState(false);

  const res = useMemo(() => {
    const d = simulateGrowth({ nObs: N_OBS, beta: [B0, B1], tau: [TAU0, tau1], sigma }, 1000 + seed);
    const none = olsByGroup(d.levels, d.subj, d.day, d.y);
    const complete = olsLine(d.day, d.y)!;
    const fit = lmer('y ~ day + (1 + day | subj)', { y: d.y, day: d.day, subj: d.subj });
    const re = fit.ranef[0];
    const full = d.levels.map((lv, j) => {
      const k = re.levels.indexOf(lv);
      const rows = d.subj.flatMap((g, i) => (g === lv ? [i] : []));
      return {
        n: N_OBS[j],
        trueLine: d.truth[j],
        xs: rows.map((i) => d.day[i]),
        ys: rows.map((i) => d.y[i]),
        none: none[j]!,
        partial: [fit.beta[0] + re.values[k][0], fit.beta[1] + re.values[k][1]] as [number, number],
      };
    });
    const rmse = (pick: (p: (typeof full)[number]) => number) => Math.sqrt(full.reduce((s, p) => s + (pick(p) - p.trueLine[1]) ** 2, 0) / full.length);
    return {
      people: full,
      complete,
      fit,
      err: { none: rmse((p) => p.none[1]), complete: rmse(() => complete[1]), partial: rmse((p) => p.partial[1]) },
    };
  }, [tau1, sigma, seed]);

  const W = 640;
  const cols = 4;
  const rows = 3;
  const m = { top: 8, right: 6, bottom: 38, left: 52 };
  const gap = 10;
  const pw = (W - m.left - m.right - gap * (cols - 1)) / cols;
  const ph = 104;
  const H = m.top + rows * ph + (rows - 1) * gap + m.bottom;
  const allY = res.people.flatMap((p) => [...p.ys, p.trueLine[0], p.trueLine[0] + p.trueLine[1] * (DAYS - 1)]);
  const lo = Math.min(...allY) - 10;
  const hi = Math.max(...allY) + 10;
  const yt = niceTicks(lo, hi, 3);
  const showNone = show === 'none' || show === 'all';
  const showComplete = show === 'complete' || show === 'all';
  const showPartial = show === 'partial' || show === 'all';

  return (
    <div>
      <Segmented
        label="Lines"
        options={[
          { value: 'none', label: 'No pooling' },
          { value: 'complete', label: 'Complete pooling' },
          { value: 'partial', label: 'Partial pooling' },
          { value: 'all', label: 'All three' },
        ]}
        value={show}
        onChange={setShow}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Twelve small panels, one per participant, with their data and three fitted lines">
        <defs>
          <clipPath id="pool-lines-clip">
            <rect x={0} y={0} width={pw} height={ph} />
          </clipPath>
        </defs>
        {res.people.map((p, j) => {
          const c = j % cols;
          const r = Math.floor(j / cols);
          const x0 = m.left + c * (pw + gap);
          const y0 = m.top + r * (ph + gap);
          const sx = linearScale([-0.5, DAYS - 0.5], [0, pw]);
          const sy = linearScale([lo, hi], [ph, 0]);
          const seg = (l: [number, number]) => ({ x1: sx(0), x2: sx(DAYS - 1), y1: sy(l[0]), y2: sy(l[0] + l[1] * (DAYS - 1)) });
          return (
            <g key={j} transform={`translate(${x0} ${y0})`}>
              <rect x={0} y={0} width={pw} height={ph} fill="none" stroke="var(--border)" />
              {yt.map((v) => (
                <line key={v} x1={0} x2={pw} y1={sy(v)} y2={sy(v)} className="grid" />
              ))}
              {c === 0 &&
                yt.map((v) => (
                  <text key={v} x={-5} y={sy(v) + 4} className="tick" textAnchor="end">
                    {v}
                  </text>
                ))}
              {r === rows - 1 &&
                [0, 3, 6, 9].map((d) => (
                  <text key={d} x={sx(d)} y={ph + 14} className="tick" textAnchor="middle">
                    {d}
                  </text>
                ))}
              <text x={5} y={13} className="tick">
                P{j + 1} · {p.n} days
              </text>
              <g clipPath="url(#pool-lines-clip)">
                {truth && <line {...seg(p.trueLine)} stroke="var(--c-decide)" strokeWidth={1.2} strokeDasharray="1 3" strokeLinecap="round" />}
                {showComplete && <line {...seg(res.complete)} stroke="var(--text-muted)" strokeWidth={1.2} strokeDasharray="6 3" />}
                {showNone && <line {...seg(p.none)} stroke="var(--c-choose)" strokeWidth={1.2} />}
                {showPartial && <line {...seg(p.partial)} stroke="var(--accent)" strokeWidth={2.2} />}
                {p.xs.map((d, i) => (
                  <circle key={i} cx={sx(d)} cy={sy(p.ys[i])} r={2.6} fill="var(--text-muted)" />
                ))}
              </g>
            </g>
          );
        })}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Days of sleep restriction
        </text>
        <text transform={`translate(14 ${m.top + (rows * ph + (rows - 1) * gap) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Reaction time (ms)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>no pooling: own least-squares line</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>complete pooling: one line for all (dashed)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>partial pooling: mixed model (thick)</span>
        {truth && <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>true line (dotted)</span>}
      </div>
      <div className="demo-readout">
        <span>
          Error of the participants&apos; slopes (root mean square vs true slopes): no pooling <b>{res.err.none.toFixed(1)}</b>, complete pooling{' '}
          <b>{res.err.complete.toFixed(1)}</b>, partial pooling <b>{res.err.partial.toFixed(1)}</b> ms/day
        </span>
        <span>
          Estimated slope SD <b>{res.fit.varcorr[0].sd[1].toFixed(1)}</b> ms/day (true {tau1}){res.fit.singular ? ' · singular fit' : ''}
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Between-participant SD of slopes (τ₁)" unit="ms/day" min={0} max={20} step={1} value={tau1} onChange={setTau1} />
        <Slider label="Day-to-day noise SD (σ)" unit="ms" min={5} max={60} step={5} value={sigma} onChange={setSigma} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
        <Checkbox label="Show true lines" checked={truth} onChange={setTruth} />
      </div>
    </div>
  );
}
