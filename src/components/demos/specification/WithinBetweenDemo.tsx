import { useMemo, useState, type CSSProperties } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable, type CoefRow } from '../../../lib/lmm/inference';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Within/between splitter. Thirty simulated participants report their sleep and are tested the next day on several
 * days. A night of less sleep than usual slows a person down (the within-participant effect), while people who sleep
 * more on average differ in their average RT by a separate amount (the between-participant effect). Four models are
 * fitted live: one slope for sleep, group-mean centred sleep alone, the within-between (hybrid) model and Mundlak's
 * parameterization.
 */
const N_SUBJ = 30;
const MEAN_SLEEP = 7;
const SD_HABIT = 1.2;
const SD_NIGHT = 0.7;
const TAU = 25;
const SIGMA = 40;

function simulate(seed: number, nights: number, bW: number, bB: number) {
  const rnd = normal(mulberry32(seed));
  const y: number[] = [];
  const sleep: number[] = [];
  const subj: string[] = [];
  const habit: number[] = [];
  for (let s = 0; s < N_SUBJ; s++) {
    const h = MEAN_SLEEP + SD_HABIT * rnd();
    const u = TAU * rnd();
    habit.push(h);
    for (let k = 0; k < nights; k++) {
      const x = h + SD_NIGHT * rnd();
      sleep.push(x);
      y.push(400 + bB * (h - MEAN_SLEEP) + bW * (x - h) + u + SIGMA * rnd());
      subj.push(`p${s + 1}`);
    }
  }
  // Observed participant means and the within/between split.
  const sum = new Float64Array(N_SUBJ);
  sleep.forEach((x, i) => (sum[Math.floor(i / nights)] += x));
  const pm = Array.from(sum, (v) => v / nights);
  const grand = pm.reduce((a, b) => a + b, 0) / N_SUBJ;
  const sleepMean = sleep.map((_, i) => pm[Math.floor(i / nights)] - grand);
  const sleepWithin = sleep.map((x, i) => x - pm[Math.floor(i / nights)]);
  return { y, sleep, subj, sleepMean, sleepWithin, pm, grand };
}

const fmtCoef = (r: CoefRow) => `${r.estimate.toFixed(1)} (SE ${r.se.toFixed(1)})`;

export default function WithinBetweenDemo() {
  const [bW, setBW] = useState(-20);
  const [bB, setBB] = useState(20);
  const [nights, setNights] = useState(7);
  const [seed, setSeed] = useState(2);

  const res = useMemo(() => {
    const d = simulate(seed, nights, bW, bB);
    const data = { y: d.y, sleep: d.sleep, subj: d.subj, sleepMean: d.sleepMean, sleepWithin: d.sleepWithin };
    const one = lmer('y ~ sleep + (1 | subj)', data);
    const within = lmer('y ~ sleepWithin + (1 | subj)', data);
    const hybrid = lmer('y ~ sleepWithin + sleepMean + (1 | subj)', data);
    const mundlak = lmer('y ~ sleep + sleepMean + (1 | subj)', data);
    return {
      d,
      one,
      hybrid,
      ct: { one: coefTable(one), within: coefTable(within), hybrid: coefTable(hybrid), mundlak: coefTable(mundlak) },
    };
  }, [seed, nights, bW, bB]);

  const { d, hybrid, one, ct } = res;

  // ---- plot ----
  const W = 640;
  const H = 320;
  const m = { top: 14, right: 16, bottom: 40, left: 60 };
  const xLo = Math.min(...d.sleep) - 0.2;
  const xHi = Math.max(...d.sleep) + 0.2;
  const yLo = Math.min(...d.y) - 10;
  const yHi = Math.max(...d.y) + 10;
  const sx = linearScale([xLo, xHi], [m.left, W - m.right]);
  const sy = linearScale([yLo, yHi], [H - m.bottom, m.top]);
  const [b0, bWh, bBh] = hybrid.beta;
  const re = hybrid.ranef[0];
  const subjLines = d.pm.map((pmj, j) => {
    const idx = Array.from({ length: nights }, (_, k) => j * nights + k);
    const xs = idx.map((i) => d.sleep[i]);
    const a = Math.min(...xs);
    const b = Math.max(...xs);
    const level = re.levels.indexOf(`p${j + 1}`);
    const base = b0 + bBh * (pmj - d.grand) + (level >= 0 ? re.values[level][0] : 0);
    return { a, b, ya: base + bWh * (a - pmj), yb: base + bWh * (b - pmj), pmj, base };
  });
  const pmLo = Math.min(...d.pm);
  const pmHi = Math.max(...d.pm);
  const between = (x: number) => b0 + bBh * (x - d.grand);
  const single = (x: number) => one.beta[0] + one.beta[1] * x;

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Next-day reaction time against hours of sleep, with within-participant lines, the between-participant line and the single-slope line">
        {niceTicks(yLo, yHi, 5).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(xLo, xHi, 7).map((v) => (
          <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Hours of sleep the night before
        </text>
        <text x={14} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 14 ${(m.top + H - m.bottom) / 2})`}>
          Reaction time (ms)
        </text>
        {d.y.map((v, i) => (
          <circle key={i} cx={sx(d.sleep[i])} cy={sy(v)} r={1.8} fill="var(--text-muted)" opacity={0.45} />
        ))}
        {subjLines.map((l, j) => (
          <g key={j}>
            <line x1={sx(l.a)} x2={sx(l.b)} y1={sy(l.ya)} y2={sy(l.yb)} stroke="var(--text-muted)" strokeWidth={1.3} />
            <circle cx={sx(l.pmj)} cy={sy(l.base)} r={3.2} fill="var(--bg-elev)" stroke="var(--text)" strokeWidth={1} />
          </g>
        ))}
        <line x1={sx(pmLo)} x2={sx(pmHi)} y1={sy(between(pmLo))} y2={sy(between(pmHi))} stroke="var(--accent)" strokeWidth={2.5} strokeDasharray="7 4" />
        <line x1={sx(xLo)} x2={sx(xHi)} y1={sy(single(xLo))} y2={sy(single(xHi))} stroke="var(--c-pitfall)" strokeWidth={2.5} />
      </svg>
      <div className="demo-legend">
        <span style={{ '--sw': 'var(--text-muted)' } as CSSProperties}>within each participant (hybrid model)</span>
        <span style={{ '--sw': 'var(--accent)' } as CSSProperties}>between participants, through their means (dashed, open circles)</span>
        <span style={{ '--sw': 'var(--c-pitfall)' } as CSSProperties}>one slope for sleep (solid)</span>
      </div>
      <div className="demo-controls">
        <Slider label="True within-participant effect" value={bW} min={-40} max={40} step={5} unit="ms/h" onChange={setBW} />
        <Slider label="True between-participant effect" value={bB} min={-40} max={40} step={5} unit="ms/h" onChange={setBB} />
        <Slider label="Nights per participant" value={nights} min={3} max={30} step={1} onChange={setNights} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Within effect</th>
              <th>Between effect</th>
              <th>Other coefficient</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                One slope
                <br />
                <code>rt ~ sleep + (1 | subj)</code>
              </td>
              <td colSpan={2} style={{ textAlign: 'center' }}>
                sleep: {fmtCoef(ct.one[1])}, a blend of the two
              </td>
              <td></td>
            </tr>
            <tr>
              <td>
                Within only (group-mean centred)
                <br />
                <code>rt ~ sleep_within + (1 | subj)</code>
              </td>
              <td>{fmtCoef(ct.within[1])}</td>
              <td>not estimated</td>
              <td></td>
            </tr>
            <tr>
              <td>
                Within–between (hybrid)
                <br />
                <code>rt ~ sleep_within + sleep_mean + (1 | subj)</code>
              </td>
              <td>{fmtCoef(ct.hybrid[1])}</td>
              <td>{fmtCoef(ct.hybrid[2])}</td>
              <td></td>
            </tr>
            <tr>
              <td>
                Mundlak
                <br />
                <code>rt ~ sleep + sleep_mean + (1 | subj)</code>
              </td>
              <td>{fmtCoef(ct.mundlak[1])}</td>
              <td>–</td>
              <td>sleep_mean: {fmtCoef(ct.mundlak[2])} (between − within)</td>
            </tr>
            <tr>
              <td>
                <b>Truth</b>
              </td>
              <td>{bW}</td>
              <td>{bB}</td>
              <td>between − within: {bB - bW}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
