import { useEffect, useMemo, useRef, useState } from 'react';
import { Slider, Segmented } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { wilson } from '../../../lib/lmm/montecarlo';
import { NestedRunner, nestedData, nestedLayout, nestedY, type ClassLabels, type NestedSpec } from '../../../lib/lmm/nested';

/**
 * Nested random effects and the reused-ID trap. Eight schools, four classes per school, ten pupils per class; a
 * teaching method is randomized to two classes in each school, with no true effect. The class IDs in the data are
 * either unique across schools or reused (1–4 in every school). Three formulas are fitted live to the same data;
 * a button runs 200 simulated studies and counts false positives for each formula.
 */
const FORMULAS = [
  { f: 'y ~ treat + (1 | school/class)', note: 'nested, whatever the labels' },
  { f: 'y ~ treat + (1 | school) + (1 | class)', note: 'nested only if class IDs are unique' },
  { f: 'y ~ treat + (1 | school)', note: 'classes ignored' },
];
const NSIM = 200;
const pFmt = (p: number) => (p < 0.001 ? '< .001' : p.toFixed(p < 0.01 ? 3 : 2).replace(/^0\./, '.'));

export default function NestedDemo() {
  const [labels, setLabels] = useState<ClassLabels>('reused');
  const [sdSchool, setSdSchool] = useState(30);
  const [sdClass, setSdClass] = useState(20);
  const [seed, setSeed] = useState(5);
  const [mc, setMc] = useState<{ key: string; p: number[][] }>({ key: '', p: [] });
  const [running, setRunning] = useState(false);
  const cancel = useRef({ stop: false });
  useEffect(() => () => void (cancel.current.stop = true), []);

  const spec: NestedSpec = { nSchool: 8, nClass: 4, nPupil: 10, beta: [500, 0], sdSchool, sdClass, sigma: 50 };
  const key = `${labels}|${sdSchool}|${sdClass}`;

  const res = useMemo(() => {
    const lay = nestedLayout(spec, 1);
    const y = nestedY(spec, lay, seed);
    const data = nestedData(lay, labels, y);
    const rows = FORMULAS.map(({ f, note }) => {
      const fit = lmer(f, data);
      const sd = (g: string) => fit.varcorr.find((v) => v.group === g)?.sd[0];
      const c = coefTable(fit)[1];
      return {
        f,
        note,
        groups: Object.entries(fit.ngrps)
          .map(([g, n]) => `${g}: ${n}`)
          .join(', '),
        school: sd('school'),
        klass: sd('class:school') ?? sd('class'),
        sigma: fit.sigma,
        c,
        singular: fit.singular,
      };
    });
    // Class means and labels for the picture.
    const classes = Array.from({ length: spec.nSchool * spec.nClass }, (_, j) => {
      const r = j * spec.nPupil;
      let s = 0;
      for (let k = 0; k < spec.nPupil; k++) s += y[r + k];
      return { school: data.school[r] as string, label: data.class[r] as string, treated: lay.treat[r] > 0, mean: s / spec.nPupil };
    });
    return { rows, classes };
  }, [labels, sdSchool, sdClass, seed]);

  const run = () => {
    cancel.current.stop = true;
    const token = { stop: false };
    cancel.current = token;
    const runner = new NestedRunner(spec, FORMULAS.map((x) => x.f), labels, 1);
    const p: number[][] = [];
    setMc({ key, p: [] });
    setRunning(true);
    const step = () => {
      if (token.stop) return;
      const t0 = performance.now();
      while (p.length < NSIM && performance.now() - t0 < 60) p.push(runner.replicate(1000 + p.length).map((r) => r.p));
      setMc({ key, p: [...p] });
      if (p.length < NSIM) setTimeout(step, 0);
      else setRunning(false);
    };
    setTimeout(step, 0);
  };

  const schools = Array.from(new Set(res.classes.map((c) => c.school)));
  const W = 680;
  const colW = W / schools.length;
  const boxH = 26;
  const H = 30 + 4 * (boxH + 4) + 8;
  const stale = mc.p.length > 0 && mc.key !== key;

  return (
    <div>
      <Segmented
        label="Class IDs in the data file"
        options={[
          { value: 'reused', label: 'Reused: 1–4 in every school' },
          { value: 'unique', label: 'Unique: A1 … H4' },
        ]}
        value={labels}
        onChange={setLabels}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Schools and their classes, with each class's ID as coded in the data and its mean score">
        {schools.map((s, i) => (
          <g key={s}>
            <text x={colW * (i + 0.5)} y={16} className="label" textAnchor="middle">
              School {s}
            </text>
            {res.classes
              .filter((c) => c.school === s)
              .map((c, k) => (
                <g key={k}>
                  <rect
                    x={colW * i + 8}
                    y={26 + k * (boxH + 4)}
                    width={colW - 16}
                    height={boxH}
                    rx={4}
                    fill={c.treated ? 'var(--accent)' : 'var(--bg-elev)'}
                    fillOpacity={c.treated ? 0.16 : 1}
                    stroke={c.treated ? 'var(--accent)' : 'var(--border)'}
                    strokeDasharray={c.treated ? undefined : '3 2'}
                  />
                  <text x={colW * i + 16} y={26 + k * (boxH + 4) + 17} className="tick" style={{ fill: 'var(--text)', fontWeight: 600 }}>
                    {c.label}
                  </text>
                  <text x={colW * (i + 1) - 14} y={26 + k * (boxH + 4) + 17} className="tick" textAnchor="end">
                    {c.mean.toFixed(0)}
                  </text>
                </g>
              ))}
          </g>
        ))}
      </svg>
      <div className="demo-readout">
        <span>bold: class ID as coded · right: class mean score</span>
        <span>solid box: new teaching method · dashed: usual method</span>
      </div>
      <div className="demo-controls">
        <Slider label="School SD" value={sdSchool} min={0} max={60} step={5} unit="points" onChange={setSdSchool} />
        <Slider label="Class SD" value={sdClass} min={0} max={60} step={5} unit="points" onChange={setSdClass} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of schools
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Formula</th>
              <th>Groups lme4 sees</th>
              <th>School SD</th>
              <th>Class SD</th>
              <th>Pupil SD</th>
              <th>Method effect (SE)</th>
              <th>df</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r) => (
              <tr key={r.f}>
                <td>
                  <code>{r.f.replace('y ~ treat + ', '')}</code>
                  <div className="demo-note">{r.note}</div>
                </td>
                <td>{r.groups}</td>
                <td>{r.school?.toFixed(1)}</td>
                <td>{r.klass === undefined ? '–' : r.klass.toFixed(1)}</td>
                <td>{r.sigma.toFixed(1)}</td>
                <td>
                  {r.c.estimate.toFixed(1)} ({r.c.se.toFixed(1)})
                </td>
                <td>{r.c.df.toFixed(0)}</td>
                <td>{pFmt(r.c.p)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="arena-run">
        <button type="button" className="demo-button arena-go" onClick={run}>
          Simulate {NSIM} studies
        </button>
        <span className="arena-progress">
          {running ? `${mc.p.length} / ${NSIM} studies` : mc.p.length ? `${mc.p.length} studies, no true effect` : 'Counts false positives for each formula, with these settings.'}
          {stale && <span className="arena-stale"> · settings changed: run again</span>}
        </span>
      </div>
      {mc.p.length > 0 && (
        <div className={stale ? 'arena-results is-stale' : 'arena-results'}>
          <div className="arena-table-wrap">
            <table className="demo-table arena-table">
              <thead>
                <tr>
                  <th>Formula</th>
                  <th>False positives (p &lt; .05)</th>
                  <th>95% interval</th>
                </tr>
              </thead>
              <tbody>
                {FORMULAS.map((x, i) => {
                  const n = mc.p.length;
                  const k = mc.p.filter((r) => r[i] < 0.05).length;
                  const [lo, hi] = wilson(k / n, n);
                  return (
                    <tr key={x.f}>
                      <td>
                        <code>{x.f.replace('y ~ treat + ', '')}</code>
                      </td>
                      <td className={lo > 0.05 ? 'arena-warn' : undefined}>{((100 * k) / n).toFixed(1)}%</td>
                      <td className="arena-se">
                        {(100 * lo).toFixed(1)}–{(100 * hi).toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
