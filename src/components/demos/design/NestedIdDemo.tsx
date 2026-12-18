import { useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { simulateSchools, type SchoolsSpec } from '../../../lib/lmm/designsim';
import { relation } from '../../../lib/lmm/designcheck';

/**
 * The reused-label trap. Pupils in 4 classes in each of 8 schools; the classes are labelled 1–4 in every school.
 * (1 | school) + (1 | class) then treats "class 1" as one class spread over all schools, crossed with school; the
 * nested model (1 | school/class) gives each school's classes their own levels. Both are fitted live.
 */
export default function NestedIdDemo() {
  const [classSD, setClassSD] = useState(6);
  const [effect, setEffect] = useState(0);
  const [seed, setSeed] = useState(4);

  const res = useMemo(() => {
    const spec: SchoolsSpec = { nSchool: 8, classesPerSchool: 4, pupilsPerClass: 12, mean: 50, schoolSD: 4, classSD, sigma: 10, methodEffect: effect };
    const data = simulateSchools(spec, seed);
    const models = [
      { label: '(1 | school) + (1 | class)', note: 'labels reused', formula: 'score ~ method + (1 | school) + (1 | class)' },
      { label: '(1 | school/class)', note: 'nested', formula: 'score ~ method + (1 | school/class)' },
    ].map((m) => {
      const fit = lmer(m.formula, data);
      const cls = fit.varcorr.find((v) => v.group.startsWith('class'))!;
      const sch = fit.varcorr.find((v) => v.group === 'school')!;
      return { ...m, fit, row: coefTable(fit)[1], classLevels: fit.ngrps[cls.group], classSD: cls.sd[0], schoolSD: sch.sd[0] };
    });
    return { models, rel: relation(data.class, data.school), relU: relation(data.classid, data.school) };
  }, [classSD, effect, seed]);

  return (
    <div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Random effects</th>
              <th>Class levels lme4 sees</th>
              <th>Class SD</th>
              <th>School SD</th>
              <th>Residual SD</th>
              <th>Method effect</th>
              <th>SE</th>
              <th>df</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {res.models.map((m) => (
              <tr key={m.label}>
                <td>
                  <code>{m.label}</code> <span className="arena-se">{m.note}</span>
                </td>
                <td>{m.classLevels}</td>
                <td>{m.classSD.toFixed(1)}</td>
                <td>{m.schoolSD.toFixed(1)}</td>
                <td>{m.fit.sigma.toFixed(1)}</td>
                <td>{m.row.estimate.toFixed(2)}</td>
                <td>{m.row.se.toFixed(2)}</td>
                <td>{m.row.df.toFixed(0)}</td>
                <td>{m.row.p < 0.001 ? '< .001' : fmt(m.row.p, 2)}</td>
              </tr>
            ))}
            <tr>
              <td>Truth</td>
              <td>32</td>
              <td>{classSD}</td>
              <td>4</td>
              <td>10</td>
              <td>{effect}</td>
              <td colSpan={3}></td>
            </tr>
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          Check: <code>class</code> vs <code>school</code> → <b>{res.rel.kind}</b>
        </span>
        <span>
          <code>classid</code> (school_class) vs <code>school</code> → <b>{res.relU.kind}</b>
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="True class SD" value={classSD} min={0} max={12} step={1} unit="points" onChange={setClassSD} />
        <Slider label="True method effect" value={effect} min={0} max={10} step={1} unit="points" onChange={setEffect} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of schools
        </button>
      </div>
    </div>
  );
}
