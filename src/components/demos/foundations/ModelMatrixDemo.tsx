import { useMemo, useState } from 'react';
import { Segmented } from '../ui';
import { buildDesign, type ContrastSpec } from '../../../lib/lmm/design';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * The model matrices of a small design. Twelve observations: three participants each see four items, half in
 * condition A and half in B (counterbalanced), in trial order x = 0…3. For the chosen formula and coding, the table
 * shows the data next to the fixed-effects matrix X and the random-effects matrix Z that lme4 would build, and spells
 * out the selected row as an equation. Built with the site's buildDesign(), which follows lme4's conventions
 * (including its ordering of random-effect terms by decreasing number of levels).
 */
const FORMULAS = [
  { value: 'y ~ 1 + (1 | subj)', label: 'y ~ 1 + (1 | subj)' },
  { value: 'y ~ cond + (1 | subj)', label: 'y ~ cond + (1 | subj)' },
  { value: 'y ~ cond + (1 + cond | subj)', label: 'y ~ cond + (1 + cond | subj)' },
  { value: 'y ~ cond + (1 | subj) + (1 | item)', label: 'y ~ cond + (1 | subj) + (1 | item)' },
  { value: 'y ~ x + (1 + x | subj)', label: 'y ~ x + (1 + x | subj)' },
] as const;
type Formula = (typeof FORMULAS)[number]['value'];
type Coding = 'treatment' | 'deviation';

const DATA = (() => {
  const z = normal(mulberry32(42));
  const subj: string[] = [];
  const item: string[] = [];
  const cond: string[] = [];
  const x: number[] = [];
  const y: number[] = [];
  for (let s = 0; s < 3; s++) {
    for (let i = 0; i < 4; i++) {
      subj.push(`s${s + 1}`);
      item.push(`i${i + 1}`);
      cond.push((s + i) % 2 === 0 ? 'A' : 'B');
      x.push(i);
      y.push(Math.round(500 + 40 * (s - 1) + ((s + i) % 2 === 0 ? 0 : 30) + 25 * z()));
    }
  }
  return { subj, item, cond, x, y };
})();

const cellNum = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
const sub = (s: string) => s.replace('(Intercept)', 'int');

export default function ModelMatrixDemo() {
  const [formula, setFormula] = useState<Formula>('y ~ cond + (1 + cond | subj)');
  const [coding, setCoding] = useState<Coding>('treatment');
  const [row, setRow] = useState(5);

  const d = useMemo(() => {
    const spec: ContrastSpec = coding === 'treatment' ? 'treatment' : { matrix: [[-0.5], [0.5]], names: ['1'] };
    return buildDesign(formula, DATA, { contrasts: { cond: spec }, randomContrasts: { cond: spec } });
  }, [formula, coding]);

  const n = d.n;
  const p = d.X.cols;
  const zCols = d.re.flatMap((t) => t.levels.flatMap((lv) => t.names.map((nm) => ({ group: t.group, level: lv, name: nm }))));
  const zVal = (r: number, c: number) => {
    for (const t of d.re) {
      const lo = t.offset;
      const hi = t.offset + t.k * t.levels.length;
      if (c < lo || c >= hi) continue;
      const l = Math.floor((c - lo) / t.k);
      const j = (c - lo) % t.k;
      return t.rowLevel[r] === l ? t.rowValues[r * t.k + j] : 0;
    }
    return 0;
  };
  const usesCond = formula.includes('cond');
  const usesX = formula.includes(' x ') || formula.includes('+ x');
  const usesItem = formula.includes('item');

  // Equation of the selected row.
  const terms: string[] = [];
  for (let j = 0; j < p; j++) {
    const v = d.X.data[row * p + j];
    if (v !== 0) terms.push(`${v === 1 ? '' : `${cellNum(v)}·`}β[${sub(d.xNames[j])}]`);
  }
  zCols.forEach((c, j) => {
    const v = zVal(row, j);
    if (v !== 0) terms.push(`${v === 1 ? '' : `${cellNum(v)}·`}b[${c.level}, ${sub(c.name)}]`);
  });

  const sep = { borderLeft: '2px solid var(--border)' };
  const cell = (v: number, first: boolean) => (
    <td
      style={{
        ...(first ? sep : {}),
        textAlign: 'center',
        fontFamily: 'var(--font-mono)',
        color: v === 0 ? 'var(--text-muted)' : 'var(--text)',
        opacity: v === 0 ? 0.45 : 1,
        fontWeight: v === 0 ? 400 : 600,
      }}
    >
      {cellNum(v)}
    </td>
  );
  const hl = (r: number) => (r === row ? { background: 'color-mix(in srgb, var(--accent) 12%, transparent)' } : {});
  const th = { fontSize: '0.75rem', padding: '0.2rem 0.35rem', textAlign: 'center' as const, whiteSpace: 'nowrap' as const };

  // Description of b and its covariance.
  const bParts = d.re.map((t) => {
    const k = t.k;
    const block = k === 1 ? `variance τ²[${t.group}]` : `${k} × ${k} covariance matrix of (${t.names.map(sub).join(', ')})`;
    return `${t.levels.length} × ${k} for ${t.group} (${t.levels.length} levels; each level's effects share one ${block})`;
  });

  return (
    <div>
      <Segmented label="Model formula" options={[...FORMULAS]} value={formula} onChange={setFormula} />
      <Segmented
        label="Coding of cond"
        options={[
          { value: 'treatment', label: 'Treatment (A = 0, B = 1)' },
          { value: 'deviation', label: 'Deviation (A = −0.5, B = +0.5)' },
        ]}
        value={coding}
        onChange={setCoding}
      />
      <div className="arena-table-wrap">
        <table className="demo-table" style={{ fontSize: '0.8rem', borderCollapse: 'collapse' }}>
          <thead>
            <tr>
              <th style={th} colSpan={6}>
                Data
              </th>
              <th style={{ ...th, ...sep }} colSpan={p}>
                X ({n} × {p})
              </th>
              {d.re.map((t) => (
                <th key={t.group} style={{ ...th, ...sep }} colSpan={t.k * t.levels.length}>
                  Z: {t.group}
                </th>
              ))}
            </tr>
            <tr>
              <th style={th}>row</th>
              <th style={th}>subj</th>
              <th style={{ ...th, opacity: usesItem ? 1 : 0.5 }}>item</th>
              <th style={{ ...th, opacity: usesCond ? 1 : 0.5 }}>cond</th>
              <th style={{ ...th, opacity: usesX ? 1 : 0.5 }}>x</th>
              <th style={th}>y</th>
              {d.xNames.map((nm, j) => (
                <th key={nm} style={{ ...th, ...(j === 0 ? sep : {}) }}>
                  {sub(nm)}
                </th>
              ))}
              {zCols.map((c, j) => (
                <th key={j} style={{ ...th, ...(d.re.some((t) => t.offset === j) ? sep : {}) }}>
                  {c.level}
                  {d.re.find((t) => t.group === c.group)!.k > 1 && (
                    <>
                      <br />
                      {sub(c.name)}
                    </>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: n }, (_, r) => (
              <tr key={r} style={{ ...hl(r), cursor: 'pointer' }} onClick={() => setRow(r)} onMouseEnter={() => setRow(r)} tabIndex={0} onFocus={() => setRow(r)}>
                <td style={{ textAlign: 'center', color: 'var(--text-muted)' }}>{r + 1}</td>
                <td>{DATA.subj[r]}</td>
                <td style={{ opacity: usesItem ? 1 : 0.5 }}>{DATA.item[r]}</td>
                <td style={{ opacity: usesCond ? 1 : 0.5 }}>{DATA.cond[r]}</td>
                <td style={{ opacity: usesX ? 1 : 0.5 }}>{DATA.x[r]}</td>
                <td>{DATA.y[r]}</td>
                {Array.from({ length: p }, (_, j) => cell(d.X.data[r * p + j], j === 0))}
                {zCols.map((_, j) => cell(zVal(r, j), d.re.some((t) => t.offset === j)))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout" style={{ marginTop: '0.6rem' }}>
        <span>
          Row {row + 1}: y = <b>{terms.join(' + ').replace(/\+ -/g, '− ')} + ε</b>
        </span>
        <span>
          β has p = <b>{p}</b> element{p > 1 ? 's' : ''} ({d.xNames.map(sub).join(', ')}); b has q = <b>{d.q}</b>: {bParts.join('; ')}.
        </span>
      </div>
      <p className="demo-note">Hover over or click a row to write it out. Greyed columns of the data are not used by the formula.</p>
    </div>
  );
}
