import { useMemo, useState } from 'react';
import { Segmented } from '../ui';
import { withinSplit, relation, type WithinSplit } from '../../../lib/lmm/designcheck';
import { mulberry32, normal } from '../../../lib/lmm/random';
import type { Data } from '../../../lib/lmm/design';

/**
 * What varies within what. Three example datasets in long format; for every predictor and every grouping factor the
 * demo computes, from the rows, whether the predictor varies within the factor's levels, between them, or both
 * (`withinSplit`), and assembles the maximal random-effects structure the design allows.
 */
type Example = 'lexical' | 'clinic' | 'neurons';

interface Spec {
  title: string;
  data: Data;
  outcome: string;
  predictors: string[];
  groups: string[];
  /** Grouping factors in which another is nested (for the formula): inner → outer. */
  nestedIn?: Record<string, string>;
  /** A caveat about this design. */
  note?: string;
}

function lexical(): Spec {
  const z = normal(mulberry32(5));
  const subj: string[] = [];
  const item: string[] = [];
  const prime: string[] = [];
  const freq: number[] = [];
  const age: number[] = [];
  const trial: number[] = [];
  const nS = 12;
  const nI = 20;
  const freqOf = Array.from({ length: nI }, () => Math.round(10 * (3 + z())) / 10);
  const ageOf = Array.from({ length: nS }, () => Math.round(25 + 6 * z()));
  for (let s = 0; s < nS; s++)
    for (let i = 0; i < nI; i++) {
      subj.push(`s${String(s + 1).padStart(2, '0')}`);
      item.push(`w${String(i + 1).padStart(2, '0')}`);
      prime.push((s + i) % 2 ? 'related' : 'unrelated');
      freq.push(freqOf[i]);
      age.push(ageOf[s]);
      trial.push(((i + 3 * s) % nI) + 1);
    }
  return {
    title: 'Lexical decision: participants × words, prime counterbalanced across lists',
    data: { rt: subj.map(() => 0), subj, item, prime, log_freq: freq, age, trial },
    outcome: 'rt',
    predictors: ['prime', 'log_freq', 'age', 'trial'],
    groups: ['subj', 'item'],
    note: 'Age is constant within participants but varies within items (each word is seen by people of different ages), so it can have a by-item slope: the age effect may differ between words.',
  };
}

function clinic(): Spec {
  const z = normal(mulberry32(8));
  const patient: string[] = [];
  const clinicId: string[] = [];
  const time: number[] = [];
  const treatment: string[] = [];
  const mood: number[] = [];
  const size: string[] = [];
  for (let c = 0; c < 6; c++)
    for (let p = 0; p < 8; p++) {
      const pm = 5 + 1.5 * z();
      for (let t = 0; t < 4; t++) {
        clinicId.push(`C${c + 1}`);
        patient.push(`C${c + 1}_p${p + 1}`);
        time.push(t);
        treatment.push(p % 2 ? 'therapy' : 'waitlist');
        mood.push(Math.round(10 * (pm + z())) / 10);
        size.push(c < 3 ? 'large' : 'small');
      }
    }
  return {
    title: 'Clinical study: 4 visits per patient, patients in 6 clinics, treatment randomized within clinics',
    data: { symptoms: patient.map(() => 0), patient, clinic: clinicId, time, treatment, mood, clinic_size: size },
    outcome: 'symptoms',
    predictors: ['time', 'treatment', 'mood', 'clinic_size'],
    groups: ['patient', 'clinic'],
    nestedIn: { patient: 'clinic' },
  };
}

function neurons(): Spec {
  const z = normal(mulberry32(3));
  const animal: string[] = [];
  const cell: string[] = [];
  const genotype: string[] = [];
  const drug: string[] = [];
  const depth: number[] = [];
  for (let a = 0; a < 8; a++) {
    const base = 300 + 80 * z();
    for (let c = 0; c < 6; c++) {
      const d = Math.round(base + 60 * z());
      for (const dr of ['baseline', 'drug']) {
        animal.push(`m${a + 1}`);
        cell.push(`m${a + 1}_c${c + 1}`);
        genotype.push(a % 2 ? 'KO' : 'WT');
        drug.push(dr);
        depth.push(d);
      }
    }
  }
  return {
    title: 'Slice electrophysiology: each cell recorded before and after a drug, 6 cells per animal, two genotypes',
    data: { amplitude: animal.map(() => 0), animal, cell, genotype, drug, depth_um: depth },
    outcome: 'amplitude',
    predictors: ['genotype', 'drug', 'depth_um'],
    groups: ['cell', 'animal'],
    nestedIn: { cell: 'animal' },
    note: 'Each cell has one recording per condition, so a by-cell slope for drug cannot be separated from the residual (two observations, two random effects): varying within is necessary for a slope, not sufficient. Drop it to (1 | cell), or record each cell several times per condition.',
  };
}

const MAKERS: Record<Example, () => Spec> = { lexical, clinic, neurons };

const label = (w: WithinSplit) =>
  w.kind === 'within' ? 'within' : w.kind === 'between' ? 'between' : `both (${Math.round(100 * w.withinShare)}% within)`;

export default function WithinBetweenDemo() {
  const [ex, setEx] = useState<Example>('lexical');
  const res = useMemo(() => {
    const spec = MAKERS[ex]();
    const table = spec.predictors.map((p) => ({ p, cells: spec.groups.map((g) => withinSplit(spec.data[p], spec.data[g])) }));
    const terms = spec.groups.map((g, gi) => {
      const slopes = table.filter((r) => r.cells[gi].kind !== 'between').map((r) => r.p);
      return `(1${slopes.map((s) => ` + ${s}`).join('')} | ${g})`;
    });
    const formula = `${spec.outcome} ~ ${spec.predictors.join(' + ')} + ${terms.join(' + ')}`;
    const both = table.filter((r) => r.cells.some((c) => c.kind === 'both')).map((r) => r.p);
    const rels = spec.groups.length === 2 ? relation(spec.data[spec.groups[0]], spec.data[spec.groups[1]]) : null;
    const preview = Array.from({ length: 6 }, (_, r) =>
      [...spec.groups, ...spec.predictors].map((k) => String(spec.data[k][r])),
    );
    return { spec, table, formula, both, rels, preview, n: spec.data[spec.groups[0]].length };
  }, [ex]);

  return (
    <div>
      <Segmented
        label="Example dataset"
        options={[
          { value: 'lexical', label: 'Words and participants' },
          { value: 'clinic', label: 'Patients in clinics' },
          { value: 'neurons', label: 'Cells in animals' },
        ]}
        value={ex}
        onChange={setEx}
      />
      <p className="demo-note" style={{ marginTop: '0.5rem' }}>
        {res.spec.title}. {res.n} rows; first rows:
      </p>
      <div className="arena-table-wrap">
        <table className="demo-table" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem' }}>
          <thead>
            <tr>
              {[...res.spec.groups, ...res.spec.predictors].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {res.preview.map((row, r) => (
              <tr key={r}>
                {row.map((v, k) => (
                  <td key={k}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-sub">Does each predictor vary within the levels of each grouping factor? (computed from the rows)</div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Predictor</th>
              {res.spec.groups.map((g) => (
                <th key={g}>
                  within <code>{g}</code>?
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {res.table.map((r) => (
              <tr key={r.p}>
                <td>
                  <code>{r.p}</code>
                </td>
                {r.cells.map((c, k) => (
                  <td key={k} style={c.kind === 'between' ? { color: 'var(--text-muted)' } : { fontWeight: 600 }}>
                    {label(c)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note" style={{ marginTop: '0.6rem' }}>
        {res.rels && (
          <>
            <code>{res.spec.groups[0]}</code> vs <code>{res.spec.groups[1]}</code>: <b>{res.rels.kind}</b>.{' '}
          </>
        )}
        Maximal random effects (a slope for every predictor that varies within the grouping factor; interactions follow the same rule):
      </p>
      <pre className="bids-tree" style={{ whiteSpace: 'pre-wrap' }}>{res.formula}</pre>
      {res.spec.note && <p className="demo-note">{res.spec.note}</p>}
      {res.both.length > 0 && (
        <p className="demo-note">
          {res.both.map((b) => (
            <code key={b}>{b} </code>
          ))}
          varies both within and between: its slope mixes two effects that can differ. Consider splitting it into a cluster mean and a deviation (
          <a href="../../specification/within-between-decomposition/">within–between decomposition</a>).
        </p>
      )}
    </div>
  );
}
