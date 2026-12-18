import { useState } from 'react';
import { Segmented } from '../ui';

/**
 * The same random-effects structure written for five packages. The reader picks the grouping structure and the
 * random effects; the table gives the formula (or call) in each package, with what it actually fits and whether the
 * formula was run for this page. Plain lookup, no fitting.
 */
type Grouping = 'subj' | 'crossed' | 'nested';
type Re = 'int' | 'corr' | 'zcp';

interface Row {
  pkg: string;
  code: string;
  note?: string;
  run: boolean;
}

const FIXED: Record<Grouping, string> = { subj: 'y ~ c', crossed: 'y ~ c', nested: 'y ~ x' };

function lme4Terms(g: Grouping, re: Re): string {
  const p = g === 'nested' ? 'x' : 'c';
  const t = (grp: string) => (re === 'int' ? `(1 | ${grp})` : re === 'corr' ? `(1 + ${p} | ${grp})` : `(1 + ${p} || ${grp})`);
  if (g === 'subj') return t('subj');
  if (g === 'crossed') return `${t('subj')} + ${t('item')}`;
  return t('school/classroom');
}

function rows(g: Grouping, re: Re): Row[] {
  const p = g === 'nested' ? 'x' : 'c';
  const f = FIXED[g];
  const lme4 = `${f} + ${lme4Terms(g, re)}`;
  const out: Row[] = [];

  out.push({
    pkg: 'pymer4 / lme4',
    code: lme4,
    note:
      re === 'zcp'
        ? `|| removes the correlation only for numeric predictors: with a factor, lme4 still estimates correlations among its levels.`
        : g === 'nested'
          ? 'school/classroom expands to (… | school) + (… | school:classroom): correct even if class IDs repeat across schools.'
          : undefined,
    run: true,
  });

  // bambi: no || syntax and no correlations between group-specific effects.
  const bTerm = (grp: string) => (re === 'int' ? `(1 | ${grp})` : `(1 + ${p} | ${grp})`);
  const bambi = g === 'subj' ? `${f} + ${bTerm('subj')}` : g === 'crossed' ? `${f} + ${bTerm('subj')} + ${bTerm('item')}` : `${f} + ${bTerm('school/classroom')}`;
  out.push({
    pkg: 'bambi',
    code: `bmb.Model("${bambi}", data)`,
    note:
      re === 'corr'
        ? 'bambi fits the intercepts and slopes as independent terms: this is the zero-correlation model, not the correlated one. There is no bambi syntax for the correlation.'
        : re === 'zcp'
          ? '|| is a parse error in bambi; (1 + c | g) is already uncorrelated in bambi (equivalently (1 | g) + (0 + c | g)).'
          : undefined,
    run: true,
  });

  // glmmTMB
  const tTerm = (grp: string) => (re === 'int' ? `(1 | ${grp})` : re === 'corr' ? `(1 + ${p} | ${grp})` : `diag(1 + ${p} | ${grp})`);
  const tmb =
    g === 'subj'
      ? `${f} + ${tTerm('subj')}`
      : g === 'crossed'
        ? `${f} + ${tTerm('subj')} + ${tTerm('item')}`
        : re === 'zcp'
          ? `${f} + ${tTerm('school')} + ${tTerm('school:classroom')}`
          : `${f} + ${tTerm('school/classroom')}`;
  out.push({
    pkg: 'glmmTMB (R)',
    code: `glmmTMB(${tmb}, data = d, REML = TRUE)`,
    note: re === 'zcp' ? 'diag() gives independent random effects; glmmTMB also offers other structures (cs, ar1, …).' : 'Default is ML; REML = TRUE matches lmer.',
    run: false,
  });

  // brms
  out.push({
    pkg: 'brms (R)',
    code: `brm(${lme4}, data = d)`,
    note: re === 'corr' ? 'Correlations get an LKJ prior.' : re === 'zcp' ? '|| works as in lme4, factors included.' : undefined,
    run: false,
  });

  // statsmodels
  let sm: string;
  let smNote: string | undefined;
  if (g === 'subj') {
    sm =
      re === 'int'
        ? `smf.mixedlm("${f}", data, groups="subj")`
        : re === 'corr'
          ? `smf.mixedlm("${f}", data, groups="subj", re_formula="~${p}")`
          : `smf.mixedlm("${f}", data, groups="subj", re_formula="~1", vc_formula={"${p}": "0 + ${p}"})`;
    smNote = re === 'zcp' ? 'The slope becomes an independent variance component within each participant; same fit as lme4 in our check.' : 'Same estimates and likelihood as lme4 in our check; tests are Wald z tests (no Satterthwaite df).';
  } else if (g === 'crossed') {
    sm =
      re === 'int'
        ? `smf.mixedlm("${f}", data, groups=np.ones(len(data)), re_formula="0", vc_formula={"subj": "0 + C(subj)", "item": "0 + C(item)"})`
        : '—';
    smNote =
      re === 'int'
        ? 'Crossed factors only by treating the whole data set as one group with variance components (same fit as lme4 in our check, but slow for large data).'
        : 'Not practical: MixedLM has one grouping factor; crossed random slopes would need one variance component per slope column and level.';
  } else {
    sm =
      re === 'int'
        ? `smf.mixedlm("${f}", data, groups="school", re_formula="1", vc_formula={"classroom": "0 + C(classroom)"})`
        : re === 'corr'
          ? `smf.mixedlm("${f}", data, groups="school", re_formula="~${p}", vc_formula={"classroom": "0 + C(classroom)", "classroom_x": "0 + C(classroom):${p}"})`
          : `smf.mixedlm("${f}", data, groups="school", re_formula="~1", vc_formula={"x": "0 + ${p}", "classroom": "0 + C(classroom)", "classroom_x": "0 + C(classroom):${p}"})`;
    smNote =
      re === 'int'
        ? 'Classes are variance components within each school, so reused class IDs are fine here. Give re_formula="1" explicitly: with vc_formula and no re_formula, our check fitted no school intercept.'
        : 'Class-level slopes as variance components are independent of the class intercepts (no correlation at that level). In our check, these fits stopped at a lower likelihood than the same model in lme4.';
  }
  out.push({ pkg: 'statsmodels MixedLM', code: sm, note: smNote, run: sm !== '—' });
  return out;
}

const PARAMS: Record<Grouping, Record<Re, string>> = {
  subj: { int: '1 SD', corr: '2 SDs + 1 correlation', zcp: '2 SDs' },
  crossed: { int: '2 SDs', corr: '4 SDs + 2 correlations', zcp: '4 SDs' },
  nested: { int: '2 SDs', corr: '4 SDs + 2 correlations', zcp: '4 SDs' },
};

export default function FormulaTranslator() {
  const [g, setG] = useState<Grouping>('crossed');
  const [re, setRe] = useState<Re>('corr');
  return (
    <div>
      <div className="demo-row">
        <Segmented
          label="Grouping"
          options={[
            { value: 'subj', label: 'Participants' },
            { value: 'crossed', label: 'Participants × items' },
            { value: 'nested', label: 'Classes in schools' },
          ]}
          value={g}
          onChange={setG}
        />
        <Segmented
          label="Random effects"
          options={[
            { value: 'int', label: 'Intercepts' },
            { value: 'corr', label: 'Slopes, correlated' },
            { value: 'zcp', label: 'Slopes, uncorrelated' },
          ]}
          value={re}
          onChange={setRe}
        />
      </div>
      <div className="demo-readout">
        <span>
          Variance parameters (besides the residual): <b>{PARAMS[g][re]}</b>
        </span>
        <span>{g === 'nested' ? 'x varies within classrooms (a pupil-level predictor)' : 'c varies within participants (and within items)'}</span>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Package</th>
              <th>Formula or call</th>
              <th>Run for this page</th>
            </tr>
          </thead>
          <tbody>
            {rows(g, re).map((r) => (
              <tr key={r.pkg}>
                <td>{r.pkg}</td>
                <td>
                  <code style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{r.code}</code>
                  {r.note && <div className="demo-note">{r.note}</div>}
                </td>
                <td>{r.code === '—' ? '–' : r.run ? 'yes' : 'no (syntax from the documentation)'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
