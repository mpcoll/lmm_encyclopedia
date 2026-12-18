/**
 * Browser mixed models for the site's demos. Validated against lme4 1.1-35 and lmerTest 3.1-3 on the fixtures in
 * __tests__/fixtures (data/scripts/make_lmm_fixtures.R).
 *
 *   import { lmer, coefTable, anovaTerms, lrt, simulate, refit } from '../lib/lmm';
 *   const fit = lmer('rt ~ cond + (1 + cond | subj) + (1 | item)', data, { contrasts: { cond: 'sum' } });
 *   coefTable(fit);            // estimates, SEs, Satterthwaite df, t and p
 *   anovaTerms(fit);           // F tests per term
 *   refit(fit, simulate(fit, 1));
 */
export { lmer, refit, simulate, LmerModel, type LmerFit, type LmerOptions, type VarCorrTerm, type RanefTerm } from './fit';
export { buildDesign, type Data, type Design, type DesignOptions, type ContrastSpec } from './design';
export { parseFormula, type ParsedFormula } from './formula';
export { coefTable, anovaTerms, contest1D, contestMD, lrt, satterthwaite, type CoefRow, type AnovaRow, type DfMethod } from './inference';
export { pT2, pFUpper, pChisqUpper, pNormUpper, qT2 } from './distributions';
export { mulberry32, normal } from './random';
export { MonteCarloRunner, simLayout, simulateY, summarize, wilson, type SimSpec, type Analysis, type RepResult, type AnalysisSummary } from './montecarlo';
export { runMonteCarlo, type MonteCarloOptions, type MonteCarloHandle } from './mcClient';
