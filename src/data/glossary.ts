/**
 * Glossary terms. Use in MDX with <Term id="...">text</Term>; the full list is
 * rendered at /reference/glossary/.
 */
export interface GlossaryEntry {
  term: string;
  definition: string;
  /** Optional topic id ("section/slug") with the full explanation. */
  see?: string;
}

export const glossary: Record<string, GlossaryEntry> = {
  blup: {
    term: 'Conditional modes (BLUPs)',
    definition:
      'Estimates of the individual random effects given the data and the fitted model, sometimes called best linear unbiased predictions.',
    see: 'estimation/blups',
  },
  crossed: {
    term: 'Crossed random effects',
    definition:
      'Grouping factors whose levels combine freely, as when every participant sees every item. Each observation belongs to one participant and one item.',
    see: 'design/nested-crossed',
  },
  centering: {
    term: 'Centering',
    definition:
      'Subtracting a constant from a predictor so that zero means something: the grand mean (grand-mean centering), or each cluster\'s own mean (group-mean or within-cluster centering). Grand-mean centering changes what the intercept (and lower-order terms in interactions) mean, not the fit; group-mean centering removes the between-cluster differences from the predictor and changes the model.',
    see: 'specification/centering-scaling',
  },
  'contrast-coding': {
    term: 'Contrast coding',
    definition:
      'The numbers that stand for the levels of a categorical predictor in the model matrix. They decide what the intercept and each coefficient estimate (for example a difference from a reference level, or from the grand mean), not how well the model fits.',
    see: 'specification/contrast-coding',
  },
  'design-effect': {
    term: 'Design effect',
    definition:
      'The factor by which clustering inflates the variance of an estimate compared with a simple random sample of the same size: 1 + (m − 1) × ICC for clusters of size m.',
    see: 'design/design-effect',
  },
  'fixed-effect': {
    term: 'Fixed effect',
    definition:
      'A parameter estimated directly as one value for the whole population, such as the average effect of a condition.',
    see: 'foundations/fixed-vs-random',
  },
  glmm: {
    term: 'Generalized linear mixed model (GLMM)',
    definition:
      'A mixed model whose outcome follows a non-normal distribution (binomial, Poisson…) linked to the linear predictor through a link function.',
    see: 'beyond-gaussian/glmm-intro',
  },
  'grouping-factor': {
    term: 'Grouping factor',
    definition:
      'A variable whose levels define clusters of non-independent observations (participant, item, class, site). Random effects are defined by grouping factors.',
    see: 'design/grouping-factors',
  },
  icc: {
    term: 'Intraclass correlation (ICC)',
    definition:
      'The share of the total variance that lies between groups; equivalently, the expected correlation between two observations from the same group.',
    see: 'foundations/variance-components',
  },
  'kenward-roger': {
    term: 'Kenward–Roger approximation',
    definition:
      'A method that adjusts both the standard errors of the fixed effects and the denominator degrees of freedom, accurate with few groups for Gaussian models fitted with REML.',
    see: 'inference/satterthwaite-kr',
  },
  'link-function': {
    term: 'Link function',
    definition:
      'The function that connects the mean of the outcome to the linear predictor, such as the logit for binary outcomes or the log for counts.',
    see: 'beyond-gaussian/glmm-intro',
  },
  'maximal-model': {
    term: 'Maximal model',
    definition:
      'The model with every random slope and correlation that the design justifies, as advocated by Barr et al. (2013).',
    see: 'specification/random-structure-strategies',
  },
  nested: {
    term: 'Nested random effects',
    definition:
      'Grouping factors where each level of one belongs to exactly one level of the other, as pupils within classes.',
    see: 'design/nested-crossed',
  },
  overdispersion: {
    term: 'Overdispersion',
    definition:
      'More variance in a count or binomial outcome than the model’s distribution implies, which makes standard errors too small if ignored.',
    see: 'beyond-gaussian/count-glmm',
  },
  'partial-pooling': {
    term: 'Partial pooling',
    definition:
      'Estimating each group with a weighted compromise between its own data and the overall estimate; the weight depends on the group’s sample size and on the between-group variance.',
    see: 'foundations/pooling',
  },
  'power-simulation': {
    term: 'Power by simulation',
    definition:
      'Estimating statistical power by repeatedly simulating data from an assumed model, fitting the planned analysis, and counting how often the effect is detected.',
    see: 'simulation/power-simulation',
  },
  pseudoreplication: {
    term: 'Pseudoreplication',
    definition:
      'Treating non-independent observations (trials, cells) as if they were independent replicates, which understates standard errors and inflates false positives.',
    see: 'foundations/pseudoreplication',
  },
  'random-effect': {
    term: 'Random effect',
    definition:
      'A parameter that varies between the levels of a grouping factor (participants, items, sites) and is modelled as drawn from a distribution, usually normal, whose variance is estimated.',
    see: 'foundations/fixed-vs-random',
  },
  'random-intercept': {
    term: 'Random intercept',
    definition:
      'A by-group deviation from the overall intercept: each participant (or item) has its own baseline.',
    see: 'specification/random-intercepts',
  },
  'random-slope': {
    term: 'Random slope',
    definition:
      'A by-group deviation from a fixed effect: the effect of a predictor is allowed to differ between participants (or items).',
    see: 'specification/random-slopes',
  },
  reml: {
    term: 'Restricted maximum likelihood (REML)',
    definition:
      'A likelihood that accounts for the degrees of freedom used by the fixed effects, giving less biased variance estimates than ML. Models differing in fixed effects cannot be compared with REML likelihoods.',
    see: 'estimation/ml-reml',
  },
  satterthwaite: {
    term: 'Satterthwaite approximation',
    definition:
      'A method that approximates the denominator degrees of freedom for t and F tests in mixed models from the variance components.',
    see: 'inference/satterthwaite-kr',
  },
  shrinkage: {
    term: 'Shrinkage',
    definition:
      'The pull of group-level estimates toward the overall mean that results from partial pooling. It is strongest for small, noisy groups.',
    see: 'foundations/shrinkage',
  },
  'singular-fit': {
    term: 'Singular fit',
    definition:
      'A fit in which the estimated random-effects covariance matrix is on the boundary of its space: a variance estimated at zero or a correlation at ±1.',
    see: 'estimation/singular-fits',
  },
};
