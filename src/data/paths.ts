/** Learning paths: curated sequences of topic ids ("section/slug"). */
export interface LearningPath {
  id: string;
  title: string;
  description: string;
  topics: string[];
}

export const learningPaths: LearningPath[] = [
  {
    id: 'one-sitting',
    title: 'Mixed models in one sitting',
    description: 'Why clustered data need mixed models, and the ideas that make them work: pooling, shrinkage and variance components.',
    topics: ['foundations/clustered-data', 'foundations/pseudoreplication', 'foundations/pooling', 'foundations/shrinkage', 'foundations/fixed-vs-random', 'foundations/variance-components', 'specification/random-intercepts', 'specification/random-slopes', 'inference/why-no-pvalues'],
  },
  {
    id: 'from-anova',
    title: 'From repeated-measures ANOVA to mixed models',
    description: 'For readers who know rmANOVA: what changes, what stays the same, and how to report the new model.',
    topics: ['foundations/anova-to-lmm', 'foundations/aggregation', 'design/within-between-predictors', 'specification/contrast-coding', 'specification/random-slopes', 'inference/satterthwaite-kr', 'inference/anova-tables', 'inference/emmeans-contrasts', 'reporting/what-to-report'],
  },
  {
    id: 'subjects-items',
    title: 'Participants and items',
    description: 'Experiments with stimuli: crossed random effects, the random-effects structure debate, and power over participants and items.',
    topics: ['design/stimuli-random', 'design/nested-crossed', 'specification/crossed-random-effects', 'specification/random-structure-strategies', 'specification/compare-random-structures', 'estimation/singular-fits', 'inference/compare-pvalue-methods', 'simulation/participants-vs-items', 'scenarios/rt-subjects-items'],
  },
  {
    id: 'longitudinal',
    title: 'Longitudinal data',
    description: 'Change over time: coding time, separating within- and between-person effects, residual correlation and dropout.',
    topics: ['design/time-and-order', 'design/missing-unbalanced', 'specification/centering-scaling', 'specification/within-between-decomposition', 'diagnostics/autocorrelation', 'beyond-gaussian/residual-structures', 'beyond-gaussian/gamm', 'scenarios/longitudinal-growth', 'scenarios/intervention-trial'],
  },
  {
    id: 'non-gaussian',
    title: 'Binary, count and rating outcomes',
    description: 'When the outcome is not a normally distributed number: GLMMs, ordinal models and response-time distributions.',
    topics: ['beyond-gaussian/glmm-intro', 'beyond-gaussian/logistic-glmm', 'beyond-gaussian/compare-binary', 'beyond-gaussian/count-glmm', 'beyond-gaussian/ordinal-glmm', 'beyond-gaussian/bounded-outcomes', 'beyond-gaussian/rt-models', 'diagnostics/simulated-residuals', 'scenarios/accuracy'],
  },
  {
    id: 'planning',
    title: 'Planning a study by simulation',
    description: 'From a data-generating process to a sample-size justification you can defend.',
    topics: ['simulation/why-simulate', 'simulation/data-generating-process', 'simulation/parameter-values', 'simulation/recovery-checks', 'simulation/power-simulation', 'simulation/participants-vs-items', 'simulation/smallest-effect', 'simulation/compare-power-approaches', 'reporting/preregistration'],
  },
  {
    id: 'choosing',
    title: 'Choosing methods',
    description: 'All comparison pages, in workflow order.',
    topics: ['specification/compare-contrasts', 'specification/compare-random-structures', 'estimation/compare-fixes', 'inference/compare-pvalue-methods', 'simulation/compare-power-approaches', 'beyond-gaussian/compare-binary', 'beyond-gaussian/compare-rt-models', 'bayesian/compare-frequentist-bayesian'],
  },
  {
    id: 'reviewing',
    title: 'Reviewing a mixed-model paper',
    description: 'What to check, what is often missing, and what good reporting looks like.',
    topics: ['foundations/pseudoreplication', 'specification/random-structure-strategies', 'estimation/singular-fits', 'inference/compare-pvalue-methods', 'inference/effect-sizes', 'reporting/what-to-report', 'reporting/reviewing-papers', 'reference/pitfalls'],
  },
];
