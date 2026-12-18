/**
 * Single source of truth for the site's structure: sections, groups and topics.
 *
 * Every topic listed here gets a page at /<section>/<topic>/. If a matching file
 * exists at src/content/topics/<section>/<topic>.mdx, that content is rendered;
 * otherwise the page shows a "planned" placeholder with the topic summary.
 *
 * Order here = reading order (sidebar, previous/next links).
 */

export type TopicKind = 'concept' | 'method' | 'compare' | 'guide' | 'scenario';

export interface Topic {
  slug: string;
  title: string;
  summary: string;
  kind?: TopicKind; // defaults to 'concept'
  /** Rendered by a custom page in src/pages instead of the generic topic route. */
  custom?: boolean;
}

export interface Group {
  title: string;
  topics: Topic[];
}

export interface Section {
  id: string;
  title: string;
  /** Short label used in the pipeline map. */
  short: string;
  description: string;
  /** Shown in the pipeline map on the homepage. */
  inPipeline: boolean;
  groups: Group[];
}

export const sections: Section[] = [
  {
    id: 'foundations',
    title: 'Foundations',
    short: 'Foundations',
    description:
      'Why repeated and clustered data need more than ordinary regression, and the ideas every later page relies on: pooling, shrinkage and variance components.',
    inPipeline: true,
    groups: [
      {
        title: 'Why mixed models',
        topics: [
          { slug: 'clustered-data', title: 'Clustered and repeated data', summary: 'Trials within participants, pupils within classes, measurements within animals: what makes observations non-independent.' },
          { slug: 'pseudoreplication', title: 'Pseudoreplication', summary: 'Treating trials as independent participants: how false-positive rates climb with the ICC and the number of trials per unit.' },
          { slug: 'aggregation', title: 'Aggregating first: what you lose', summary: 'Averaging to one value per participant (and per item): when it is fine, when it loses power or validity, and the ecological fallacy.' },
          { slug: 'anova-to-lmm', title: 'From repeated-measures ANOVA to mixed models', summary: 'What rmANOVA assumes (sphericity, balance, one random factor) and how a mixed model relaxes each assumption.' },
        ],
      },
      {
        title: 'Core ideas',
        topics: [
          { slug: 'pooling', title: 'No, complete and partial pooling', summary: 'Separate estimates per group, one estimate for everyone, or a compromise weighted by the data: the idea at the heart of mixed models.' },
          { slug: 'shrinkage', title: 'Shrinkage', summary: 'Why group estimates are pulled toward the mean, by how much, and why that usually improves them.' },
          { slug: 'fixed-vs-random', title: 'Fixed and random effects', summary: 'What the words mean (they mean different things to different people), and the practical question behind them: what should generalize?' },
          { slug: 'variance-components', title: 'Variance components and the ICC', summary: 'Splitting variance between levels; the intraclass correlation and what it tells you about your design.' },
          { slug: 'within-between', title: 'Within- vs between-unit effects', summary: "Simpson's paradox in clustered data: a predictor can have opposite effects within and between participants." },
        ],
      },
      {
        title: 'The model',
        topics: [
          { slug: 'regression-refresher', title: 'Regression refresher', summary: 'The linear model, dummy variables, interactions and residuals, in the notation used on the rest of the site.' },
          { slug: 'likelihood', title: 'Likelihood in brief', summary: 'What maximum likelihood estimation does, the likelihood surface, and why it matters for model comparison.' },
          { slug: 'model-matrix-form', title: 'The mixed model in matrix form', summary: 'y = Xβ + Zb + ε (Laird & Ware): what X, Z, b and their covariance matrices contain for common designs.', kind: 'method' },
        ],
      },
    ],
  },
  {
    id: 'design',
    title: 'Design & data',
    short: 'Design & data',
    description: 'Describing the structure of your data before writing any model: grouping factors, what varies within what, balance and missing data.',
    inPipeline: true,
    groups: [
      {
        title: 'Data structure',
        topics: [
          { slug: 'grouping-factors', title: 'Grouping factors and levels', summary: 'Identifying the units your observations are clustered in, at how many levels, and with how many levels each.' },
          { slug: 'nested-crossed', title: 'Nested vs crossed factors', summary: 'Pupils in classes in schools vs every participant seeing every item: how to tell, and why it changes the model.' },
          { slug: 'within-between-predictors', title: 'What varies within what', summary: 'Classifying each predictor as within- or between-unit for each grouping factor: the step that decides which random slopes are possible.', kind: 'guide' },
          { slug: 'long-format', title: 'Long-format data', summary: 'One row per observation: reshaping, coding identifiers so that nested levels are unique, and checks before modelling.', kind: 'guide' },
        ],
      },
      {
        title: 'Design choices',
        topics: [
          { slug: 'stimuli-random', title: 'Stimuli as a random factor', summary: 'When results should generalize to new items (words, faces, pain stimuli), items are a sample too: the language-as-fixed-effect fallacy.' },
          { slug: 'groups-vs-observations', title: 'How many groups vs how many observations', summary: 'More participants or more trials? How each level of sample size buys precision for different parameters.' },
          { slug: 'design-effect', title: 'Design effect and effective sample size', summary: 'How clustering shrinks the information in N observations, and what that means for planning.' },
          { slug: 'missing-unbalanced', title: 'Missing and unbalanced data', summary: 'Why mixed models handle unequal trial counts and dropout better than rmANOVA, and the missing-at-random assumption they rely on.' },
          { slug: 'time-and-order', title: 'Time, order and learning effects', summary: 'Trial number, session and habituation as predictors; when time needs its own random slope or a residual correlation structure.' },
        ],
      },
    ],
  },
  {
    id: 'specification',
    title: 'Specifying the model',
    short: 'Specify',
    description: 'Fixed effects, coding and centering, and the random-effects structure: the decisions that most change what a mixed model tells you.',
    inPipeline: true,
    groups: [
      {
        title: 'Fixed effects',
        topics: [
          { slug: 'fixed-effects', title: 'Fixed effects and interactions', summary: 'Translating hypotheses into fixed effects; what each coefficient means once interactions are in the model.', kind: 'method' },
          { slug: 'contrast-coding', title: 'Contrast coding', summary: 'Treatment, sum, deviation, Helmert and custom contrasts: the same data, different questions answered by each coefficient.', kind: 'method' },
          { slug: 'compare-contrasts', title: 'Compare: contrast schemes', summary: 'Side by side on one dataset: what each coefficient and "main effect" means, and which scheme matches which hypothesis.', kind: 'compare' },
          { slug: 'centering-scaling', title: 'Centering and scaling', summary: 'Grand-mean vs group-mean centering, scaling continuous predictors, and how each changes the intercept, the slopes and the random effects.', kind: 'method' },
          { slug: 'within-between-decomposition', title: 'Separating within and between effects', summary: 'Splitting a predictor into a cluster mean and a deviation (the "hybrid" or Mundlak approach).', kind: 'method' },
          { slug: 'nonlinear-predictors', title: 'Nonlinear predictors', summary: 'Polynomials and splines for curved relationships, before moving to GAMMs.', kind: 'method' },
        ],
      },
      {
        title: 'Random effects',
        topics: [
          { slug: 'random-intercepts', title: 'Random intercepts', summary: 'Letting each participant (or item) have its own baseline: what is estimated, and what is assumed.', kind: 'method' },
          { slug: 'random-slopes', title: 'Random slopes', summary: 'Letting the effect itself vary between units, and why leaving out a slope that exists inflates false positives.', kind: 'method' },
          { slug: 'random-correlations', title: 'Random-effect correlations', summary: 'Correlations between intercepts and slopes: what they mean, why they are hard to estimate, and zero-correlation models.', kind: 'method' },
          { slug: 'crossed-random-effects', title: 'Crossed random effects', summary: 'Participants and items in the same model: the standard model for experiments with stimuli.', kind: 'method' },
          { slug: 'nested-random-effects', title: 'Nested random effects', summary: 'Three-level models (observations in participants in sites), and the formula traps of nested identifiers.', kind: 'method' },
          { slug: 'random-structure-strategies', title: 'Choosing the random-effects structure', summary: 'Keep it maximal, start maximal and reduce, or select by model comparison: the arguments and the evidence.' },
          { slug: 'compare-random-structures', title: 'Compare: random-effects structures', summary: 'Maximal, parsimonious, zero-correlation and intercept-only models on the same simulated designs: Type I error, power and convergence.', kind: 'compare' },
          { slug: 'formula-syntax', title: 'Formula syntax', summary: 'Writing the same model in pymer4 and lme4, bambi, glmmTMB and brms: (1 | g), (x | g), (x || g), g1/g2 and g1:g2, and what statsmodels can and cannot express.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'estimation',
    title: 'Fitting the model',
    short: 'Fit',
    description: 'How mixed models are estimated, what the fitting software does, and what convergence warnings and singular fits mean.',
    inPipeline: true,
    groups: [
      {
        title: 'Estimation',
        topics: [
          { slug: 'ml-reml', title: 'ML vs REML', summary: 'Why REML gives less biased variance estimates, and why models fitted with REML cannot be compared on their fixed effects.', kind: 'method' },
          { slug: 'how-lme4-fits', title: 'How a mixed model is fitted', summary: 'Penalized least squares and the profiled deviance: the algorithm behind lme4, step by step.', kind: 'method' },
          { slug: 'optimizers', title: 'Optimizers', summary: 'Nelder–Mead, BOBYQA and friends; why results can differ between them, and how to check with allFit().', kind: 'method' },
          { slug: 'blups', title: 'Conditional modes (BLUPs)', summary: 'The estimated random effects: what they are, how uncertain they are, and why they should not be used as data in a second analysis.', kind: 'method' },
        ],
      },
      {
        title: 'When fitting goes wrong',
        topics: [
          { slug: 'convergence', title: 'Convergence warnings', summary: 'What the gradient and Hessian warnings mean, which are false alarms, and a step-by-step troubleshooting order.', kind: 'guide' },
          { slug: 'singular-fits', title: 'Singular fits', summary: 'Variances estimated at zero and correlations at ±1: what causes them, what they do and do not mean, and what to do.' },
          { slug: 'few-groups', title: 'Few groups', summary: 'Five sites, six animals: why variance components are poorly estimated with few levels, and the options (fixed effects, Bayesian priors, small-sample corrections).' },
          { slug: 'compare-fixes', title: 'Compare: fixes for fitting problems', summary: 'Rescaling, other optimizers, dropping correlations, dropping slopes and adding priors, on the same troubled models.', kind: 'compare' },
        ],
      },
    ],
  },
  {
    id: 'diagnostics',
    title: 'Checking the model',
    short: 'Check',
    description: 'Residual diagnostics, assumptions about the random effects, influential participants and model fit.',
    inPipeline: true,
    groups: [
      {
        title: 'Diagnostics',
        topics: [
          { slug: 'assumptions', title: 'Assumptions, ranked', summary: 'Which assumptions of a mixed model matter most for which conclusions, and which matter less than people think.' },
          { slug: 'residuals', title: 'Residual diagnostics', summary: 'Conditional vs marginal residuals, residual plots per level, and heteroscedasticity.', kind: 'method' },
          { slug: 'random-effect-diagnostics', title: 'Checking the random effects', summary: 'Plotting conditional modes, normality of random effects, and what a non-normal distribution can hide.', kind: 'method' },
          { slug: 'simulated-residuals', title: 'Simulation-based residuals (DHARMa)', summary: 'Scaled residuals from simulations of the fitted model: the general-purpose check for GLMMs.', kind: 'method' },
          { slug: 'influence', title: 'Influential participants and items', summary: 'Leave-one-group-out estimates, Cook’s distance per group, and what to do with an influential unit.', kind: 'method' },
          { slug: 'autocorrelation', title: 'Residual autocorrelation', summary: 'Detecting serial dependence between trials or sessions, and when it needs modelling.', kind: 'method' },
          { slug: 'posterior-predictive', title: 'Predictive checks', summary: 'Simulating new data from the fitted model and comparing them with the observed data, in frequentist and Bayesian models.', kind: 'method' },
        ],
      },
    ],
  },
  {
    id: 'inference',
    title: 'Inference',
    short: 'Infer',
    description: 'p-values, confidence intervals, contrasts, effect sizes and model comparison for mixed models, and why each is harder than in ordinary regression.',
    inPipeline: true,
    groups: [
      {
        title: 'Testing fixed effects',
        topics: [
          { slug: 'why-no-pvalues', title: 'Why lme4 gives no p-values', summary: 'The degrees-of-freedom problem in mixed models, and the approximations that try to solve it.' },
          { slug: 'wald-lrt', title: 'Wald tests and likelihood-ratio tests', summary: 'z and χ² tests: easy, asymptotic, and anti-conservative with few groups.', kind: 'method' },
          { slug: 'satterthwaite-kr', title: 'Satterthwaite and Kenward–Roger', summary: 'Approximate denominator degrees of freedom for F and t tests (lmerTest, pbkrtest): how they work and how they differ.', kind: 'method' },
          { slug: 'parametric-bootstrap', title: 'Parametric bootstrap', summary: 'Simulating the null distribution from the fitted model: slow, but trustworthy with few groups.', kind: 'method' },
          { slug: 'compare-pvalue-methods', title: 'Compare: p-value methods', summary: 'Actual vs nominal Type I error of each method as the number of participants and items shrinks.', kind: 'compare' },
        ],
      },
      {
        title: 'Estimates and comparisons',
        topics: [
          { slug: 'confidence-intervals', title: 'Confidence intervals', summary: 'Wald, profile likelihood and bootstrap intervals, for fixed effects and for variance components.', kind: 'method' },
          { slug: 'emmeans-contrasts', title: 'Estimated marginal means and contrasts', summary: 'Getting the comparisons you care about from a fitted model, with emmeans, and correcting for multiple comparisons.', kind: 'method' },
          { slug: 'anova-tables', title: 'ANOVA tables from mixed models', summary: 'Type II vs Type III tests, why coding matters for them, and when an omnibus test is useful.', kind: 'method' },
          { slug: 'effect-sizes', title: 'Effect sizes', summary: 'Marginal and conditional R², standardized effects and why there is no single Cohen’s d for a mixed model.', kind: 'method' },
          { slug: 'testing-random-effects', title: 'Testing random effects', summary: 'Testing whether a variance is zero: the boundary problem and its corrections.', kind: 'method' },
          { slug: 'model-comparison', title: 'Model comparison', summary: 'Likelihood-ratio tests, AIC and BIC for nested and non-nested mixed models; REML/ML pitfalls.', kind: 'method' },
          { slug: 'equivalence', title: 'Equivalence tests and evidence for no effect', summary: 'Showing that an effect is small enough to ignore, with TOST or Bayes factors.', kind: 'method' },
        ],
      },
    ],
  },
  {
    id: 'reporting',
    title: 'Reporting & reproducibility',
    short: 'Report',
    description: 'Writing up a mixed model: what to report, how to plot it, and how to pre-register the modelling decisions.',
    inPipeline: true,
    groups: [
      {
        title: 'Reporting',
        topics: [
          { slug: 'what-to-report', title: 'What to report', summary: 'The minimum: formula, random-effects structure and how it was chosen, estimation method, inference method, software versions.', kind: 'guide' },
          { slug: 'plotting', title: 'Plotting mixed models', summary: 'Model predictions with uncertainty, raw data per participant, shrinkage plots and caterpillar plots.', kind: 'method' },
          { slug: 'tables', title: 'Results tables', summary: 'Fixed effects, variance components and fit statistics in one table, with examples.', kind: 'guide' },
          { slug: 'preregistration', title: 'Pre-registering a mixed model', summary: 'Specifying the model, the reduction strategy for non-convergence, and the inference method in advance.', kind: 'guide' },
          { slug: 'reviewing-papers', title: 'Reviewing a mixed-model paper', summary: 'A checklist of what to look for, and the questions to ask authors.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'simulation',
    title: 'Simulate & plan',
    short: 'Simulate & plan',
    description: 'Simulating data from a mixed model to understand it, to check an analysis before collecting data, and to plan sample sizes.',
    inPipeline: true,
    groups: [
      {
        title: 'Simulation',
        topics: [
          { slug: 'why-simulate', title: 'Why simulate', summary: 'Simulation as the way to understand a model, check that an analysis recovers known effects, and plan a study.' },
          { slug: 'data-generating-process', title: 'Writing a data-generating process', summary: 'From the model equation to code that generates participants, items, trials and noise.', kind: 'method' },
          { slug: 'parameter-values', title: 'Choosing parameter values', summary: 'Where the numbers come from: pilot data, published models, and why the variance components matter as much as the effect.', kind: 'guide' },
          { slug: 'recovery-checks', title: 'Parameter-recovery checks', summary: 'Fitting the planned model to simulated data: bias, coverage and convergence before you collect anything.', kind: 'method' },
        ],
      },
      {
        title: 'Power',
        topics: [
          { slug: 'power-simulation', title: 'Power by simulation', summary: 'The simulate–fit–count loop, how many simulations are enough, and tools (simr, faux, mixedpower).', kind: 'method' },
          { slug: 'participants-vs-items', title: 'Participants vs items vs trials', summary: 'Power surfaces over the numbers of participants, items and repetitions: where adding data helps and where it cannot.' },
          { slug: 'smallest-effect', title: 'Which effect size to power for', summary: 'Smallest effect of interest vs published estimates, and the winner’s curse.', kind: 'guide' },
          { slug: 'compare-power-approaches', title: 'Compare: power approaches', summary: 'Aggregated-data formulas, G*Power-style calculations and full simulation on the same designs.', kind: 'compare' },
        ],
      },
    ],
  },
  {
    id: 'beyond-gaussian',
    title: 'Beyond the Gaussian',
    short: 'Beyond Gaussian',
    description: 'Generalized linear mixed models and other extensions for binary, count, ordinal, bounded and skewed outcomes, nonlinear effects and non-constant variance.',
    inPipeline: true,
    groups: [
      {
        title: 'Generalized linear mixed models',
        topics: [
          { slug: 'glmm-intro', title: 'GLMMs: link functions and families', summary: 'Linear predictor, link and distribution, and why random effects make conditional and marginal effects differ.', kind: 'method' },
          { slug: 'logistic-glmm', title: 'Binary outcomes: logistic GLMMs', summary: 'Accuracy and choice data; odds ratios, predicted probabilities and why ANOVA on proportions misleads.', kind: 'method' },
          { slug: 'binomial-glmm', title: 'Proportions out of n', summary: 'Binomial models for successes out of trials, and observation-level random effects for overdispersion.', kind: 'method' },
          { slug: 'count-glmm', title: 'Count outcomes', summary: 'Poisson, negative binomial and zero-inflated mixed models.', kind: 'method' },
          { slug: 'ordinal-glmm', title: 'Ordinal outcomes', summary: 'Cumulative link mixed models for Likert items and ratings, and the risks of treating them as continuous.', kind: 'method' },
          { slug: 'bounded-outcomes', title: 'Bounded outcomes', summary: 'Beta and ordered-beta models for proportions and visual analogue scales, including exact 0s and 1s.', kind: 'method' },
          { slug: 'glmm-estimation', title: 'Estimating GLMMs', summary: 'Laplace approximation vs adaptive Gauss–Hermite quadrature, and when the difference matters.', kind: 'method' },
          { slug: 'compare-binary', title: 'Compare: binary-outcome approaches', summary: 'Logistic GLMM, linear probability model and ANOVA on proportions on the same data.', kind: 'compare' },
        ],
      },
      {
        title: 'Response times and skewed outcomes',
        topics: [
          { slug: 'rt-models', title: 'Modelling response times', summary: 'Log-transformation, inverse, Gamma and shifted log-normal models, and what each says about the effect.', kind: 'method' },
          { slug: 'compare-rt-models', title: 'Compare: response-time models', summary: 'The same RT data under several distributions: fitted shapes, effect estimates and interpretation.', kind: 'compare' },
        ],
      },
      {
        title: 'Other extensions',
        topics: [
          { slug: 'gamm', title: 'Generalized additive mixed models', summary: 'Smooth effects of time or continuous predictors, with by-participant smooths (mgcv, gamm4).', kind: 'method' },
          { slug: 'residual-structures', title: 'Residual correlation structures', summary: 'AR(1) and other residual covariance structures for longitudinal data (nlme, glmmTMB).', kind: 'method' },
          { slug: 'location-scale', title: 'Location-scale models', summary: 'Modelling the variance too: do some participants or conditions produce more variable responses?', kind: 'method' },
          { slug: 'multivariate-models', title: 'Multivariate mixed models', summary: 'Several outcomes in one model, with correlated random effects across outcomes.', kind: 'method' },
          { slug: 'measurement-models', title: 'Psychometric models as GLMMs', summary: 'Item response theory and signal detection theory written as mixed models.', kind: 'method' },
          { slug: 'meta-analysis', title: 'Meta-analysis as a mixed model', summary: 'Random-effects meta-analysis and multilevel meta-analysis in the same framework.', kind: 'method' },
        ],
      },
    ],
  },
  {
    id: 'bayesian',
    title: 'Bayesian mixed models',
    short: 'Bayesian',
    description: 'Fitting the same models in a Bayesian framework: priors on variance components, posterior inference, and when it helps.',
    inPipeline: true,
    groups: [
      {
        title: 'Bayesian mixed models',
        topics: [
          { slug: 'bayes-intro', title: 'Bayesian mixed models in brief', summary: 'Priors, posteriors and MCMC, applied to the models of the previous sections (brms, Stan).' },
          { slug: 'priors-variance', title: 'Priors for variance components', summary: 'Half-normal, half-t and exponential priors on standard deviations; LKJ priors on correlations.', kind: 'method' },
          { slug: 'prior-predictive', title: 'Prior predictive checks', summary: 'Simulating data from the priors to see whether they make sense on the outcome scale.', kind: 'method' },
          { slug: 'mcmc-diagnostics', title: 'Sampling diagnostics', summary: 'R-hat, effective sample size, divergent transitions, and what to do about them.', kind: 'method' },
          { slug: 'bayesian-inference', title: 'Inference from posteriors', summary: 'Credible intervals, probability of direction, ROPE and Bayes factors, and their sensitivity to priors.', kind: 'method' },
          { slug: 'when-bayes-helps', title: 'When a Bayesian model helps', summary: 'Singular fits, few groups, complex random structures and non-standard outcomes: where priors stabilize the model.' },
          { slug: 'compare-frequentist-bayesian', title: 'Compare: frequentist vs Bayesian fits', summary: 'lme4 and brms on the same data, from easy to troubled designs.', kind: 'compare' },
        ],
      },
    ],
  },
  {
    id: 'scenarios',
    title: 'Scenario lab',
    short: 'Scenario lab',
    description:
      'Worked cases from start to finish: a design, a data simulator, the decisions in order, the recommended model, what goes wrong with the usual shortcut, power, code and a write-up.',
    inPipeline: true,
    groups: [
      {
        title: 'Experiments',
        topics: [
          { slug: 'rt-subjects-items', title: 'Reaction times with participants and items', summary: 'A factorial experiment where every participant responds to many stimuli: crossed random effects and an RT distribution.', kind: 'scenario' },
          { slug: 'accuracy', title: 'Accuracy data', summary: 'Correct/incorrect responses near ceiling: a logistic GLMM instead of ANOVA on percentages.', kind: 'scenario' },
          { slug: 'repeated-ratings', title: 'Repeated ratings across trials', summary: 'Pain, affect or confidence ratings on a scale over many trials, with habituation and a stimulus-intensity slope.', kind: 'scenario' },
          { slug: 'likert', title: 'Likert questionnaires', summary: 'Ordinal responses to several items per construct: cumulative link mixed models with participants and items.', kind: 'scenario' },
        ],
      },
      {
        title: 'Longitudinal and nested designs',
        topics: [
          { slug: 'longitudinal-growth', title: 'Longitudinal growth', summary: 'Measurements at uneven times with dropout: growth curves, time coding and residual correlation.', kind: 'scenario' },
          { slug: 'intervention-trial', title: 'A pre–post intervention study', summary: 'Baseline adjustment, group × time interactions and change scores in a mixed model.', kind: 'scenario' },
          { slug: 'three-level', title: 'Three-level nesting', summary: 'Pupils in classes in schools, or trials in sessions in participants: where the variance is, and at which level each predictor acts.', kind: 'scenario' },
          { slug: 'multi-site', title: 'Multi-site study', summary: 'Sites as a random or a fixed factor, with few sites and unequal sample sizes.', kind: 'scenario' },
          { slug: 'few-animals', title: 'Few animals, many cells', summary: 'Many measurements from few animals or slices: the clearest case of pseudoreplication in laboratory research.', kind: 'scenario' },
        ],
      },
      {
        title: 'Neuroscience data',
        topics: [
          { slug: 'single-trial-eeg', title: 'Single-trial EEG amplitudes', summary: 'Trial-level ERP amplitudes or band power with participants and items, instead of averaged ERPs.', kind: 'scenario' },
          { slug: 'trialwise-fmri', title: 'Trial-wise fMRI estimates', summary: 'Single-trial betas from an ROI modelled with participants and stimuli as random effects.', kind: 'scenario' },
          { slug: 'physiology', title: 'Continuous physiological measures', summary: 'Heart rate, skin conductance or pupil size over time within trials: GAMMs and autocorrelation.', kind: 'scenario' },
        ],
      },
    ],
  },
  {
    id: 'reference',
    title: 'Reference',
    short: 'Reference',
    description: 'Comparison matrix, decision guide, formula cheat sheet, warnings index, glossary and bibliography.',
    inPipeline: true,
    groups: [
      {
        title: 'Reference',
        topics: [
          { slug: 'decision-guide', title: 'Which model do I need?', summary: 'An interactive question flow from your data structure and outcome to a model, with the caveats that apply.', kind: 'guide' },
          { slug: 'comparison-matrix', title: 'Method comparison matrix', summary: 'All comparison tables in one filterable place.', kind: 'compare' },
          { slug: 'glossary', title: 'Glossary', summary: 'Definitions of the terms used across the site.', custom: true },
          { slug: 'formula-cheat-sheet', title: 'Formula cheat sheet', summary: 'Common designs and their formulas in pymer4/lme4, bambi, glmmTMB and brms.' },
          { slug: 'warnings-index', title: 'Warnings and errors index', summary: 'Every common warning and error message, what it means, and where it is explained.' },
          { slug: 'pitfalls', title: 'Common pitfalls', summary: 'The mistakes reviewers see most often.' },
          { slug: 'bibliography', title: 'Annotated bibliography', summary: 'Key papers and books, with notes.' },
          { slug: 'toolboxes', title: 'Software comparison', summary: 'lme4, lmerTest, glmmTMB, nlme, brms, MixedModels.jl, statsmodels, bambi and pymer4: what each can fit.' },
        ],
      },
    ],
  },
  {
    id: 'about',
    title: 'About this site',
    short: 'About',
    description: 'How to use the encyclopedia and how its pages are built.',
    inPipeline: false,
    groups: [
      {
        title: 'About this site',
        topics: [
          { slug: 'how-to-use', title: 'How to use this site', summary: 'Navigating the workflow map, learning paths and page structure.', kind: 'guide' },
          { slug: 'page-template', title: 'Page template', summary: 'The structure every method page follows, with live examples of each building block.', kind: 'guide' },
          { slug: 'reviewing', title: 'Reviewing a page', summary: 'How pages are checked by independent experts, what reviewers look for, and the review status of every page.', kind: 'guide' },
          { slug: 'citing', title: 'How to cite', summary: 'Citing the site or one of its pages, versions and archived releases, licences, and the sister EEG and fMRI Encyclopedias.', kind: 'guide' },
        ],
      },
    ],
  },
];

export const kindLabels: Record<TopicKind, string> = {
  concept: 'Concept',
  method: 'Method',
  compare: 'Compare',
  guide: 'Guide',
  scenario: 'Scenario',
};

export function getSection(id: string): Section | undefined {
  return sections.find((s) => s.id === id);
}

export interface FlatTopic extends Topic {
  section: Section;
  group: Group;
  id: string; // "<section>/<slug>"
}

export const allTopics: FlatTopic[] = sections.flatMap((section) =>
  section.groups.flatMap((group) =>
    group.topics.map((t) => ({ ...t, section, group, id: `${section.id}/${t.slug}` })),
  ),
);
