/**
 * Pages of the sister EEG and fMRI Encyclopedias that cover the same question as a page of this site. Shown at the
 * end of the page. Sister page ids are <section>/<slug> on each site.
 */
export interface SisterSite {
  name: string;
  url: string;
  /** Titles of the pages linked from here (from each site's structure, December 2026). */
  titles: Record<string, string>;
}

export const sisterSites = {
  eeg: {
    name: 'EEG Encyclopedia',
    url: 'https://mpcoll.github.io/eeg_encyclopedia',
    titles: {
      'statistics/mixed-models': 'Mixed-effects models',
      'statistics/bayesian': 'Bayesian approaches',
      'statistics/effect-sizes-power': 'Effect sizes and power',
      'statistics/reliability': 'Reliability',
      'statistics/multiverse': 'Researcher degrees of freedom and multiverse analysis',
      'analysis/single-trial-models': 'Single-trial models',
      'analysis/mass-univariate-glm': 'Mass-univariate GLM and rERPs',
    },
  },
  fmri: {
    name: 'fMRI Encyclopedia',
    url: 'https://mpcoll.github.io/fmri_encyclopedia',
    titles: {
      'statistics/mixed-effects': 'Mixed-effects vs OLS',
      'statistics/group-glm': 'Group-level models',
      'statistics/power-sample-size': 'Effect sizes, power and sample size',
      'statistics/reliability': 'Reliability',
      'statistics/bayesian': 'Bayesian approaches',
      'statistics/multiverse': 'Analytic flexibility and multiverse analysis',
      'analysis/single-trial': 'Single-trial estimates',
    },
  },
} satisfies Record<string, SisterSite>;

export type SisterId = keyof typeof sisterSites;

/** Topic id on this site → sister pages, as { site, page } pairs. */
export const sisterLinks: Record<string, { site: SisterId; page: string }[]> = {
  'foundations/pseudoreplication': [{ site: 'fmri', page: 'statistics/mixed-effects' }],
  'foundations/anova-to-lmm': [{ site: 'eeg', page: 'statistics/mixed-models' }],
  'specification/crossed-random-effects': [{ site: 'eeg', page: 'statistics/mixed-models' }],
  'design/stimuli-random': [{ site: 'eeg', page: 'statistics/mixed-models' }],
  'simulation/power-simulation': [
    { site: 'eeg', page: 'statistics/effect-sizes-power' },
    { site: 'fmri', page: 'statistics/power-sample-size' },
  ],
  'inference/effect-sizes': [
    { site: 'eeg', page: 'statistics/effect-sizes-power' },
    { site: 'fmri', page: 'statistics/power-sample-size' },
  ],
  'foundations/variance-components': [
    { site: 'eeg', page: 'statistics/reliability' },
    { site: 'fmri', page: 'statistics/reliability' },
  ],
  'bayesian/bayes-intro': [
    { site: 'eeg', page: 'statistics/bayesian' },
    { site: 'fmri', page: 'statistics/bayesian' },
  ],
  'scenarios/single-trial-eeg': [
    { site: 'eeg', page: 'statistics/mixed-models' },
    { site: 'eeg', page: 'analysis/single-trial-models' },
    { site: 'eeg', page: 'analysis/mass-univariate-glm' },
  ],
  'scenarios/trialwise-fmri': [
    { site: 'fmri', page: 'analysis/single-trial' },
    { site: 'fmri', page: 'statistics/mixed-effects' },
    { site: 'fmri', page: 'statistics/group-glm' },
  ],
  'reporting/preregistration': [
    { site: 'eeg', page: 'statistics/multiverse' },
    { site: 'fmri', page: 'statistics/multiverse' },
  ],
};
