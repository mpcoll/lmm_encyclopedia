/** Public datasets used by real-data demos: where to get them and what to cite. */
export interface Dataset {
  name: string;
  url: string;
  /** Reference ids (src/data/references.ts) to cite with the dataset. */
  cite: string[];
}

// Add an entry when the first real-data demo is written, e.g. lme4's sleepstudy, an OSF dataset from a
// published experiment, or an open dataset from the sister EEG/fMRI sites.
export const DATASETS: Record<string, Dataset> = {};

export type DatasetId = string;
