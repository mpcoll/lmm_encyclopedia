/** Public addresses of the site and its repository, and what a citation of the site needs. */
import pkg from '../../package.json';

export const SITE_URL = 'https://mpcoll.github.io/lmm_encyclopedia';
export const REPO_URL = 'https://github.com/mpcoll/lmm_encyclopedia';
export const SITE_TITLE = 'Mixed Models Encyclopedia';

/** Released version (package.json). Bump it, with CITATION.cff, for each GitHub release. */
export const SITE_VERSION: string = pkg.version;

/** Author as cited: family name, given names, and the initials used in APA style. */
export const AUTHOR = { family: 'Coll', given: 'Michel-Pierre', initials: 'M.-P.' };

/** Year of the current version, for citations. */
export const SITE_YEAR = 2026;

/**
 * Zenodo concept DOI (resolves to the latest archived release). Leave undefined until the repository is
 * archived on Zenodo; citations then add it automatically.
 */
export const DOI: string | undefined = undefined;
