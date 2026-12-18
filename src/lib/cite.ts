/** Citation strings for the whole site and for one page (APA 7 style and BibTeX). */
import { AUTHOR, DOI, SITE_TITLE, SITE_URL, SITE_VERSION, SITE_YEAR } from '../data/site';

const doiUrl = DOI ? `https://doi.org/${DOI}` : undefined;

export function siteApa(): string {
  return `${AUTHOR.family}, ${AUTHOR.initials} (${SITE_YEAR}). ${SITE_TITLE} (Version ${SITE_VERSION}) [Interactive website]. ${doiUrl ?? `${SITE_URL}/`}`;
}

export function pageApa(title: string, path: string): string {
  return `${AUTHOR.family}, ${AUTHOR.initials} (${SITE_YEAR}). ${title}. In ${SITE_TITLE} (Version ${SITE_VERSION}). ${SITE_URL}/${path}/`;
}

function bib(key: string, fields: Record<string, string | undefined>): string {
  const body = Object.entries(fields)
    .filter(([, v]) => v)
    .map(([k, v]) => `  ${k.padEnd(13)}= {${v}}`)
    .join(',\n');
  return `@misc{${key},\n${body}\n}`;
}

export function siteBibtex(): string {
  return bib(`${AUTHOR.family.toLowerCase()}${SITE_YEAR}lmm`, {
    author: `${AUTHOR.family}, ${AUTHOR.given}`,
    title: `{${SITE_TITLE}}`,
    year: String(SITE_YEAR),
    version: SITE_VERSION,
    howpublished: 'Interactive website',
    doi: DOI,
    url: `${SITE_URL}/`,
  });
}

export function pageBibtex(title: string, path: string): string {
  return bib(`${AUTHOR.family.toLowerCase()}${SITE_YEAR}${path.split('/').pop()!.replace(/-/g, '')}`, {
    author: `${AUTHOR.family}, ${AUTHOR.given}`,
    title,
    booktitle: `{${SITE_TITLE}}`,
    year: String(SITE_YEAR),
    version: SITE_VERSION,
    url: `${SITE_URL}/${path}/`,
  });
}
