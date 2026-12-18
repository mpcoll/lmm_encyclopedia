import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

/**
 * Written topic pages. File path = topic id: src/content/topics/<section>/<slug>.mdx
 * must match an entry in src/data/structure.ts.
 */
const topics = defineCollection({
  loader: glob({ pattern: '**/*.{md,mdx}', base: './src/content/topics' }),
  schema: z.object({
    /** Overrides the title in structure.ts if set. */
    title: z.string().optional(),
    /** One-sentence description used for SEO and link previews. */
    description: z.string().optional(),
    /** draft: written, not reviewed. review: a review is under way. Omit once the page has been reviewed. */
    status: z.enum(['draft', 'review']).optional(),
    /** Completed expert reviews, newest last. A page with reviews and no status shows a Reviewed badge. */
    reviews: z
      .array(
        z.object({
          name: z.string(),
          affiliation: z.string().optional(),
          /** ORCID or personal page. */
          url: z.url().optional(),
          date: z.coerce.date(),
        }),
      )
      .optional(),
    updated: z.coerce.date().optional(),
    /** Link to the companion notebook in notebooks/, relative to the repo root. */
    notebook: z.string().optional(),
  }),
});

export const collections = { topics };
