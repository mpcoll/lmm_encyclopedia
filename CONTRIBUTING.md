# Contributing

## Running the site locally

Requires Node.js 22+.

```bash
npm install
npm run dev      # http://localhost:4321/lmm_encyclopedia/
npm test         # unit tests for the browser-side statistics (vitest)
npm run build    # static site in dist/
```

Pushing to `main` builds and deploys to GitHub Pages (`.github/workflows/deploy.yml`).
Pull requests are built but not deployed.

## Where things live

| Path | What |
|---|---|
| `src/data/structure.ts` | Sections, groups and topics: the single source of truth for navigation and URLs |
| `src/content/topics/<section>/<slug>.mdx` | Written pages. A topic without a file shows a "planned" placeholder |
| `src/components/blocks/` | Page-template blocks (`<TLDR>`, `<ClassicResult>`, `<Choosing>`, `<Decisions>`, `<Pitfalls>`, `<Reporting>`, `<TheMath>`, `<Term>`, `<Demo>`, `<Cite>`, `<References>`), available in every MDX page without importing |
| `src/components/demos/` | Interactive demos (React), one folder per section. Shared sliders and plots in `ui.tsx` |
| `src/data/glossary.ts` | Glossary terms used by `<Term id="…">` |
| `src/data/references.ts` | Bibliography used by `<Cite id="…">` and `<References ids={[…]}>`; DOIs checked with `data/scripts/verify_references.py` |
| `src/lib/lmm/` | Browser-side statistics for demos: seeded random numbers, partial pooling, and (planned) the mixed-model fitter and Monte Carlo workers. Numerical code is unit-tested, against lme4 output where it fits models (`npm test`) |
| `src/data/sister-links.ts` | Links from pages here to matching pages of the EEG and fMRI Encyclopedias |
| `src/data/paths.ts` | Learning paths |
| `notebooks/` | Companion Jupyter notebooks (Python, pymer4 and bambi) |
| `data/scripts/` | R scripts that generate test fixtures and precomputed simulation grids into `public/data/` (packages in `data/r-packages.txt`), and the Python reference checker |

## Writing a page

1. Make sure the topic exists in `src/data/structure.ts`.
2. Create `src/content/topics/<section>/<slug>.mdx` with frontmatter:

   ```yaml
   ---
   description: One sentence for search engines and link previews.
   status: draft        # draft | review; remove the line once the page has been reviewed
   notebook: notebooks/<section>/<slug>.ipynb   # optional
   ---
   ```

3. Follow the page template; the live reference is the
   [Page template](https://mpcoll.github.io/lmm_encyclopedia/about/page-template/) page
   (source: `src/content/topics/about/page-template.mdx`).
4. Demos: write a React component in `src/components/demos/<section>/`, import it in the MDX file and
   use it with `client:visible` inside a `<Demo>` frame. Put the statistics in `src/lib/lmm/` with unit tests,
   simulate with the seeded generators in `src/lib/lmm/random.ts`, and state the data-generating model in the
   demo's caption.
5. Code: Python first (pymer4, bambi), then the same model in R, as two fenced blocks inside `<CodeTabs>`.
   When Python has no equivalent, give the R code alone and say so. When the page simulates data, include the
   code that simulates it. Run every snippet before committing; the versions it was checked with are in
   `src/data/versions.ts`.

## References

Add new references to `src/data/references.ts`, then check them against Crossref (needs internet
access):

```bash
python data/scripts/verify_references.py
```

The same check runs on GitHub whenever `src/data/references.ts` changes.
