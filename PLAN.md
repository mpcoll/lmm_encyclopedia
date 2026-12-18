# Mixed Models Encyclopedia — Project Plan

An interactive website on linear and generalized mixed-effects models, from the structure of the data to
reporting, with a strong focus on **choosing between modelling options**, on **simulation**, and on **practical
advice for real designs**. Sister project of the [EEG Encyclopedia](https://github.com/mpcoll/eeg_encyclopedia) and
the [fMRI Encyclopedia](https://github.com/mpcoll/fmri_encyclopedia), built on the same site template.

## Scope decisions

| Decision | Choice | Consequence |
|---|---|---|
| Audience | Graduate students and researchers in psychology, neuroscience and the life sciences who know regression and have met (rm)ANOVA | Foundations are a refresher, not an intro course. Examples come from several fields, with a neuroscience thread (single-trial EEG, trial-wise fMRI, physiology). |
| Core theme | **Choices and trade-offs** | No option is presented alone: random-effects structure, coding, centering, estimation, p-value method, outcome distribution — each shows the alternatives, their assumptions, and when each wins or fails (section 3). |
| Second theme | **Simulation** | Almost every demo simulates data from a stated model, so the truth is known. Every page that simulates gives the code to do it, because simulation is also the practical tool for checking an analysis and planning sample size. |
| Language | English only (for now) | No i18n framework. Content lives in Markdown files, never hard-coded in components. |
| Software | **Python first, R in a second tab**: pymer4 (frequentist; a front end to R's lme4, lmerTest and emmeans) and bambi (Bayesian, on PyMC), then the same model in R (lme4, lmerTest, emmeans, glmmTMB, DHARMa, simr, brms, ordinal, mgcv) | Decided with the site's owner. pymer4 gives lme4's exact numbers from Python, but needs R installed (conda, from the `ejolly` and `conda-forge` channels, installs both; no pip, Windows via WSL). Known gaps, where pages give R code only and say so: residual correlation structures (nlme), GAMMs with by-subject smooths (mgcv), frequentist negative-binomial, zero-inflated and beta GLMMs (glmmTMB; bambi covers them in Bayesian form), simr-style power and DHARMa residual checks (pages show the simulation by hand in Python instead). statsmodels' `MixedLM` is not used: it has no crossed random effects or GLMMs. |
| Visibility | Public | Free hosting on GitHub Pages. |
| License | Code under MIT, written content under CC BY 4.0 | See `LICENSE` and `LICENSE-CONTENT`. |

### What is different from the EEG and fMRI sites

- **A modelling workflow, not a data pipeline.** The homepage map follows a model rather than a signal:
  *Foundations → Design & data → Specify → Fit → Check → Infer → Report*.
- **Simulation is the main teaching tool.** The data are small (thousands of rows), so models are fitted and
  simulated **live in the browser** by a small mixed-model engine written in TypeScript (section 6), rather than
  precomputed. Heavy Monte Carlo (thousands of fits per setting) is precomputed (R/lme4) and looked up.
- **A Scenario lab.** The other sites are organized by method only. Here a set of worked cases (section 2, *Scenario
  lab*) takes common designs from start to finish: the "practical advice" half of the site.
- **Warnings are content.** Convergence warnings and singular fits are what readers search for, so method pages
  have a *What the warning means* block and the Reference section has a warnings and errors index.

---

## 1. Site architecture

- **Homepage = interactive workflow map.** A clickable flowchart
  *Foundations → Design & data → Specify → Fit → Check → Infer → Report*, with:
  - **Simulate & plan** as a loop from *Specify* back to *Design* ("refine the design before collecting data");
  - **Beyond the Gaussian** (GLMMs, RT models, GAMMs…) as a branch from *Specify* into *Fit*;
  - **Bayesian mixed models** as an alternative route from *Fit* to *Infer*;
  - **Scenario lab** and **Reference**, used throughout.
- **Learning paths** (`src/data/paths.ts`):
  - *Mixed models in one sitting* — clustering, pooling, shrinkage, variance components, intercepts and slopes
  - *From repeated-measures ANOVA to mixed models*
  - *Participants and items* — crossed random effects, the random-structure debate, power over both
  - *Longitudinal data* — time coding, within/between effects, residual correlation, dropout
  - *Binary, count and rating outcomes* — GLMMs, ordinal and RT models
  - *Planning a study by simulation*
  - *Choosing methods* — all Compare pages, in workflow order
  - *Reviewing a mixed-model paper*
- **Global features** (from the template): full-text search, glossary hover cards, light/dark mode, per-page
  citations, previous/next navigation, review status badges, links to the matching pages of the sister sites.

---

## 2. Content sections

The canonical list (titles, slugs, one-line summaries) is `src/data/structure.ts`: 122 topics in total.
**Compare** pages in bold.

### 0. Foundations
- Clustered and repeated data; pseudoreplication; aggregating first and what it loses
- From repeated-measures ANOVA to mixed models
- No, complete and partial pooling; shrinkage; fixed vs random effects (what the words mean, and the practical
  question behind them); variance components and the ICC; within- vs between-unit effects (Simpson's paradox)
- Regression refresher; likelihood in brief; the model in matrix form (Laird & Ware)

### 1. Design & data
- Grouping factors and levels; nested vs crossed; what varies within what; long-format data
- Stimuli as a random factor (language-as-fixed-effect fallacy); groups vs observations per group; design effect;
  missing and unbalanced data; time, order and learning effects

### 2. Specifying the model
- Fixed effects and interactions; contrast coding — **Compare: contrast schemes**; centering and scaling;
  separating within and between effects; nonlinear predictors
- Random intercepts; random slopes; random-effect correlations; crossed and nested random effects
- Choosing the random-effects structure — **Compare: random-effects structures** (maximal, parsimonious,
  zero-correlation, intercept-only: Type I error, power and convergence)
- Formula syntax across packages

### 3. Fitting the model
- ML vs REML; how a mixed model is fitted (penalized least squares, profiled deviance); optimizers; conditional
  modes (BLUPs)
- Convergence warnings; singular fits; few groups — **Compare: fixes for fitting problems**

### 4. Checking the model
- Assumptions, ranked by how much they matter; residuals; checking random effects; simulation-based residuals
  (DHARMa); influential participants and items; residual autocorrelation; predictive checks

### 5. Inference
- Why lme4 gives no p-values; Wald and LRT; Satterthwaite and Kenward–Roger; parametric bootstrap —
  **Compare: p-value methods** (actual vs nominal Type I error as groups shrink)
- Confidence intervals; estimated marginal means and contrasts; ANOVA tables (Type II/III); effect sizes
  (marginal/conditional R²); testing random effects (boundary problem); model comparison; equivalence tests

### 6. Reporting & reproducibility
- What to report; plotting mixed models; results tables; pre-registering a mixed model (including the reduction
  strategy for non-convergence); reviewing a mixed-model paper

### 7. Simulate & plan (branch)
- Why simulate; writing a data-generating process; choosing parameter values; parameter-recovery checks
- Power by simulation; participants vs items vs trials; which effect size to power for —
  **Compare: power approaches**

### 8. Beyond the Gaussian (branch)
- GLMMs: link functions and families; logistic; binomial; counts (Poisson, negative binomial, zero-inflated);
  ordinal; bounded outcomes (beta, ordered beta); Laplace vs quadrature — **Compare: binary-outcome approaches**
- Response times (log, inverse, Gamma, shifted log-normal) — **Compare: response-time models**
- GAMMs; residual correlation structures; location-scale models; multivariate models; IRT and SDT as GLMMs;
  meta-analysis as a mixed model

### 9. Bayesian mixed models
- Bayesian mixed models in brief; priors for variance components; prior predictive checks; sampling diagnostics;
  inference from posteriors; when a Bayesian model helps — **Compare: frequentist vs Bayesian fits**

### 10. Scenario lab
Worked cases, one page each, all with the same structure: the study and its data-structure diagram → a live
simulator of the design with sliders for the true parameters → the decisions in order → the recommended model and
the alternatives → what goes wrong with the common shortcut (shown by simulation) → power curve → R code →
a methods paragraph.
- Experiments: reaction times with participants and items; accuracy data; repeated ratings across trials (pain,
  affect, confidence; habituation and a stimulus-intensity slope); Likert questionnaires
- Longitudinal and nested: longitudinal growth; pre–post intervention study; three-level nesting; multi-site
  study; few animals, many cells
- Neuroscience: single-trial EEG amplitudes; trial-wise fMRI estimates; continuous physiological measures

### 11. Reference
- *Which model do I need?* (interactive decision guide); master comparison matrix; glossary; formula cheat sheet
  (lme4, glmmTMB, brms, statsmodels, MixedModels.jl); warnings and errors index; common pitfalls; annotated
  bibliography; software comparison

---

## 3. Choices and trade-offs: how they appear everywhere

Same four levels as the sister sites:

1. **On every method page** — a *"Choosing this method"* block: assumptions, when it is the right choice, when it
   fails, what to use instead, and the key settings with recommended defaults.
2. **A "Compare" page per family** (marked **Compare** above) — a comparison table plus a side-by-side demo running
   all options on the *same simulated data*.
3. **Interactive decision guides** — short question flows ("Is every item seen by every participant?", "Is the
   outcome binary, a count, a rating or a time?", "How many groups at each level?") ending in a model formula,
   alternatives, and the caveats that apply.
4. **Simulation arenas** — the reusable demo component: one data-generating process, several analyses side by
   side, shared sliders for the factors that drive the trade-off (number of participants and items, trials per
   cell, ICC, random-slope variance, effect size, outcome distribution), and a Monte Carlo panel reporting
   Type I error, power, bias and coverage over repeated simulations.

---

## 4. Page template

Identical to the sister sites (see `src/content/topics/about/page-template.mdx`), with one addition:

1. **TL;DR** · 2. **Intuition** · 3. **Interactive demo** · 4. **The math** (collapsible) ·
5. **A classic result** (landmark study + simulated demo of its pattern + later critiques) ·
6. **Choosing this method** · 7. **Decisions you'll make** · 8. **Common pitfalls**, then
**What the warning means** (new: the warnings and errors this method produces, what each means, what to do) ·
9. **Code** (Python and R tabs: snippet + the code that simulates the demo's data; notebook where longer) · 10. **How to report it** ·
11. **Key references** (DOIs checked against Crossref) · 12. **Previous / next**

Compare pages use a shorter template: comparison table → simulation arena → decision guide → references.
Scenario pages use the template in section 2.10.

Candidate classic results: Clark (1973) for stimuli as a random factor; Efron & Morris (1975) for shrinkage;
Laird & Ware (1982) for the model; Baayen, Davidson & Bates (2008) for crossed random effects; Jaeger (2008) for
ANOVA on proportions; Judd, Westfall & Kenny (2012) and Westfall, Kenny & Judd (2014) for stimulus sampling and
power; Barr et al. (2013) vs Matuschek et al. (2017) for the random-effects structure; Aarts et al. (2014) and
Lazic (2010) for pseudoreplication in neuroscience; Luke (2017) for p-value methods; Lo & Andrews (2015) for RT
models; Yarkoni (2022) for generalizability.

---

## 5. Signature interactive demos

| Demo | What it teaches |
|---|---|
| **Pooling slider** | Move between no pooling and complete pooling; group estimates shrink according to their *n* and the between-group variance (a first version is on the page-template page) |
| **Pseudoreplication machine** | Null data, OLS on trials vs mixed model; the false-positive rate climbs with the ICC and the number of trials per participant |
| **Within/between splitter** | Simpson's-paradox data; group-mean centering separates the two effects |
| **Missing random slope** | Leave out a by-participant slope and watch Type I error inflate (Barr et al., made live) |
| **Random-structure arena** | Type I error and power of maximal, parsimonious, zero-correlation and intercept-only models across numbers of participants and items and slope variances |
| **p-value showdown** | Wald, LRT, Satterthwaite, Kenward–Roger and parametric bootstrap with 4–40 groups: actual vs nominal α |
| **Singular-fit explorer** | Shrink the true variance or the number of groups and watch the estimate collapse to zero; what that does and does not mean |
| **Contrast-coding playground** | Same data, different coding: what each coefficient and each "main effect" means |
| **Formula builder** | Describe the design with clicks (what is nested or crossed, what varies within what) and get lme4, glmmTMB and brms formulas with explanations |
| **Power surface** | Participants × items grid: a live simulation in a Web Worker, plus the full precomputed grid |
| **Link-function explorer** | Linear predictor → link scale → response scale; why conditional and marginal effects differ in GLMMs |
| **ANOVA-on-proportions trap** | Accuracy near ceiling: spurious interactions from ANOVA on percentages, none from the logistic GLMM |
| **RT distribution fitter** | The same RTs under normal, log-normal, Gamma and shifted log-normal models |
| **DHARMa gallery** | Misspecified models (wrong family, missing slope, overdispersion, zero-inflation) and their residual signatures |
| **Prior predictive sandbox** | Priors on standard deviations and correlations, and the data they imply |

---

## 6. Tech stack

- **Astro + MDX + React islands** — same code base as the sister sites
- **`src/lib/lmm/`: browser statistics in TypeScript**, unit-tested with vitest:
  - seeded random numbers (`random.ts`) and partial pooling with known variances (`pooling.ts`) — done;
  - **a small linear-mixed-model fitter**: the lme4 formulation (penalized least squares with the relative
    covariance factor Λθ, profiled REML/ML deviance optimized over θ with Nelder–Mead or BOBYQA), dense matrices,
    random intercepts, slopes and correlations, crossed and nested factors, up to a few thousand rows. Tested
    against fixtures produced by lme4 (`data/scripts/make_lmm_fixtures.R`) to agreed tolerances;
  - Satterthwaite degrees of freedom and parametric bootstrap on top of the fitter;
  - logistic and Poisson GLMMs by Laplace approximation (later);
  - **Monte Carlo in Web Workers**, so demos can run a few hundred simulate-and-fit replications without freezing
    the page.
- **Precomputed grids** for heavy simulations (thousands of replications per setting: random-structure arena,
  p-value showdown, power surfaces) generated in R by `data/scripts/*.R` (packages in `data/r-packages.txt`),
  written as compact JSON to `public/data/` in CI and looked up by the browser.
- **KaTeX** for math; custom SVG plots shared with the sister sites (`src/components/demos/ui.tsx`).
- **Optional, later: webR** (R compiled to WebAssembly, which can run lme4) for "run this code" cells, loaded
  only on demand because of its download size.
- **GitHub Pages** deployment via GitHub Actions.

### Repo layout

```
src/content/topics/  # one MDX file per topic, organized by section
src/components/      # demos, simulation arenas, decision guides, glossary cards, workflow map
src/data/            # structure.ts (navigation), glossary, references, learning paths, sister-site links
src/lib/lmm/         # browser statistics: RNG, pooling, mixed-model fitter, Monte Carlo workers
notebooks/           # R notebooks linked from pages
data/scripts/        # R scripts for fixtures and precomputed grids; DOI checker (Python)
public/data/         # generated data files (not committed)
```

---

## 7. Build order

1. **Skeleton** — workflow map, structure, page template, navigation, deployment (adapted from the fMRI site). *Done.*
2. **The core engine + one complete example** — the TypeScript LMM fitter (with lme4 fixtures and tests; *done*:
   `src/lib/lmm/`, 11 lme4 fixtures, Satterthwaite t and F tests and LRTs matching lmerTest), the
   Monte Carlo worker and the simulation-arena component (*done*: `montecarlo.ts`, `mcClient.ts`,
   `SimulationArena.tsx`; long runs quoted in the text live in `data/sims/`, `npm run sims`), then **"Random slopes"**
   and **"Compare: random-effects structures"** as complete pages (*done*). This locks in the method-page and compare-page templates and the code that
   most later demos reuse.
3. Foundations: pooling, shrinkage, pseudoreplication, within/between effects, variance components (*done*: 12 pages)
4. Design & specification: nested vs crossed, stimuli as random, coding, centering, formula syntax (*done*: 9 design
   pages and 14 specification pages)
5. Fitting and inference: ML/REML, convergence, singular fits (*done*: 8 pages), p-value methods (with the
   showdown), emmeans, effect sizes (*done*: 12 inference pages, with Kenward–Roger in the browser)
6. Diagnostics (*done*: 7 pages) and Simulate & plan (power surface), plus the first scenarios: RT with participants and items,
   accuracy, repeated ratings
7. Beyond the Gaussian (GLMM engine by Laplace), then Bayesian mixed models
8. Remaining scenarios, formula builder, decision guide, comparison matrix, warnings index, glossary, polish
