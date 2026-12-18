# Mixed Models Encyclopedia

An interactive website on linear and generalized mixed-effects models, from the structure of the data to
reporting, with a focus on **the choices and trade-offs between modelling options**, on **simulation** as the way
to understand them, and on **practical advice** for common designs. Aimed at graduate students and researchers in
psychology, neuroscience and the life sciences; code examples are in Python (pymer4, which runs lme4, and bambi)
with the equivalent R code in a second tab.

Sister site of the [EEG Encyclopedia](https://github.com/mpcoll/eeg_encyclopedia) and the
[fMRI Encyclopedia](https://github.com/mpcoll/fmri_encyclopedia), built on the same template.

**Site:** https://mpcoll.github.io/lmm_encyclopedia/

**Status:** skeleton online, content in progress. See [PLAN.md](PLAN.md) for the full structure and roadmap, and
[CONTRIBUTING.md](CONTRIBUTING.md) to run the site locally or write a page.

## Disclaimer

The Mixed Models Encyclopedia is an educational resource, not an authoritative source. Always check its
suggestions against the scientific literature and your software's documentation before relying on them.
Code examples are written and checked with the package versions given in `src/data/versions.ts`; functions
and defaults change between versions, so check that they have not changed in yours before using them.

## License

- Code: [MIT](LICENSE)
- Written content: [CC BY 4.0](LICENSE-CONTENT)
