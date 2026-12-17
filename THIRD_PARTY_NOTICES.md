# Source credits and reuse

The MIT [license](LICENSE) covers the project's code. Recordings, reports, source metadata, third-party models and data-derived tables retain their own terms. The README and [model summary](DATA_AND_MODELS.md) describe research proxies, not clinical measures.

## Signal sources

- [DOSE-I](https://zenodo.org/records/18483292) provides waking and propofol-sedation references. Review the dataset agreement before use. This repository distributes fitted parameters and selected aggregate results, not the participant recordings or interviews.
- The public sleep tables derive from [Deniz Kumral, Jessica Palmieri, Steffen Gais and Monika Schönauer (2024)](https://freidata.uni-freiburg.de/records/31mg4-mfq53), FreiData v1, DREAM set 19. [Study](https://doi.org/10.1016/j.isci.2025.113032). The [DREAM database](https://doi.org/10.26180/22133105.v9) is by William Wong, Thomas Andrillon, Nicolas Decat, Rubén Herzog, Valdas Noreika, Katja Valli, Jennifer Windt and Naotsugu Tsuchiya. [Article](https://doi.org/10.1038/s41467-025-61945-1).
- These sleep sources and their adapted tables require [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. Our modifications include selection, alignment, quality checks, stage weighting, model scoring and time integration. See [the data dictionary](Kumral_v2_README.md). Do not attempt re-identification.
- See `tphen_v2/DATA_CARD.md` in [the kit](TpMT_EEG_v2_reproduction.zip) for source versions, links and access conditions for all evaluation datasets. Public availability does not imply permission to redistribute source files.

## GSSC: AGPL-3.0, downloaded separately

**Greifswald Sleep Stage Classifier (GSSC), version 0.0.9**, copyright
University Clinic Greifswald, Germany, distributed under
[GNU Affero General Public License v3](https://github.com/jshanna100/gssc/blob/main/LICENSE).
[Official source](https://github.com/jshanna100/gssc) ·
[Pinned PyPI release](https://pypi.org/project/gssc/0.0.9/).

Citation: Hanna J, Flöel A (2023), *An accessible and versatile deep
learning-based sleep stage classifier*, Frontiers in Neuroinformatics 17,
1086634. [Article](https://doi.org/10.3389/fninf.2023.1086634).

GSSC source and model weights are not bundled. The stage labels used in this study were computed using GSSC. Other Python packages retain their respective licenses.

## Stage-weight source and LLM estimates

Stucky B (2025), *We Are the Sensors of Consciousness! A Review and Analysis
on How Awakenings During Sleep Influence Dream Recall*, Nature and Science
of Sleep 17, 709–729. [Article](https://doi.org/10.2147/NSS.S506461).
The stage weights are recall frequencies, not observed fractions of time spent dreaming. Screen-time targets summarize six language-model estimates, not annotations of physiological duration. No proprietary model or credentials are distributed.
