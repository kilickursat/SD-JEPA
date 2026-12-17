# Sources and interpretation

| Source | How it informs this paper | What remains to be demonstrated |
|---|---|---|
| [Choi et al.](https://doi.org/10.1038/s41597-026-07719-w) and [KoreaGeoTechDB v1.0](https://doi.org/10.5281/zenodo.19777659) | South Korean borehole records and quality screening | The constructed gaps are virtual. They do not identify surveyed tunnel alignments or deep hard-rock performance. |
| [Shepard](https://doi.org/10.1145/800186.810616), [Cressie](https://doi.org/10.1002/9781119115151) and [Journel](https://doi.org/10.1007/BF01031292) | Distance weighting, covariance models and spatial indicator estimation | The validation grids and handling of the nine material codes are choices in this study. |
| [I-JEPA](https://arxiv.org/abs/2301.08243) | Predict representations of masked input from visible context | Whether that objective benefits sparse subsurface profiles requires comparison with supervised learning. |
| [AnySat](https://arxiv.org/abs/2412.14123) | Extends joint embedding prediction to heterogeneous Earth observation inputs | Benefits with remote sensing do not determine accuracy at boreholes. |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | Learning representations for prediction and planning in video | A static correction at one spatial query has no demonstrated ability to generate a coherent subsurface section or plan drilling. |
| [Roberts et al.](https://doi.org/10.1111/ecog.02881) | Evaluation with spatial dependence | The 250 m buffer and 10 km sensitivity cells cannot exclude all cross-project dependence. |
| [Bracher et al.](https://doi.org/10.1371/journal.pcbi.1008618) | Scoring intervals at multiple nominal levels | In this study WIS is descriptive. Central forecasts are ensemble means, and coverage is targeted jointly within projects. |

## Tables and figures

The complete archive has a source folder and a results folder. The table generator is in the source folder at `paper/preprint_tables.py`. Paths below are relative to results.

| Item | Verified aggregate files |
|---|---|
| Table 1 | `study/evaluate/regional.csv` |
| Table 2 | `study/review2/distance_targets.csv` and `study/review2/spacing.csv` |
| Table 3 | `study/review2/profiles.csv` and `study/review2/contacts.csv` |
| Table 4 | `residual/results/comparison.csv` and `residual/results/intervals.csv` |
| Figure 1 | `phase4/results/gaps.png` and editable SVG |
| Figure 2 | `residual/results/uncertainty.png` and editable SVG |
| Deep case | `study/audit/manifest.json` and `residual/results/sensitivity.csv` |
| Original development geography | `phase3/results/pooled.csv` and `phase3/results/by_fold.csv` |

| Joint model item | Verified source in the results directory |
|---|---|
| Tables 5–6 and Figure 6 | world/score/performance.csv, separate dev and external cohorts |
| Figures 3–5 and 8 | world/graphics, generated from the sealed geometry and frozen forecast arrays |
| Figure 7 | world/score/performance.csv and world/score/distance.csv |
| WIS gains and seed sensitivity | world/score/paired.csv, changes.csv and seeds.csv |
| Material accuracy | world/score/materials.csv |
| Figures 9–11 | PyVista folder at the package root, tagged KR-01, NO-01, KR-03 and fence. See terrain-audit.json for source digests. |

The [reference audit](CITATION_AUDIT.md) distinguishes external sources from the calculations in this paper.
