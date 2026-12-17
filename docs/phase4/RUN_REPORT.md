# SD-JEPA · Virtual corridor results

## What the corridor test showed

**SD-JEPA had a bedrock-depth RMSE of 5.401 m across 678 two-sided queries in 235 projects.** Inverse distance weighting (IDW) scored 5.473 m, validation-selected kriging 5.574 m and co-kriging 5.569 m. Supervised spatial attention scored 5.367 m. The paired intervals for the pooled comparisons included zero. The data do not establish that pretraining improves this task.

![Paired relative reductions in mean squared error when both sides have measured bedrock](../../paper/corridor/skill.png)

| Method | RMSE (m) | MAE (m) | MSE gain for SD-JEPA | 95% project interval |
|---|---:|---:|---:|---:|
| SD-JEPA | 5.401 | 3.767 | — | — |
| Supervised spatial | 5.367 | 3.835 | −1.25% | −7.81% to +4.88% |
| Supervised without explicit distance | 5.339 | 3.824 | −2.30% | −16.84% to +12.19% |
| JEPA without explicit distance | 5.414 | 3.823 | +0.50% | −7.57% to +10.51% |
| Bedrock-only SD-JEPA | 5.605 | 3.767 | +7.15% | −3.83% to +14.14% |
| IDW | 5.473 | 3.753 | +2.62% | −10.13% to +17.01% |
| Ordinary kriging | 5.462 | 3.806 | +2.22% | −11.68% to +16.19% |
| Anisotropic kriging | 5.492 | 3.731 | +3.29% | −5.69% to +13.92% |
| Simple kriging, selected on validation | 5.574 | 3.782 | +6.11% | −8.04% to +14.54% |
| Co-kriging | 5.569 | 3.774 | +5.95% | −8.46% to +14.33% |

Lower error is better. Positive gain indicates a lower mean squared error (MSE) for full SD-JEPA relative to that row. The root mean squared error (RMSE) and mean absolute error (MAE) summarize seed-level losses averaged within query. All neural methods use spatially selected support, including those without explicit distance features. The workbook includes all eight neural variants, the three univariate kriging families, IDW, co-kriging and the validation-selected family.

## Where performance changed

![Measured bedrock error for 100 m and 200 m intervals with support on one or both sides](../../paper/corridor/gaps.png)

| Measured support | Sites | Projects | SD-JEPA | IDW | Selected kriging | Co-kriging | Supervised spatial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both sides, 100 m | 287 | 125 | 4.634 | 4.993 | 4.678 | 4.673 | 4.702 |
| Both sides, 200 m | 391 | 110 | 5.900 | 5.799 | 6.149 | 6.143 | 5.807 |
| One side, 100 m | 97 | 49 | 20.487 | 8.152 | 15.390 | 15.390 | 19.169 |
| One side, 200 m | 186 | 57 | 9.124 | 10.160 | 9.083 | 9.077 | 9.327 |
| One side, pooled | 283 | 106 | 14.091 | 9.520 | 11.636 | 11.634 | 13.532 |
| All paired sites | 961 | 341 | 8.891 | 6.915 | 7.861 | 7.857 | 8.617 |

All errors in this table are RMSE in metres. In the two-sided 100 m subgroup, SD-JEPA reduced MSE by 13.87% relative to IDW (95% interval 1.52% to 26.09%). At 200 m the estimate reversed to −3.51% (−18.24% to 16.97%). These exploratory comparisons involve different projects and have no multiplicity adjustment. They do not show a causal effect of gap length.

**Failure case.** For one-sided 100 m gaps, the mean signed error was −5.730 m for SD-JEPA. A [post hoc influence check](DIAGNOSTIC.md) found that one project contributed 89.0% of SD-JEPA’s squared error in this subgroup. Omitting each project in turn gave RMSEs between 7.012 and 21.141 m. Only one of the 49 omissions made SD-JEPA outperform IDW in that group. All primary results retain every project. The check identifies sensitivity to the sampled projects. It does not establish that the underlying measurements are erroneous.

**Decision.** Retain IDW as a benchmark for extrapolation and keep the supervised controls. Audit the influential project’s source records, censoring and support geometry before any new model development. Plan an independent comparison before making reliability claims about tunnels. The prospective reserve remains sealed.

## How we tested it

We used the [frozen design](PLAN.md) and the [Phase 3](../phase3/RUN_REPORT.md) virtual lines. After intersecting with the development cohort and separating projected centers by at least 800 m, we obtained 567 nonoverlapping windows. Each project contributed one 100 m or 200 m interval. We used 113 projects for validation and 454 for development testing.

In a 50 m half-width corridor we removed all properties from the interval and a further 25 m on either side. Only the fixed flank boreholes within another 250 m were visible. We excluded all 679 line projects and a 650 m area around each selected center from training. A total of 93,621 sites in 7,812 other projects supplied training statistics and 47,550 training examples.

Of 1,397 query sites, 1,040 had observed bedrock and 79 of these lacked measured support. This left 961 paired sites. In the 100 m and 200 m two-sided groups, median bounding spans were respectively 222.3 and 327.0 m along the line, and 225.8 and 330.8 m in the plane. Observed depths may exclude boreholes that ended before reaching rock. These alignments were derived from coordinates. No actual tunnel data or final independent test entered this study.

The multivariate models used observed bedrock and available SPT averages to five depths. We trained eight variants for five seeds with identical draws and matched update counts. Direct supervised labels and JEPA teacher targets play different roles. The validation set selected checkpoints and geostatistical hyperparameters. We used 2,000 paired project resamples and a second analysis by 10 km grid cell. Intervals describe variability conditional on the trained models.

## Execution and verification

Run **gap-825398321fa54b** completed on 17 December 2026 UTC in Modal workspace qwen35-9b/main. One L40S completed 40 fits in a 61.89 second function. An initial missing import was corrected before preparation. The final remote suite passed 26 tests. A fresh CPU container verified 30 files against five manifests. Two supplemental diagnostic files were verified separately.

All eight apps stopped. Modal attributed **$0.04414225** in compute usage to the experiment against a $5 cap. Separate storage and credits are excluded. The private Volume retains checkpoints, observations, masks, outputs and run records. See the [execution record](REPRODUCE.md) for commands, app IDs and hashes.

The publication target is an arXiv preprint. The four-page LaTeX draft covers the methods and results of this stage. A final manuscript, independent validation, authorship and submission approval remain outstanding.
