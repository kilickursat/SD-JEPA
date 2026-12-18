# SD-JEPA on KoreaGeoTechDB · Phase 3 development results

## Bedrock depth across five folds

**SD-JEPA beat inverse distance weighting (IDW) and validation-selected kriging in all five folds.** At a 100 m exclusion radius, its root mean squared error (RMSE) was 8.102 m. Supervised spatial attention averaged 8.082 m. These results give no clear evidence that JEPA pretraining improved bedrock predictions.

![Bedrock depth error by fold and paired reductions in mean squared error at a 100 m exclusion radius](bedrock.png)

| Method | RMSE (m) | MAE (m) | Bias (m) | MSE gain | 95% interval |
|---|---:|---:|---:|---:|---:|
| **SD-JEPA** | **8.102** | **5.566** | +0.139 | — | — |
| Supervised spatial | 8.082 | 5.537 | +0.103 | −0.50% | −1.74% to +0.72% |
| Supervised, no distance | 8.096 | 5.573 | −0.045 | −0.16% | −2.83% to +2.04% |
| JEPA, no distance | 8.139 | 5.609 | −0.018 | +0.89% | −2.23% to +3.27% |
| IDW | 8.610 | 5.814 | +0.419 | +11.44% | +8.00% to +14.66% |
| Ordinary kriging | 8.483 | 5.779 | +0.518 | +8.77% | +5.08% to +12.43% |
| Anisotropic kriging | 8.476 | 5.761 | +0.502 | +8.63% | +4.92% to +12.14% |
| Selected kriging | 8.504 | 5.786 | +0.509 | +9.22% | +5.49% to +12.94% |

MSE gain measures the reduction in mean squared error achieved by SD-JEPA relative to each row. MAE is mean absolute error. Bias is prediction minus observation. Inner validation chose the kriging family for each target and fold. That choice can perform worse on held-out sites than either family overall.

**What 100 m means.** The radius excludes closer context. The median distance to the nearest borehole with measured bedrock was **1,065 m**. Of 72,508 sites with observed depth, 71,007 met the neighbor rule and 70,437 had predictions from every method. Boreholes ending before reaching rock may be censored.

## Where the advantage holds

### Bedrock depth by support geometry

At the 100 m radius, the largest reduction in squared error relative to IDW occurred where only one or two nearby boreholes had measured bedrock. This was also the smallest group and the one with the highest absolute error. All errors below are RMSE in metres.

| Support | Sites | SD-JEPA | IDW | Selected kriging | Supervised spatial |
|---|---:|---:|---:|---:|---:|
| Interior | 15,062 | 6.765 | 6.875 | 6.767 | 6.746 |
| Exterior or edge | 53,553 | 8.369 | 8.853 | 8.741 | 8.347 |
| Sparse | 1,822 | 10.052 | 13.083 | 13.098 | 10.065 |

Interior sites lie inside the convex hull of the neighboring sites with observed bedrock. Exterior and edge sites have at least three bedrock observations, all within a half-plane. Sparse sites have fewer than three. Every query has at least four context sites when all properties are considered.

The MSE gain over IDW was **40.97%** for sparse sites (95% interval 28.23% to 51.40%), **10.64%** for exterior or edge sites (6.77% to 13.77%) and **3.18%** for interior sites (−0.37% to 6.84%). Within the sparse group, the gain over supervised spatial attention was only 0.26% (−2.91% to 3.07%).

### Average SPT N by depth

These are errors in the source-defined average standard penetration test N value down to each depth. Each row uses its own paired cohort at the 100 m radial threshold. Deeper averages have fewer observations.

| Depth | Sites | SD-JEPA | IDW | Selected kriging | Supervised spatial |
|---|---:|---:|---:|---:|---:|
| 3 m | 104,581 | 141.778 | 146.597 | 147.120 | 141.805 |
| 5 m | 93,282 | 107.043 | 111.948 | 112.256 | 107.240 |
| 10 m | 66,002 | 85.972 | 96.298 | 93.710 | 86.173 |
| 15 m | 39,668 | 85.020 | 95.687 | 94.331 | 85.232 |
| 20 m | 19,460 | 83.418 | 91.940 | 91.217 | 83.422 |

SD-JEPA had slightly lower RMSE than supervised spatial attention at every depth. All five 95% intervals for that comparison included zero. Depth-specific testing, refusal handling and lithology classification remain open.

### What to test next

The networks can combine properties from the same context sites. IDW and kriging use a single property at a time. Add a multivariate baseline and a target-only neural control, then compare pretraining with supervised attention under matched compute and label budgets. Keep the future evaluation pool sealed.

## Virtual corridor feasibility

**At a 100 m gap, 6,417 of 12,422 candidate centers had nearby boreholes on both sides.** At 200 m, 5,210 did. This coordinate-only audit supports a virtual corridor experiment. It provides no measured prediction error along a tunnel.

![Support on both sides, on one side or on neither side of each virtual gap](corridors.png)

| Gap (m) | Both | One | Neither | Projects | Along axis (m) | Straight line (m) |
|---|---:|---:|---:|---:|---:|---:|
| 25 | 7,654 | 3,949 | 819 | 655 | 139.95 | 141.31 |
| 50 | 7,179 | 4,334 | 909 | 648 | 170.31 | 173.99 |
| 100 | 6,417 | 4,915 | 1,090 | 623 | 223.77 | 225.88 |
| 200 | 5,210 | 5,593 | 1,619 | 561 | 344.87 | 346.03 |
| 500 | 3,150 | 5,820 | 3,452 | 399 | 659.38 | 659.85 |

The project count covers two-sided windows only. Both distance columns give the median span between the closest bounding boreholes for two-sided windows. Each end of the gap has a 25 m buffer and a further 250 m search range.

**Selection.** Among 157,907 distinct positions from 9,615 projects, 4,104 projects had at least ten positions. A principal-axis filter retained 679 virtual lines with an axis spread ratio of at least four, a minimum span of 200 m and at least ten sites within 50 m of the axis.

**Next step.** Candidate windows overlap. Select nonoverlapping intervals and verify target coverage before fitting. Hold out entire intervals and buffers. Keep fixed support holes separate from queries, and report one-sided extrapolation separately from two-sided interpolation.

## Design and run record

### Geographic development split

The [KoreaGeoTechDB v1.0](https://doi.org/10.5281/zenodo.19777659) audit yielded 164,488 sites for the strict cohort. We excluded 893 former pilot validation and test blocks. We reserved half the eligible 2 km blocks without pilot samples, leaving **2,628 potential future sites in 770 projects and 670 blocks**. The reserve stayed out of training, tuning and scoring. Its projects and a 250 m buffer around candidate sites were excluded from development. The source-wide audit had already inspected the dataset.

After exclusions, 120,964 sites in 6,958 blocks entered five partitions. Each fold used one for testing, up to 1,000 sites from the next for validation and the remaining three for training. Test blocks were disjoint. Training sets overlapped, and a project could span development blocks. These results describe spatial cross-validation. Independent regional and hard-rock validation remain open.

### Training and comparison

Each query used 4 to 24 training sites within 5 km at radial thresholds of 0, 25, 50, 100, 200 or 500 m. A 1 m minimum applied even at zero. Inner validation selected conventional parameters by target and supervised checkpoints by standardized loss. The four variants tested JEPA pretraining and distance features, each switched on or off. Removing distance features retained spatial neighbor retrieval.

Five seeds (11, 29, 47, 71, 97) and five folds gave 100 fits. Each used 800 pretraining or supervised warm-up updates, then 1,200 supervised updates after an optimizer reset. Draws and update counts matched. Compute and label exposure could differ. At 100 m, pooled bedrock RMSE across separate SD-JEPA seeds ranged from 8.038 to 8.160 m.

**Uncertainty.** We averaged losses across seeds for each site. The paired bootstrap resampled 10 km cells 2,000 times, keeping all sites and seeds together within cells. The 100 m bedrock comparison covered 875 cells. Intervals are descriptive, conditional on the trained models, with no adjustment for multiple comparisons. Repeated radii share sites.

### Execution and files

Run **cv-10555800bb0e4e** finished on 17 December 2026 UTC in Modal workspace qwen35-9b, environment main. One L40S completed training in 266.03 seconds. All six apps stopped. Modal reported **$0.1749** in CPU, memory and GPU usage against the $20 cap. This figure excludes separate storage charges and credits.

A fresh container verified 80 files on the private Volume sd-jepa-geodata-ai-data. The results archive covers 2,360,151 paired target and radius records in aggregate, with fold and seed tables, tuning histories and editable figures. See docs/phase3/REPRODUCE.md in the source archive for commands, revisions, app IDs and checksums.
