# SD-JEPA on KoreaGeoTechDB · L40S pilot

**Exploratory result, 17 December 2026 UTC.** SD-JEPA had the lowest bedrock-depth RMSE of the seven methods at all six radial thresholds. The estimated advantage over IDW was small, and every 95% block-bootstrap interval for that comparison included zero. At the preselected 100 m threshold, a simpler neural variant had lower RMSE than SD-JEPA for each of the five SPT averages. This pilot provides no clear evidence of general superiority.

**Decision.** Keep IDW and supervised spatial attention as reference methods. Before scaling up, test whether the modest bedrock advantage persists across independent geographic folds and seeds. An actual 100–200 m alignment study requires different sampling and a corridor holdout. Do not use these pilot labels to select the next model or as a locked test.

## Bedrock depth

At the 100 m radial exclusion threshold, 599 test sites had observed geological bedrock depth (BRDPG). Of these, 562 had at least four usable neighboring sites, and 558 had predictions from all methods. They spanned 306 test blocks. The median distance to the nearest context site with measured bedrock was **1,032 m**. The median count of such sites was 14. Only observed depths enter these errors. Boreholes ending without a bedrock encounter may be right-censored.

| Method | RMSE (m) | MAE (m) | Signed bias (m) | SD-JEPA MSE skill vs method, 95% interval |
|---|---:|---:|---:|---:|
| SD-JEPA | **6.637** | **4.891** | +0.059 | — |
| Supervised spatial | 6.691 | 5.138 | +1.060 | +1.6% [−5.1, +7.8] |
| IDW | 6.770 | 5.081 | +0.256 | +3.9% [−7.7, +14.2] |
| Anisotropic kriging | 6.891 | 5.131 | +0.398 | +7.2% [−6.1, +17.9] |
| Supervised without distance features | 6.903 | 5.177 | +0.588 | +7.6% [+2.3, +13.7] |
| JEPA without distance features | 7.007 | 5.344 | +1.275 | +10.3% [+3.9, +17.0] |
| Ordinary kriging | 7.033 | 5.228 | +0.367 | +10.9% [−1.4, +21.0] |

Bias is prediction minus observation. Skill is one minus the ratio of paired mean squared errors. The descriptive percentile intervals use 500 paired resamples of test blocks with no multiple-testing adjustment. They do not include seed-to-seed variability. SD-JEPA's symmetric validation-residual interval at nominal 90% covered 91.9% of paired test observations with width 23.19 m. This is a broad interval with no guarantee under spatial shift.

| Exclusion (m) | Paired sites | Nearest bedrock observation, median (m) | SD-JEPA RMSE (m) | IDW RMSE (m) | Ordinary kriging RMSE (m) | Anisotropic RMSE (m) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 558 | 1,029 | 6.633 | 6.769 | 7.034 | 6.889 |
| 25 | 558 | 1,029 | 6.633 | 6.769 | 7.034 | 6.889 |
| 50 | 558 | 1,029 | 6.633 | 6.769 | 7.034 | 6.889 |
| 100 | 558 | 1,032 | 6.637 | 6.770 | 7.033 | 6.891 |
| 200 | 558 | 1,038 | 6.660 | 6.789 | 7.053 | 6.908 |
| 500 | 557 | 1,075 | 6.852 | 6.915 | 7.193 | 7.073 |

**Where the ranking changes.** At 100 m, among 296 queries inside the convex hull of the shared bedrock support, IDW had 6.18 m RMSE versus SD-JEPA's 6.21 m. For 247 exterior or boundary queries, SD-JEPA had 6.90 m versus IDW's 7.11 m. For 15 queries with fewer than three bedrock neighbors, the errors were 9.70 and 10.94 m respectively. The last group is too small for a firm conclusion. The same sites recur across thresholds. Similar results at small radii do not constitute independent replications.

## Source-defined SPT averages

At the 100 m threshold, RMSE is in the units of the source's thickness-weighted N averages. Each row uses one common cohort across all methods. These are averages down to a depth. They are distinct from a blow count measured at that depth.

| Depth | Sites | SD-JEPA | JEPA no distance | Supervised spatial | Supervised no distance | IDW | Ordinary kriging | Anisotropic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 m | 845 | 103.67 | 101.31 | 101.94 | **100.50** | 109.52 | 108.88 | 108.97 |
| 5 m | 762 | 84.57 | 83.73 | 85.64 | **83.38** | 92.16 | 90.89 | 91.49 |
| 10 m | 532 | 78.00 | **76.38** | 79.13 | 77.35 | 85.33 | 84.47 | 85.57 |
| 15 m | 300 | 94.05 | **91.30** | 93.13 | 92.75 | 108.97 | 106.93 | 106.31 |
| 20 m | 142 | 88.87 | 87.65 | **86.21** | 87.41 | 98.95 | 98.50 | 99.98 |

The [audit](../DATASET_CARD.md) found source averages up to 1,500. All predictions were bounded below by zero and left uncapped above. High values can strongly influence squared errors. Excluding N10 queries carrying any push or refusal flag retained 514 sites. SD-JEPA RMSE was 78.51 versus 76.81 for JEPA without explicit distance and 85.64 for IDW. This sensitivity excludes flagged queries only. Context observations and training remain unchanged.

## Design and diagnostics

- The audited cohort contained 164,488 sites. Seed 42 assigned whole 2 km grid blocks before sampling 20,000 train, 1,000 validation and 1,000 exploratory test sites across 4,087, 440 and 453 blocks respectively. No cross-partition pair fell within 1 m. Normalization and every context used training sites only. Project membership could cross grid blocks.
- The shared search uses up to 24 neighbors within 5 km, requires at least four sites and enforces a minimum 1 m separation. The eligibility counts at 100 m were 19,334 train, 947 validation and 945 test. Overall, evaluation paired 18,507 validation and 18,828 test target-by-radius rows from 945 distinct test sites. These rows are correlated.
- The conventional grid used up to 1,200 sampled validation episodes. IDW selected power 1.5 and 24 neighbors for BRDPG. Ordinary kriging selected Matérn 3/2 with 2,000 m scale and a 0.5 nugget ratio. Anisotropic exponential kriging selected 2,000 m, 0.3, ratio 2 and 135°. Several optima are grid boundaries. Univariate baselines use only the requested property within the shared context. Neural methods can use additional properties. A multivariate baseline is needed to isolate the benefit of representation learning.
- Each neural variant used 2,000 updates of 128 draws, with the same sampled indices. JEPA variants pretrained for 800 updates. Controls used supervised warm-up for those updates. All reset AdamW, ran 1,200 supervised updates and selected an epoch by validation standardized MSE. Counts match, while label exposure and compute differ. No-distance variants still use spatial neighbor retrieval.
- No numerical failures or dispersion warnings occurred. SD-JEPA's pretraining loss rose from 0.130 to 0.795 as teacher dispersion increased from 0.368 to 1.117. Its predictor effective rank fell from 10.04 to 4.74 during pretraining, then recovered to 8.88 at the end of supervision. Nonzero dispersion alone cannot rule out a concentration of information in few dimensions. Evaluate normalized latent losses and rank diagnostics on future development folds before claiming a pretraining benefit.

| Variant | Best supervised epoch | Standardized validation MSE | Final effective rank | Training routine elapsed (s) |
|---|---:|---:|---:|---:|
| SD-JEPA | 6 | 0.5611 | 8.88 | 26.39 |
| Supervised spatial | 10 | 0.5587 | 14.61 | 23.63 |
| JEPA without distance | 10 | 0.5595 | 8.57 | 23.32 |
| Supervised without distance | 10 | 0.5572 | 15.41 | 22.99 |

## Execution record

Workspace `qwen35-9b`, environment `main`, Volume `sd-jepa-geodata-ai-data`. Run directory `/sdjepa/runs/pilot-20261217-045145-f7de00c1/`. Training and original scoring used revision `9799572714515320173ecaa119985ac99543ddb8`. Source data [Zenodo 19777659](https://zenodo.org/records/19777659), Choi et al., CC BY 4.0. See [source manifest](../audit/manifest.json) and [methods](../../README.md).

[First app](https://modal.com/apps/qwen35-9b/main/ap-lKwvaBDo5OpBfezaWwP4aS) passed 11 CPU tests, completed preparation and conventional fitting in 92.42 s including tests, and ran one NVIDIA L40S invocation for 107.36 s including checkpoint commits. After evaluation wrote its core tables and figures, pandas grouping failed in supplemental summaries. [CPU recovery](https://modal.com/apps/qwen35-9b/main/ap-866cNOiO62nRupxrYiz5oT) on revision `80199c10b6f828527ee605751126e164f9f5c172` verified predictions against original outputs before completing summaries. No GPU rerun, tuning or change to saved scores occurred. A fresh container verified 71 files, including 12 SVGs. Both apps stopped.

```bash
python run_pilot.py --workspace qwen35-9b --environment main
# Historical recovery only. The completed run cannot be overwritten.
python run_pilot.py --workspace qwen35-9b --environment main --score-existing \
  pilot-20261217-045145-f7de00c1 39b7e7283da724d35a4d2f5d80a5d5d88bff6d254594720e6343930fd8ed6d04
modal billing report --for today -r h --show-resources --csv
```

The aggregate ZIP includes RMSE, MAE, signed bias, coverage, support distances, paired skill intervals, calibration, sensitivities, SVG figures, hyperparameters, training histories and versions. Individual observations, split assignments, checkpoints and row-level predictions remain in Modal.

- SHA-256 for `artifacts.json` is `429a735fb3c6176c2c988ee6d1b94dc876fa5eee00dff0055d1dac091722e9ae`.
- SHA-256 for `aggregate.zip` is `8069f89a1672fc219be581d954f94e2dd2714e1b046b6da6ae295972d856cce1`.

**Budget.** Modal reported $0.08463453 for the first app including $0.07296697 of L40S usage, and $0.00132164 for CPU recovery. Combined pilot app usage was **$0.08595617 of the approved $20** at review time, excluding earlier gates, future storage, credits and adjustments. Hourly rates were $1.99 per L40S, $0.04730 per CPU core and $0.008 per GiB of memory.
