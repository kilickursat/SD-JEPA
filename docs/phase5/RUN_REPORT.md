# Locked geographic results, profile experiments and source review

## Outcome

**The geographic holdout did not establish an advantage for SD-JEPA.** On 1,175 observed, commonly supported sites in 410 projects, the validation-selected kriging forecast had the lowest RMSE. The paired project intervals for both primary comparisons included zero. The geographic analysis excludes all projects assigned to the virtual corridor transfer check.

| Geographic forecast | RMSE (m) | MAE (m) | SD-JEPA MSE gain | 97.5% project interval |
|---|---:|---:|---:|---:|
| SD-JEPA | 8.687 | 5.816 | — | — |
| IDW | 8.364 | 5.758 | −7.88% | −31.90% to +7.99% |
| Selected kriging | 8.275 | 5.753 | −10.21% | −37.03% to +7.87% |
| Supervised spatial | 8.491 | 5.739 | −4.67% | −12.01% to +0.54% |

This same-source test used 2,535 previously excluded positions. Of 1,674 observed depths, 1,175 had eligible forecasts across all five model folds. We saved predictions before reading any held-out depths. Spatial resampling used 245 cells. The seven reserved corridor projects yielded 11 paired sites in three projects and only three two-sided sites in a single project. This subset is too small for a dependable corridor ranking. Refer to the [locked design](HOLDOUT.md) for the two distinct analyses.

## Distance between boreholes

We used actual horizontal distance between bounding boreholes in each two-sided development corridor. For adjacent 100 m validation bands, the reference gain is one minus shorter-band IDW MSE divided by longer-band IDW MSE. We require at least five projects per band and an increase in error. Observed gains below are for the five-seed SD-JEPA mean versus IDW in the separate development test.

| Bounding span | Validation projects | Test projects | Gain required | Gain observed |
|---|---:|---:|---:|---:|
| 300 to under 400 m | 15 | 68 | 68.70% | 2.19% |
| 400 to under 500 m | 10 | 33 | 33.59% | −8.60% |

Neither target was met. The other bands lacked a suitable shorter reference, sufficient project counts or a positive error increase. These thresholds describe this sample. They cannot determine a safe or economic drilling interval.

## Failure and uncertainty

The six problematic one-sided queries measured 137.25 to 145.54 m, above the 95.45 m training maximum. Five visible depths were 135.86 to 153.53 m. The model predicted 64.64 m on average, IDW 145.82 m and observed depths averaged 141.73 m. The layer and termination records agreed in all 11 holes, with no counted QC errors. Retain these observations.

Using IDW for one-sided queries and the SD-JEPA ensemble otherwise gave 6.846 m development RMSE across 961 sites versus 8.822 m for SD-JEPA alone. Nominal 90% bands for this post hoc rule covered 94.1% of sites and all measured queries in 89.1% of projects. On the 11 paired reserve corridor sites, the rule scored 7.776 m versus 6.095 m for SD-JEPA. No independent improvement was demonstrated.

## Depth profiles

Across 4,716 full-penetration tests, SD-JEPA scored 10.284 blows RMSE, supervised spatial 10.260 and ordinary kriging 11.216. Across 16,962 layer observations, macro-F1 was 0.454 for SD-JEPA versus 0.487 for indicator kriging. SD-JEPA had lower Brier loss, 0.615 versus 0.701. See the [development protocol](PLAN.md) for exclusions. These comparisons use development projects.

## Execution

One L40S trained 40 profile models in a 146.80 second function. The first reporting attempt failed on missing bounding distances in one-sided cases. The corrected report restricted distance calculations to two-sided cases. All 35 remote pre-evaluation tests passed. A separate worker verified 48 files across seven manifests. Nine apps stopped. Modal reported $0.10588835 for these stages before the later residual-model extension. The former reserve is now used. Future revisions require a fresh test set.

Run `study-2bd99dca4ea241` is in the private Volume `sd-jepa-geodata-ai-data`. Run `python run_study.py audit` for a new authorized experiment. The stage order is audit, develop, check, fit, review, freeze, evaluate and verify. Each later command takes `--run`, `--previous` and `--digest` using the previous receipt. Keep check and fit on the same revision and freeze and evaluate on the same revision. Do not repeat this evaluation as a new independent test.
