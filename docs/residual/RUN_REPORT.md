# Can a local depth correction make SD-JEPA more reliable?

**It fixed one extreme depth error. It still missed the project coverage target.** This is a post hoc development analysis after the [locked geographic evaluation](../phase5/RUN_REPORT.md). We held the earlier evaluation fixed and used only the prior development corridors for this extension. Results describe 961 measured, supported sites in 341 projects.

## What changed

Instead of learning absolute bedrock depth directly, the network estimates a correction to a local IDW reference and a Student t scale. Its inputs include differences from the local reference, visible dispersion, SPT means, masks and relative positions. A common shift in measured depths moves the prediction equally until the zero bound intervenes. This removes a dependence on the depth range of training examples. The reference itself already captures much of the effect.

Four models crossed JEPA versus supervised warm-up with presence or absence of the learned displacement bias. All four retained spatial retrieval and IDW. The [development plan](PLAN.md) specifies the common masks, sampling, training schedule and prespecified primary variant. Five seed forecasts were averaged before computing each error. The seed-level RMSEs from the earlier corridor report use a different aggregation.

## Accuracy and reliability

| Forecast | RMSE all (m) | Two sides (m) | One side (m) | Sites covered | Projects covered | Width (m) | WIS (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual SD-JEPA | 6.850 | 5.438 | 9.406 | 85.8% | 73.6% | 14.43 | 2.670 |
| Residual supervised | 6.792 | 5.385 | 9.336 | 87.4% | 76.8% | 15.05 | 2.630 |
| Residual JEPA without distance bias | 6.838 | 5.402 | 9.428 | 85.4% | 73.3% | 14.01 | 2.678 |
| Residual supervised without distance bias | 6.797 | 5.390 | 9.343 | 87.9% | 78.3% | 15.20 | 2.629 |
| Original SD-JEPA | 8.822 | 5.348 | 13.991 | 87.6% | 78.9% | 14.65 | 3.078 |
| IDW | 6.915 | 5.473 | 9.520 | 92.9% | 87.1% | 18.10 | 2.720 |
| Selected kriging | 7.861 | 5.574 | 11.636 | 92.6% | 87.7% | 18.07 | 2.977 |
| Co-kriging | 7.857 | 5.569 | 11.634 | 92.5% | 87.4% | 18.16 | 2.979 |
| IDW on one side, original SD-JEPA on two | 6.846 | 5.348 | 9.520 | 90.8% | 83.0% | 15.97 | 2.679 |

Coverage and widths use nominal 90% intervals. A project counts as covered only if every paired site lies inside its interval. Weighted interval score (WIS) combines central absolute error and interval scores at 50%, 80% and 90%. Smaller scores reward narrow intervals and penalize misses. They do not imply calibrated project coverage.

* The residual SD-JEPA reduced MSE by 1.89% versus IDW. The 95% paired project interval was −6.54% to +9.81%. Against the matched supervised residual, the gain was −1.71% (−4.11% to +0.20%). WIS gain against this control was −1.52% (−2.32% to −0.69%). Intervals use 2,000 resamples conditional on fitted models and calibration factors. All comparisons here are exploratory.
* The original model's mean of 64.64 m on the deep project rose to 144.73 m against an observed 141.73 m. RMSE there fell from 77.147 to 4.213 m. All six new 90% ranges covered their observations. IDW alone gave 5.040 m RMSE. On the other 955 sites, RMSE **increased** from 6.397 to 6.863 m. The headline reduction of 39.72% in pooled MSE depends on this one project.
* One-sided project coverage was 69.8%, compared with 75.3% for two-sided support. IDW reached 80.2% and 90.2% respectively. For one-sided queries the residual model's 90% interval score was 44.72 m versus 40.20 m for IDW. Undercoverage remains substantial.
* Against IDW, two-sided MSE gain was +14.64% for nominal 100 m gaps and −6.00% for 200 m gaps. For actual bounding borehole separations of 300 to under 400 m and 400 to under 500 m, gains were +7.04% and −7.15%. Neither met the corresponding 68.70% and 33.59% validation references. Those are descriptive spacing comparisons, with no safety interpretation.

## Calibration and reproducibility

We split validation by whole projects within support type. Checkpoint selection used 122 queries. Calibration used 100 queries in 40 projects, 10 one-sided and 30 two-sided. We applied the same split to all interval comparisons here. Earlier baseline tuning used the full validation sample. The earlier fallback experiment in Section 6.1 of the manuscript also calibrated on the full sample, explaining the change in its coverage. These estimates do not provide a distribution-free guarantee under geographic shift.

Run `residual-adc31822573643` used one L40S for 20 fits in a 44.80 second function. All 40 remote tests passed at scoring, including depth equivariance, likelihood and calibration checks. A separate worker verified 19 files. Modal reported $0.03332955 for the four stopped apps. See the [execution record](../phase5/REPRODUCE.md) for revisions, input hashes and commands.

The present method estimates marginal depth ranges. Spatially coherent alternative profiles and predictions after revealing another borehole are open research questions. A [next experiment](NEXT.md) describes how to test that hypothesis without recycling the previous holdout.
