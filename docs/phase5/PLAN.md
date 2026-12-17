# Source audit and model extensions

## Source review

Check every component against the stage manifests. Locate the Phase 4 project with the greatest sum of squared SD-JEPA error in the one-sided 100 m subgroup. Verify the first SR, MR or HR top against BRDPG and the deepest layer against termination, and inspect support, censoring, signed bias, training ranges and QC flags. Do not delete any observation. Report aggregate evidence only. This diagnostic was motivated by development results.

Audit only coordinates of the prospective reserve for corridor eligibility. Apply the original line criteria and one random length per project, with 800 m separation between projected centers. Do not request target availability, inspect values or change the geometry criteria to improve coverage. Save project and split hashes before any evaluation.

## Bedrock and uncertainty

Report the original SD-JEPA and geostatistical controls as fixed comparators. Add a transparent rule using validation-tuned IDW for one-sided queries and full SD-JEPA for two-sided queries. Report the rule separately as a post hoc development method. Use the mean of five predictions for a deployable neural point forecast and report that distinction from Phase 4 seed-level loss. Calibrate nominal 90% bands on validation projects using each project's maximum absolute residual and the finite-sample order statistic. Stratify by measured flank support. Report site and simultaneous project coverage, width and interval score alongside point RMSE. Use the same models for the independent evaluation without tuning on those observations. Avoid claims of guaranteed coverage under spatial shift.

## Depth and materials

Keep project assignments, intervals and masks fixed. Derive profile training examples on the same set of other projects without filtering on BRDPG. Use measured depth below ground. Retain interval tops, bottoms and raw LTYP, using one indicator per audited code for classification and kriging. At 0.5, 1.5, ... 19.5 m use the single valid layer containing the depth, left closed and right open. Omit ambiguous or unavailable intervals. Report class-level recall, macro-F1, Brier scores, depth bands, thin layers and a resolved contact diagnostic.

For SPT use recorded test depths in (0,20] m. Include only normal SRE O records with 30 cm penetration and 1–49 blows. Exclude partial penetration, zero-push, capped and flagged records. Run a separate sensitivity excluding PR-affected sites. Select the nearest qualifying observation within 0.5 m of the actual depth in each visible context borehole. Never use the query log as an input. Report coverage relative to observed eligible depths and how this conditioning limits generalization.

Use identical available neighbors per task. Tune IDW and ordinary kriging on validation only. Krige class indicators and project to valid probabilities. Neural models use the same inputs and measured depth. Report the supervised control alongside JEPA, with seed-level losses and training-only normalization. These profiles are development evidence. Preserve the independent bedrock test for the frozen evaluation.

## Distance-based benchmark

Before inspecting validation errors by spacing, fix horizontal Euclidean spans of the bounding boreholes in 100 m bands (the difference between 100 m and 200 m nominal gaps). Estimate IDW mean squared error on two-sided validation sites in each band. Compare to the immediately preceding 100 m band. When each band has at least five independent project identifiers and the error increases, use 1 minus the shorter-band MSE divided by the longer-band MSE as the reference reduction. Otherwise mark it unavailable. This measures the observed performance difference associated with closer spacing. It cannot establish how much drilling is economically justified. One-sided sites have no bounding pair. Report those separately by nearest measured distance. Do not infer engineering equivalence, payback or optimal spacing from these estimates.
