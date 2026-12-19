# SD-JEPA v2 — pre-registered protocol

Status: **draft for freeze**. Written on 18 December 2026, before any v2 data access. The fresh test
pool defined in §2.2 has never been loaded by any previous stage of this repository (see the
inventory in §2.3). This protocol, the code revision, all hyperparameters, checkpoints and the test
manifest hash are frozen in stage `freeze` before stage `test` reads a single test log. The test is
evaluated once. Deviations after freezing are reported as deviations.

## 1. Question

Geologists predict the ground between two boreholes by correlating layers and interpolating
contacts. We ask whether a spatial distance-conditioned joint-embedding predictive architecture
(SD-JEPA), trained on hundreds of thousands of public borehole logs, predicts the **complete log at
an unobserved location between boreholes** — material class every 0.5 m, depth to rock with
right-censoring, and SPT-N where tested — more accurately and with better-calibrated uncertainty
than (i) a rule-based layer-correlation interpolation that mimics geological practice, (ii)
geostatistics (indicator kriging with fitted variograms, ordinary kriging) and (iii) distance
weighting; and whether the JEPA objective itself, rather than the architecture, accounts for any
gain.

Hypotheses (confirmatory, on the fresh test pool):

* **H1** SD-JEPA has a lower project-mean multiclass Brier score of the material profile than the
  conventional method selected on validation.
* **H2** SD-JEPA has a lower project-mean multiclass Brier score than the identically configured
  network trained without JEPA pretraining (matched data, batches, steps and tuning budget).

Exploratory: H3 explicit horizontal distance conditioning (vs none), stratified by spacing;
spacing curves (error vs distance to the nearest visible borehole); depth to rock; SPT-N;
calibration; extrapolation (one-sided) queries. A negative or mixed result is a valid outcome and
will be reported with the same prominence.

## 2. Data

### 2.1 Source and fields

KoreaGeoTechDB v1.0 (Zenodo 10.5281/zenodo.19777659; Choi et al., Scientific Data 13:1800, 2026),
the checksum-verified copy on Volume `sd-jepa-geodata-ai-data` (`/sdjepa/sources/19777659/raw`,
SHA-256 pinned in `configs/schema.json`). Fields used: Site `STID, PJID, LONK, LATK (EPSG:5186),
STRE, LREC, SREC, VREC, BBOT`; Layer `STID, LTOP, LBOT, LTYP`; SPT `STID, DEPTH, N, PEN, SRE`.
`LTYP` codes (source definition): F fill, AS alluvial soil, CS colluvial soil, WS weathered soil,
WR weathered rock, SR soft rock, MR medium rock, HR hard rock, OT others. Elevation (`ELES`),
groundwater (`GWLV`), USCS, descriptions and terrain/geology attributes are **not** model inputs
(elevation is unreliable in the test pool by construction, §2.2). Depth is metres below the collar.

Common quality rules (source paper rules): `LREC = 0` (layers present, no M/N/I/D layer error);
`SREC` and `VREC` zero or table absent; known project; coordinates inside 124–132°E, 32–40°N after
transformation; analysis CRS EPSG:5179. Complete groups of exactly coincident collars are removed.

### 2.2 Cohorts

* **Development cohort D**: sites passing the common rules with `STRE` exactly `O` or `C`. All
  previous SD-JEPA stages drew exclusively from this set; all of it is now development data.
* **Fresh test pool T**: projects none of whose raw sites has `STRE` exactly `O` or `C`. Their
  sites pass the common rules and carry `G` (unreliable groundwater depth) and/or `E` (unreliable
  elevation) codes without `W`. The source authors retain such sites as usable; neither code
  concerns coordinates or layer logs. Sites within 5 m of any D site are dropped (possible
  re-registrations). A project needs ≥ 3 remaining sites. T is project-disjoint from D by
  construction. It is not spatially disjoint: D boreholes may lie nearby and may be used as context,
  as in real practice. Results are stratified by distance to the nearest D borehole.

The cohort stage reads only identifiers, codes, coordinates and layer-row presence for T. T layer and
SPT values and `BBOT` are first read in stage `test`.

### 2.3 Inventory of consumed data

Pilot validation/test blocks, all Phase 3 folds, Phase 4 corridor windows, the Phase 5 geographic
reserve and the residual/world calibration and diagnostic halves are subsets of D. The Norwegian
NADAG rectangle (10.4–11.25°E, 59.70–60.15°N) is not used in v2. None of these can serve as an
independent test; they are training/validation data now.

### 2.4 Log representation

Depth grid: 80 bins of 0.5 m from 0 to 40 m (bin centres 0.25…39.75 m). A bin is observed if its
centre lies above the deepest layer bottom. Class of an observed bin: `LTYP` of the layer with
`LTOP ≤ centre < LBOT`. Depth to rock: top of the first SR/MR/HR layer; if none, right-censored at
the deepest layer bottom. Agreement with the source field `BRDPG` is reported for D. SPT in a bin:
the first test with depth in the bin; normal (`SRE` = O, PEN = 30 cm, 0 < N < 50) is exact,
refusal (N = 50 with PEN < 30 cm, or `PR` with N ≥ 50) is right-censored at 50; push and
irregular tests are ignored.

## 3. Prediction task

For a query borehole the method sees only the context set: up to K = 16 nearest *visible* boreholes
within 1,000 m, excluding the query and boreholes within 1 m of it. Visible boreholes are, for a
development query, the training-split D sites plus the other sites of its own project, and for a
test query, all D sites plus the other sites of its own project. Context logs are complete; the
query log is hidden. Every method receives exactly the same context set.

Query selection is label-blind (coordinates only). For each evaluation project, fit the principal
axis of its collars. A query is **bracketed** (interpolation, primary) if visible holes of its own
project lie on both sides along the axis within 300 m Euclidean distance, otherwise **one-sided**.
At most 8 queries per project are taken by evenly spaced ranks along the axis; each is predicted
leave-one-out.

**Spacing stress test** (exploratory): each query is predicted again after removing all visible
holes within r = 50, 100 and 200 m (r = 0 is the primary setting). Realised nearest-context
distance is recorded and used for stratification.

## 4. Methods

All methods output, per query: class probabilities for 80 bins, a predictive distribution for depth
to rock, and an SPT-N prediction per bin.

Conventional (CPU, numpy):

1. **Depth prior** — training class frequency per depth bin (no spatial information).
2. **Nearest neighbour** — the closest context hole that observes the bin.
3. **IDW indicators** — inverse-distance weights over holes observing the bin; power and maximum
   neighbour count tuned on validation Brier.
4. **Indicator kriging** — ordinary kriging of each class indicator per bin with class- and
   depth-band-specific exponential variograms (nugget, sill, range) fitted by weighted least squares
   to training-only experimental variograms; negative weights' effects clipped, probabilities
   renormalised.
5. **Layer-correlation interpolation (GC)** — an algorithmic proxy for manual correlation: take the
   nearest context hole on each side of the query along its project axis (otherwise the two
   nearest), align their layer sequences by dynamic programming, interpolate matched contact depths
   linearly by horizontal distance, taper unmatched layers to zero thickness, and mix the resulting
   profile with IDW indicators (mixing weight tuned on validation).
6. Depth to rock: IDW and ordinary kriging (fitted variogram) on observed context rock depths; SPT:
   IDW of log(1+N) per bin.

Learned (GPU):

* **SD-JEPA** — a shared column encoder turns each borehole into 80 depth tokens (class, observed
  flag, SPT value and flags, depth embedding; two transformer layers). The query starts as depth
  embeddings only. Three predictor layers alternate cross-attention from query bins to all context
  bins and self-attention along the query column. Cross-attention logits add a learned per-head
  bias of horizontal offset, horizontal distance and depth offset. JEPA pretraining regresses the
  predictor output, through a projection, onto layer-normalised depth tokens of the hidden query
  borehole produced by an exponential-moving-average copy of the column encoder (stop-gradient).
  Supervised heads: class logits per bin (cross-entropy), depth to rock as a discrete hazard over
  bins (censored likelihood), SPT log(1+N) as Gaussian with censoring at 50. Schedule: JEPA-only
  pretraining for the first 30% of steps (EMA momentum 0.996 → 1, plus a variance hinge on the
  online column tokens against representational collapse, weight 0.1), then supervised
  fine-tuning of the whole network with the JEPA loss kept as an auxiliary term (weight 0.5).
* **Supervised control** — identical network, initialisation, batches and total steps, trained
  only with the supervised losses.
* **No-distance variants** of both (bias without horizontal offset/distance; depth offset kept;
  nearest-neighbour retrieval kept) — 2×2 ablation.

Training episodes reproduce the test geometry: queries from training projects, context from all
other visible training holes, random thinning radius r ∈ {0, 25, 50, 100, 200, 400} m per
episode. Each variant gets the same tuning budget (learning rate ∈ {3·10⁻⁴, 10⁻³}, seed 0, selected
on validation loss), then three seeds. The primary neural forecast is the mean of the three seeds'
probabilities.

Post-hoc calibration, identical for every method: a temperature on log-probabilities (ε = 10⁻⁴
floor), fitted on the calibration split. Depth-to-rock 90% intervals: split-conformal on the
calibration split, per method.

## 5. Development splits

D projects are randomly split (seeded) into train 84%, validation 8%, calibration 4% and
development-test 4%. Validation selects hyperparameters, checkpoints, the conventional comparator for
H1 and baseline tuning; calibration fits temperatures and conformal factors; development-test is an
exploratory report produced before the freeze. Normalisation and variograms use training projects
only.

## 6. Endpoints and statistics

Per query: multiclass Brier score averaged over observed bins (0–40 m); per project: mean over its
bracketed queries; endpoint: mean over projects (projects weighted equally). Skill of A against B:
`1 − Brier_A / Brier_B`. Inference: 2,000 paired bootstrap resamples of test projects;
Bonferroni-adjusted two-sided 97.5% percentile intervals for H1 and H2. A hypothesis is supported if
the lower limit exceeds 0. Non-significance is not equivalence. Seed sensitivity: the same bootstrap
with seeds resampled within each draw.

Secondary (descriptive, 95% intervals unadjusted): log score, accuracy and macro-F1 (9 classes and
4 groups: fill / soil AS+CS+WS / weathered rock / rock SR+MR+HR, OT kept separate), expected
calibration error, contact F1 (class change matched within ±1 m), depth-to-rock MAE/RMSE on
observed values, 90% interval coverage and width, SPT-N RMSE of log(1+N) on
exact tests; all by spacing (realised nearest-context distance bins 0–25, 25–50, 50–100, 100–200,
>200 m), thinning radius, support (bracketed/one-sided) and distance to nearest D hole.

## 7. Gates and execution

All real computation runs on Modal (workspace `qwen35-9b`, environment `main`) under the USD 10 cap
in `docs/BUDGET.md`. Stages, each sealed with a SHA-256 manifest and recorded in
`docs/v2/ledger.jsonl`:

`preflight` (tests, CPU) → `cohort` (D logs, label-blind T manifest) → `prepare` (tensors,
neighbours, splits, queries) → `baselines` (variograms, tuning, dev predictions) → `train` (L4 GPU,
per-epoch checkpoints) → `develop` (dev metrics, comparator choice, calibration) → `freeze` →
`test` (one-time) → `report` (tables, figures, verification).

## 8. Limitations known in advance

Depth below the collar, not elevation; Korean practice and class definitions; boreholes cluster in
projects and urban areas; a single national database (any external transfer is future work); the
layer-correlation baseline is an algorithm, not a human interpreter; T is project-disjoint but not
geographically independent.

## 9. Amendments before freezing

Recorded on 18 December 2026, before any v2 stage read data:

1. JEPA schedule fixed as in §4 (30% JEPA-only pretraining, then supervised fine-tuning with a
   0.5-weighted JEPA auxiliary; variance hinge 0.1). The supervised control trains on the same
   batches for the same total number of steps.
2. Censored CRPS for depth to rock dropped; depth to rock is scored on the value capped at 40 m
   where that capped value is known (rock found, or log reaching 40 m without rock), with
   split-conformal 90% intervals.
3. Visibility at test time: all development sites are visible context (§3), which is the
   practical situation; during development only training-split sites and own-project sites are.
4. Training queries are all training-split boreholes, sampled with project weights proportional
   to min(n, 8)/n so that each project contributes like the ≤ 8 evaluation queries.
5. Compute is capped at USD 10 (docs/BUDGET.md). Measured on an L4 before training: 0.095 s per
   step at batch 64 (1.25 M parameters). Decision: 10,000 steps per run (640,000 episodes), which
   allows the full design of 4 variants × 2 learning rates at seed 0 plus seeds 1 and 2 for every
   variant at its selected learning rate (16 runs, about USD 4.3 expected).
6. Baseline tuning grid widened (validation data only, before any neural result was inspected):
   the first baseline stage (`baselines`, sealed, digest f7d14e2f…) selected values on the edge of
   the grid (prior mixing ε = 0.2 for nearest neighbour, IDW and indicator kriging; GC mixing
   α = 0.9). The grid was extended to ε ≤ 0.7, α ∈ {…, 0.95, 1.0} (α = 1 is pure IDW) and IDW
   power 0.5; the re-tuned stage `baselines-grid2` is the one used downstream. Both are kept.
7. Pre-freeze code review (19 December 2026, after training and before the `develop` stage was
   run, so no development result had been inspected): (a) the seed-sensitivity bootstrap of §6
   resamples the seeds of both neural models in H2 (SD-JEPA and the supervised control); in H1 the
   conventional comparator has no seeds; (b) depth-to-rock interval width is measured on the
   interval clipped to [0, 40] m, the range of the capped target (coverage is unchanged);
   (c) the test stage re-verifies the sealed manifests of every stage recorded in the freeze.
   Clarification of §3: each query stores its 64 nearest admissible candidates; the context at
   thinning radius r is the first 16 of those farther than r, so in dense areas a large r can
   leave fewer than 16 holes. The rule is identical for every method and for training.
