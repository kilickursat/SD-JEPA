# SD-JEPA v2 — run report

Redesign carried out on 18–19 December 2026 in the Modal workspace `qwen35-9b`, environment
`main`, app `sdjepa-v2`, volume `sd-jepa-geodata-ai-data` (run root `/vol/sdjepa/v2`, run id
`v2-20261218`). The protocol is `docs/v2/PROTOCOL.md`; every call, with its budget check, code
commit, package versions, upstream digests and returned summary, is in `docs/v2/ledger.jsonl`.
The preprint is `paper/v2/main.pdf` (sources in `paper/v2/`). It has not been submitted anywhere:
publication needs the author's explicit approval.

## What changed relative to the earlier work

* One question, two pre-registered hypotheses (H1: SD-JEPA vs the validation-selected
  conventional comparator; H2: SD-JEPA vs an identical supervised control), one primary endpoint
  (project-mean Brier score of the material profile on bracketed queries, no thinning).
* A fresh, project-disjoint test pool (KoreaGeoTechDB sites coded G/E without W, 960 projects)
  that no earlier stage had read, used once after a freeze.
* Stronger comparators: indicator kriging with fitted class- and depth-band variograms and an
  algorithmic layer-correlation interpolator (Needleman–Wunsch alignment of the two flanks),
  all tuned on validation data.
* Identical context sets (16 of the 64 nearest admissible candidates within 1 km) for every
  method, censored likelihoods for depth to rock and SPT refusals, temperature calibration and
  split-conformal intervals fitted on a separate calibration split.
* A 2×2 ablation (distance conditioning × JEPA objective), three seeds per variant, paired project
  bootstrap with seed-sensitivity resampling.

## Stages

Digests are the SHA-256 of each stage's sealed manifest (first eight hex digits here; full values
in the ledger).

| Stage | Commit | Purpose | Outcome |
|---|---|---|---|
| preflight | aebe5d7 | remote unit + synthetic end-to-end tests | passed |
| smoke_gpu | eeede18 | L4 timing of the network | 0.095 s/step at batch 64 |
| cohort | eeede18 | screening, development cohort D, test pool T (label-blind) | a02898a8 |
| prepare | 0b7a7fd | splits, binned logs, context candidates | 92976f86 |
| baselines | 8c9f664 | first tuning grid (kept; edge optima) | f7d14e2f |
| baselines-grid2 | f9726eb | widened grid, used downstream (Amendment 6) | a28b7720 |
| train (seed 0) | 8c9f664 | 4 variants × 2 learning rates | 8 runs, best step 10,000 |
| train (seeds 1–2) | fa3c839 | selected learning rate per variant | 8 runs, best step 10,000 |
| preflight | 98fb178…73623e5 | after the pre-freeze review (Amendment 7) | 22 passed |
| develop | 8545ab4 | validation selection, calibration, exploratory dev-test | 9281d4e4 |
| freeze | 5a896cc | protocol digest, settings, 12 checkpoint hashes, test manifest | c4cc32f2 |
| test | 5a896cc | single read and scoring of the test pool | fa34c206 |
| report / paper | several | tables, figures, PDF from sealed outputs only | no effect on results |

The test stage was run once. Later commits changed only reporting, figures and text.

## Results

Development (bracketed, r = 0, validation): layer correlation 0.478 was the best conventional
method and became the H1 comparator (tuned to 90% IDW indicators + 10% aligned flank column);
SD-JEPA 0.450, supervised control 0.447.

Test (3,220 bracketed queries, 878 projects, 877 with an observed cell):

| Hypothesis | Brier | Skill of SD-JEPA | 97.5% CI | Seeds resampled | Verdict |
|---|---|---:|---|---|---|
| H1: SD-JEPA vs layer correlation | 0.414 vs 0.448 | +7.63% | [+6.48, +8.77] | [+6.00, +8.26] | supported |
| H2: SD-JEPA vs supervised control | 0.4140 vs 0.4117 | −0.56% | [−1.01, −0.13] | [−1.10, +0.20] | not supported (sign negative) |

Exploratory findings reported in the paper:

* Removing distance from the attention bias costs about 19–20% skill for either objective.
* The advantage over layer correlation holds at thinning radii up to 200 m (7.4–8.1% bracketed,
  6.3–8.3% one-sided).
* SD-JEPA is better calibrated (ECE 0.005 vs 0.037).
* For depth to rock (MAE 3.72 m vs 3.14–3.16 m) and SPT blow counts (RMSE of log(1+N) 0.695 vs
  0.564), kriging and IDW remain better.

## Decisions and deviations

* Amendments 1–7 in `PROTOCOL.md` §9 were all made before the freeze. Amendment 6 (widened
  baseline grid) was made before any neural result was inspected. Amendment 7 (two-sided seed
  resampling in H2, interval width clipped to [0, 40] m, upstream re-verification at test) was
  made before `develop` was run.
* The training budget was fixed at 10,000 steps per run by the compute cap. All networks were
  still improving, so the absolute neural scores are likely conservative; this is stated as a
  limitation.
* The pilot and Codex-era results are not reused. The earlier paper is superseded by
  `paper/v2/`.

## Spend (against the USD 10 cap)

From `modal billing report` (hourly, app `sdjepa-v2`):

* 18 Dec 10:00 — USD 1.4961
* 18 Dec 11:00 — USD 3.1270
* 19 Dec 05:00 — USD 0.1213

That makes USD 4.74 billed through the test stage and the first reporting runs. The later report
and typesetting runs (19 Dec 06:00 hour) have a worst-case bound of USD 0.18 and cost a few cents
at list prices. Details are in `docs/BUDGET.md`.

## Open items

* Author review of `paper/v2/main.pdf` and explicit approval before any arXiv submission.
* The Modal token used in this session was pasted into a chat. It should be rotated in the Modal
  dashboard and the old token deleted.
* Natural next tests: unlabelled or partially logged boreholes for the JEPA objective; longer
  training; a comparison against human cross-sections on the same held-out boreholes; better
  scalar heads.
