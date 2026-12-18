# SD-JEPA | Modal-first research implementation

**Publication target** · [arXiv preprint](docs/JOURNAL_PLAN.md)
**Current results** · [Probabilistic SD-JEPA and PyVista](docs/world/RUN_REPORT.md) · [Geographic holdout](docs/phase5/RUN_REPORT.md) · [Residual SD-JEPA and uncertainty](docs/residual/RUN_REPORT.md) · [arXiv source](paper/README.md)

KoreaGeoTechDB remains the training, tuning and calibration source. With one additional hole in each Korean development project, joint SD-JEPA RMSE fell from 6.92 to 4.86 m. In a separate transfer study on Norwegian NADAG data it fell from 7.10 to 5.07 m, with 80.3% simultaneous coverage against a 90% target. We found no conclusive advantage over ordinary kriging. Both evaluations are now used.

On 1,175 previously excluded geographic sites, the original SD-JEPA scored 8.687 m RMSE and selected kriging scored 8.275 m. In a later exploratory experiment the IDW-anchored SD-JEPA improved the extreme depth failure but covered only 73.6% of projects with nominal 90% intervals. The geographic reserve has been evaluated and cannot serve as a new test.

Prior gates include [synthetic smoke](RUN_REPORT.md), [data audit](docs/audit/RUN_REPORT.md), [pilot](docs/pilot/RUN_REPORT.md), [spatial folds](docs/phase3/RUN_REPORT.md) and [virtual corridors](docs/phase4/RUN_REPORT.md).

## Objective

Determine whether spatial distance-conditioned joint-embedding predictive learning improves prediction of unobserved geotechnical properties compared with IDW and ordinary/anisotropic kriging. A negative or regime-specific result is valid. No DeepONet, FEM, or confidential project data. Initially use KoreaGeoTechDB (DOI 10.5281/zenodo.19777659), a published database reporting 224,965 quality-screened boreholes. Pilot targets: geological bedrock depth BRDPG and source-defined average SPT-N to 3, 5, 10, 15 and 20 m. These are not point-depth SPT, lithology, hard-rock quality, or verified tunnel-chainage observations. Full stratigraphic sequence and chainage extensions are specified in the research protocol.

## Start with Codex

Open this directory in Codex and provide `CODEX_START.md` as the task. `AGENTS.md` defines the operating constraints. All real data acquisition, preprocessing, baseline fitting, GPU training, evaluation and storage are designed to run remotely on Modal. The controller only installs the Modal client, reads small configs, sends code, and dispatches jobs. Do not install PyTorch or download data on your workstation.

### Controller setup

```bash
python -m pip install -r requirements-controller.txt
modal profile list
# If not already authenticated, interactively authenticate yourself:
modal setup
# Confirm active workspace before running any jobs.
```

Do not paste tokens into Codex, code, chat, or Git. Use your existing Modal profile. For a cloud-only controller, open this repo in a Codex cloud environment and arrange Modal credentials through that environment's secret mechanism; network access and secret permissions must be available. The package does not configure your account automatically. Your existing workspace is used only when the active profile/environment points to it.

## Stage 0 — synthetic smoke on Modal

Use the dedicated controller below after confirming your budget and current workspace rates. The controller compares the requested workspace and environment to the active account and exits on mismatch. The two names are explicit checks. No profile is switched. Run from a clean Git checkout. If starting from an extracted source archive without Git history, initialize and commit the sources first to record a new revision.

```bash
modal profile list
modal environment list
modal billing rates
python run_smoke.py --workspace qwen35-9b --environment main
```

On a Cloud controller with an inspecting proxy and trusted SSL_CERT_FILE, export MODAL_EXTRA_CA_CERT_FILE="$SSL_CERT_FILE" before using Modal. The pinned controller includes the SDK's optional proxy support. Keep TLS verification on. For temporary web authentication, `modal token new --expires-in 2h` requests a short-lived profile.

The controller assigns a fresh ID. A CPU container runs pytest, generates 2,500 synthetic sites (seed 7), builds capped splits and fits the three conventional methods. One L4 container runs four neural variants in sequence. A CPU container checks paired support, evaluates and renders figures. An independent CPU container reads the committed files back and checks SHA-256. View the console for the run ID, input config digest and artifact manifest digest. All files remain under `/sdjepa/runs/<run_id>` on the named Volume. Keep logs free of authentication warnings and keys.

Each of the four function calls requests a maximum of two physical CPU cores and 8 GiB RAM, a 600-second execution timeout, a 300-second startup timeout and a five-second scaledown window. The GPU call has one L4. No user-configured retries or sweep. These settings do not enforce a dollar cap. Check billing before any repeat. The smoke controller only runs synthetic workloads. Synthetic predictions and radial exclusion distances cannot support geological or chainage claims.

Use run_pilot.py as the controller for the separate real-data app defined in modal_app.py.

## Stage 1 — public data audit on Modal CPU

Completed in the same Volume. Read the [dataset card](docs/DATASET_CARD.md), [audit report](docs/audit/RUN_REPORT.md), and [field mapping](configs/schema.json). Use the following commands only for a separately authorized reproduction on a fresh copy of the Volume with the same name. The controller checks the active target. Download, profile, validation and interval checks are sequential and do not fit models. The reference profile bundled with the source is used for count verification. Existing outputs for the same revision are protected against replacement.

```bash
python run_audit.py download --workspace qwen35-9b --environment main
python run_audit.py profile --workspace qwen35-9b --environment main
python run_audit.py validate --workspace qwen35-9b --environment main
python run_audit.py intervals --workspace qwen35-9b --environment main
```

The verified source is under `/sdjepa/sources/19777659`. It includes the raw CSVs, metadata, hashes and aggregate QC. The file `profile-5d140caf65.json` supersedes the initial literal-zero diagnostic. The subsequent pilot used the strict audited cohort. Any repeat needs a separate budget.

### Stage 2 · Exploratory real-data pilot

The dedicated pilot controller checks the active workspace and environment before creating an ephemeral app. It uses the audited Volume and compares all five CSV SHA-256 values against the schema. It requires a clean Git tree. Extracting an archive alone does not provide Git history. Use the supplied Git bundle to recover the historical revisions.

Once the budget and rates are agreed, run this command once for a fresh ID.

```bash
python run_pilot.py --workspace qwen35-9b --environment main
```

1. CPU preparation runs pytest and confirms QC counts, whole-site and 2 km grid isolation, train-only scaling and context distances. The controller caps the three partitions at 20,000, 1,000 and 1,000 sites.
2. Three conventional methods tune on up to 1,200 validation episodes sampled once, with target-specific MSE. IDW tunes exponent and neighbor count. Isotropic ordinary kriging compares exponential, spherical and Matérn 3/2 kernels. Anisotropic kriging rotates and stretches an exponential kernel. Candidate ranges and nugget ratios are in `sdjepa/benchmark.py`.
3. One L40S invocation runs all four variants sequentially. JEPA models get eight pretraining epochs and controls get eight supervised warm-up epochs on the same sampled indices. All then reset the AdamW optimizer, complete twelve supervised epochs and select the minimum validation standardized MSE during those twelve epochs. Sample counts and update counts match. Label exposure, active parameters and compute can differ. Modal commits a checkpoint per epoch.
4. CPU evaluation checks truth and support metadata against the frozen episodes. It generates aggregate tables and SVGs, plus per-site predictions kept only in the Volume. Verification reloads the Volume in another CPU container and hashes the files. After a controller interruption with completed GPU output and either no evaluation directory or verified base results without supplemental tables, use `--score-existing RUN_ID CONFIG_SHA256` on the same clean revision. Never modify an existing result directory.

The default limits are 1,800 seconds per CPU call, 3,600 seconds for all GPU training together, two CPU cores and 8 GiB per invocation. No configured retries, auto sweeps or persistent deployment. These settings limit execution time and do not enforce a monetary cap. Confirm billing before any repeat.

Each real pilot is exploratory. The six distances are radial exclusion thresholds in metres, not actual borehole spacing along a tunnel. Keep this test separate from subsequent independent geographic evaluations.

### Phase 3A · Geographic development validation and 3B · Feasibility

Read the [design](docs/phase3/PLAN.md) and [run report](docs/phase3/RUN_REPORT.md) before using this workflow. The active Modal profile must resolve to qwen35-9b/main. Use a clean checkout. The pilot on the named Volume supplies a hash-verified cohort and prior split. All observed values and row-level artifacts remain on Modal. Keep the former reserve outside further development. It was evaluated once in Phase 5.

Historical stage order for a separately approved new experiment follows. Run each stage once. The first command generates a new ID and returns the SHA-256 digest of the frozen development manifest. Set RUN and FREEZE to those values for the four dependent commands. Set ARTIFACTS to the SHA-256 returned by scoring. See [the execution record](docs/phase3/REPRODUCE.md) for commands and hashes. Keep the same code revision for the numerical tests and accelerator job. Check current rates, user authorization and remaining budget before a repeat. Each stage has a single writer, no configured retry and a 30-minute CPU timeout or a two-hour L40S timeout.

```bash
python run_phase3.py prepare
python run_phase3.py baselines --run "$RUN" --digest "$FREEZE"
python run_phase3.py check_fit --run "$RUN" --digest "$FREEZE"
python run_phase3.py fit --run "$RUN" --digest "$FREEZE"
python run_phase3.py score --run "$RUN" --digest "$FREEZE"
python run_phase3.py verify --run "$RUN" --digest "$ARTIFACTS"
```

`foldN/neural/best.pt` stores one stack of independently selected states. Use `keys` to map the leading dimension to (seed, mode). Slice every tensor of `weights` at the matching index and load into the corresponding pilot SDJEPA class. Disable spatial attention for the no-distance variants. The current checkpoint is replaced every epoch within a job. Existing completed fold directories are protected from retraining. Restoring a partially interrupted training stage automatically is not supported.

### Phase 4 · Project-disjoint virtual corridors

See the [frozen design](docs/phase4/PLAN.md), [results](docs/phase4/RUN_REPORT.md), [supplemental check](docs/phase4/DIAGNOSTIC.md) and [reproduction instructions](docs/phase4/REPRODUCE.md). This study uses the Phase 3 development partition and original coordinate-derived lines. It reads the private parent manifest, keeps fixed interval masks, records each stage under a separate revision, and joins saved predictions to hidden depths during scoring. The historical methods draft remains in `paper/corridor`.

### Phase 5 · Geographic evaluation and depth profiles

Read the [execution record](docs/phase5/REPRODUCE.md) and [locked protocol](docs/phase5/HOLDOUT.md). The subsequent [residual study](docs/residual/PLAN.md) reuses development projects and never queries the geographic holdout. The current preprint is in `paper/preprint`.

## Persistent storage

Volume: `sd-jepa-geodata-ai-data`; mount `/vol`; base `/vol/sdjepa`.

```
sources/19777659/raw/         checksum-verified CSVs, metadata and manifest
sources/19777659/audit/       sample headers, full profiles and checks
reports/                      source archives and reports
runs/<run_id>/
  frozen.json                Phase 3 partition, reserve and fold checksums
  foldN/                     Phase 3 episodes, conventional and neural results
  results-<revision>/        Phase 3 aggregate tables and plots
  config.json                run configuration
  environment.json           revision and Python packages
  artifacts.json             output checksums
  prepared/                  derived data and manifest
  splits/                    group assignment, episodes, coverage
  baseline/                  tuned params, predictions, timing
  models/<mode>/             best.pt, last.pt, history, predictions, timing
  evaluation/                paired predictions, skill, errors, intervals, coverage
    figures/                 300 dpi PNG and SVG plots
```

Data stay in Modal Volume; raw files never need to pass through the controller. Export only manuscript tables and plots when desired. Keep volume private and do not publish raw data until license is verified. Modal Volumes persist independently of individual functions, but are not backups; snapshot important manifests and final output elsewhere under approved storage.

## What's implemented

- Versioned Zenodo record download with file checksum verification; CSV header audit; strict site QC and explicit CRS gate.
- Whole-site spatial-block or project group holdout; training-only normalization and context retrieval; distance exclusion and shared context manifest.
- IDW, ordinary exponential covariance kriging and anisotropic ordinary kriging, selected on validation MSE; common valid-target cohort.
- Lightweight masked whole-borehole JEPA prototype (EMA encoder, spatial attention bias, variance penalty); direct supervised and no-distance ablations; downstream continuous targets.
- RMSE, MAE, bias, relative skill with spatial-block bootstrap, prediction coverage and descriptive validation-calibrated residual intervals. Not a probabilistic latent world model yet.
- Modal CPU/GPU jobs, checkpoint and result persistence, plot generation.
- Five-fold spatial development validation, five neural training seeds, 10 km paired block intervals and a label-blind virtual corridor feasibility audit.

- Project-disjoint virtual corridor prediction, multivariate co-kriging, matched neural controls and project influence analysis.

## What must be completed for submission

See the [research protocol](docs/RESEARCH_PROTOCOL.md), [arXiv plan](docs/JOURNAL_PLAN.md) and [next experiment](docs/residual/NEXT.md). Future work includes independent calibration, verified alignments, joint predictions across multiple holes, label efficiency and external testing. The current data cannot establish operational reliability in deep tunnels.
