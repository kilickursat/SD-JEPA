# SD-JEPA | Modal-first research implementation

**Target journal:** Elsevier, *Geodata and AI* (ISSN 3050-483X).  
**Status:** synthetic smoke completed on Modal CPU and L4. See [RUN_REPORT.md](RUN_REPORT.md) for the exact revisions and recovery. The [data audit](docs/audit/RUN_REPORT.md) verified the schema. Real-data training remains pending. No experimental superiority is claimed.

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

The separate `modal_app.py` remains the exploratory stage dispatcher. Do not invoke it without an explicit stage, account check and authorization. Its real-data stages require a separate review and budget.

## Stage 1 — public data audit on Modal CPU

Completed in the same Volume. Read the [dataset card](docs/DATASET_CARD.md), [audit report](docs/audit/RUN_REPORT.md), and [field mapping](configs/schema.json). Use the following commands only for a separately authorized reproduction on a fresh copy of the Volume with the same name. The controller checks the active target. Download, profile, validation and interval checks are sequential and do not fit models. The reference profile bundled with the source is used for count verification. Existing outputs for the same revision are protected against replacement.

```bash
python run_audit.py download --workspace qwen35-9b --environment main
python run_audit.py profile --workspace qwen35-9b --environment main
python run_audit.py validate --workspace qwen35-9b --environment main
python run_audit.py intervals --workspace qwen35-9b --environment main
```

The verified source is under `/sdjepa/sources/19777659`. It includes the raw CSVs, metadata, hashes and aggregate QC. The file `profile-5d140caf65.json` supersedes the initial literal-zero diagnostic. No real-data training has been authorized. Before the next stage, agree a budget, define how to handle extreme averages and refusals, then review the duplicate-site policy and the geographic validation plan.

### Stage 2: real-data pilot (only after audit and cost approval)

```bash
modal run modal_app.py --stage prepare --run-id pilot-001 --config configs/pilot.json
modal run modal_app.py --stage baseline --run-id pilot-001
modal run modal_app.py --stage train --run-id pilot-001 --mode sdjepa
modal run modal_app.py --stage train --run-id pilot-001 --mode supervised_spatial
modal run modal_app.py --stage train --run-id pilot-001 --mode jepa_no_distance
modal run modal_app.py --stage train --run-id pilot-001 --mode supervised_no_distance
modal run modal_app.py --stage evaluate --run-id pilot-001
modal volume ls sd-jepa-geodata-ai-data /sdjepa/runs/pilot-001/evaluation
```

Use a new run ID for any change to data, split, or configuration. Never tune with final test scores. Pilot caps: 20k train, 1k validation, 1k test, 6 exclusion distances, 24 neighbors. GPU defaults to one L4 per invocation, zero warm containers by default, 2h timeout per invocation, no auto sweeps. Timeouts are not monetary budgets: check the live Modal billing page and agree a total spend cap before execution. No GPU fallback to local hardware. Checkpoint committed each epoch; `last.pt` captures optimizer/epoch, but automatic resume is not implemented in this starter. Restart using a new run or implement verified resume before long runs. Baseline, model and evaluation directories refuse reuse. Choose a new run ID after any partial output. Keep writers sequential.

## Persistent storage

Volume: `sd-jepa-geodata-ai-data`; mount `/vol`; base `/vol/sdjepa`.

```
sources/19777659/raw/         checksum-verified CSVs, metadata and manifest
sources/19777659/audit/       sample headers, full profiles and checks
reports/                      source archives and reports
runs/<run_id>/
  config.json                frozen split config and episode checksum
  environment.json           smoke revision and Python packages
  artifacts.json             smoke output checksums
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

## What must be completed for submission

See `docs/RESEARCH_PROTOCOL.md` and `docs/JOURNAL_PLAN.md`. Full-depth geological layer/SPT harmonization, indicator kriging, genuine contiguous corridor masking, external or independent hard-rock validation, multiple seeds and nested geographic evaluation, more robust uncertainty, matched compute ablations, full provenance and journal requirements are **not yet implemented or validated**. Do not claim a tunnel-chainage result from radial masking alone. The goal is scientific evidence, not a predetermined win.
