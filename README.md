# SD-JEPA | Modal-first research implementation

**Target journal:** Elsevier, *Geodata and AI* (ISSN 3050-483X).  
**Status:** executable pilot scaffold; synthetic CPU end-to-end verified; real-data schema and Modal deployment not yet verified. No experimental superiority is claimed.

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

### Stage 0: cloud smoke (synthetic only)

```bash
modal run modal_app.py --stage prepare --run-id smoke-001 --config configs/smoke.json --synthetic
modal run modal_app.py --stage baseline --run-id smoke-001
modal run modal_app.py --stage train --run-id smoke-001 --mode sdjepa
modal run modal_app.py --stage train --run-id smoke-001 --mode supervised_spatial
modal run modal_app.py --stage train --run-id smoke-001 --mode jepa_no_distance
modal run modal_app.py --stage train --run-id smoke-001 --mode supervised_no_distance
modal run modal_app.py --stage evaluate --run-id smoke-001
```

Run stages sequentially. Do not parallelize writers against the same Volume until explicit concurrency and reload checks are implemented. Synthetic data are for software validation only. Never publish synthetic scores as evidence about Korean geology.

### Stage 1: obtain and audit real data

```bash
modal run modal_app.py --stage audit
modal volume ls sd-jepa-geodata-ai-data /sdjepa/audit
modal volume get sd-jepa-geodata-ai-data /sdjepa/audit/headers.json ./headers.json
```

Only tiny audit metadata is retrieved to the controller. Verify dataset license in `/sdjepa/raw/zenodo_record.json`, citations, field dictionary, coordinate CRS, key uniqueness and QC. The schema file includes candidate aliases, **not verified actual CSV headers**. Change `configs/schema.json` to exact audited columns. If projected coordinates are supplied, explicitly verify their source EPSG; never guess from coordinate magnitudes. Do not run real preparation until this gate is satisfied. `prepare()` intentionally fails closed when an alias or CRS is ambiguous. Strict pilot QC is narrower than the published selection; record exclusions and justify them. Verify SPT range and missing-value handling from the dictionary.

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

Use a new run ID for any change to data, split, or configuration. Never tune with final test scores. Pilot caps: 20k train, 1k validation, 1k test, 6 exclusion distances, 24 neighbors. GPU defaults to one L4 per invocation, zero warm containers by default, 2h timeout per invocation, no auto sweeps. Timeouts are not monetary budgets: check the live Modal billing page and agree a total spend cap before execution. No GPU fallback to local hardware. Checkpoint committed each epoch; `last.pt` captures optimizer/epoch, but automatic resume is not implemented in this starter. Restart using a new run or implement verified resume before long runs. Existing run outputs can be overwritten by re-running train/baseline; preserve completed runs and use new IDs for scientific comparisons.

## Persistent storage

Volume: `sd-jepa-geodata-ai-data`; mount `/vol`; base `/vol/sdjepa`.

```
raw/                         checksum-verified source CSV and metadata
audit/headers.json            columns, QC samples, missing values
prepared/                    reusable site table and provenance
runs/<run_id>/
  config.json                frozen split config and episode checksum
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

See `docs/RESEARCH_PROTOCOL.md` and `docs/JOURNAL_PLAN.md`. Real CSV mapping, full-depth geological layer/SPT harmonization, indicator kriging, genuine contiguous corridor masking, external or independent hard-rock validation, multiple seeds and nested geographic evaluation, more robust uncertainty, matched compute ablations, full provenance and journal requirements are **not yet implemented or validated**. Do not claim a tunnel-chainage result from radial masking alone. The goal is scientific evidence, not a predetermined win.
