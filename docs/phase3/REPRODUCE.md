# Phase 3 execution record

The [development protocol](PLAN.md) and [configuration](../../configs/phase3.json) were frozen at preparation. The [run report](RUN_REPORT.md) gives the interpretation and limitations. The [audit](../audit/RUN_REPORT.md) identifies the public data and the [pilot](../pilot/RUN_REPORT.md) supplies the strict cohort and prior split.

## Controller and storage

All six applications ran in Modal workspace `qwen35-9b`, environment `main`, on 17 December 2026 UTC. Each reached the stopped state. The private Volume `sd-jepa-geodata-ai-data` was mounted at `/vol`. The following paths are relative to its root.

- `sdjepa/runs/pilot-20261217-045145-f7de00c1/` holds the input configuration, prepared cohort and original manifest.
- `sdjepa/sources/19777659/raw/` holds the verified public source files.
- `sdjepa/runs/cv-10555800bb0e4e/` holds the frozen development manifest, reserve IDs, corridor geometry, folds, checkpoints, predictions, results and checksums. A fresh container verified all 80 files listed in `artifacts.json`.
- `sdjepa/reports/cv-10555800bb0e4e/` is the separate destination for formatted reports, code and Git history.

The aggregate export is `export-19362fe5ce.zip` on the Volume and `results.zip` in the download area. It includes the Python package inventory, runtime, timestamps, test logs, tuning grids, training histories and result tables. The full download expands the archive into its results folder. It excludes individual observations, predictions, coordinates, split IDs and model weights.

## Historical command sequence

The commands below document the completed run. Repeating these commands consumes Modal resources. Use a clean Git checkout, the pinned client in `requirements-controller.txt` and an authorized budget. The launcher checks the active workspace and environment. For a new run, replace RUN and FREEZE with the values returned by preparation and ARTIFACTS with the checksum from scoring. Never overwrite a completed run.

```bash
python run_phase3.py prepare
RUN=cv-10555800bb0e4e
FREEZE=1c073aff1d063dee1d6fb0b9af3bdaf6095e64bde31158e945423b0f81c500b3
python run_phase3.py baselines --run "$RUN" --digest "$FREEZE"
python run_phase3.py check_fit --run "$RUN" --digest "$FREEZE"
python run_phase3.py fit --run "$RUN" --digest "$FREEZE"
python run_phase3.py score --run "$RUN" --digest "$FREEZE"
ARTIFACTS=9021b4d4f71b3fc03c3d7bb3422096c354af22e7ba00a70da1fbc1ef005f405a
python run_phase3.py verify --run "$RUN" --digest "$ARTIFACTS"
```

Use the Git history bundle to inspect the precise code at each stage. The source ZIP contains the combined code plus documentation. In a new checkout keep the code revision identical for `check_fit` and `fit`. GPU results may vary across software or hardware versions.

| Stage | Source commit | Modal app | UTC start to stop | USD |
|---|---|---|---|---:|
| prepare | 7d994bf | ap-TuR3sJ0eSyWLBKbgz0sQoP | 05:16:56 to 05:18:36 | 0.00414126 |
| baselines | 9431cda | ap-oVoqknmVnjS50qkI4Cc6rJ | 05:18:45 to 05:20:28 | 0.00422934 |
| check_fit | 32f289e | ap-01yO8YFKB7WsjBElYdK4F1 | 05:20:33 to 05:20:47 | 0.00035249 |
| fit | 32f289e | ap-kvkWCyLhDsXBeoUHhMMgV6 | 05:20:56 to 05:25:32 | 0.16354499 |
| score | 19362fe | ap-YaPlLeXkc7aN4sTOSa8fxH | 05:25:39 to 05:26:26 | 0.00211773 |
| verify | 19362fe | ap-CP9fO6GlfZy21dK8eNnYfE | 05:26:34 to 05:26:49 | 0.00051393 |

Modal's resource report attributed **$0.17489974** to these six apps. The L40S accounted for $0.14924999, CPU for $0.01365568 and memory for $0.01199407. This excludes separate Volume charges, account credits and prior stages. The timed L40S function lasted 266.033 seconds, including fold output and checkpoint handling. The app lifecycle also covers startup and shutdown.

## Checks and reference digests

Preparation passed 13 tests. Three baseline tests passed, including numerical agreement with the pilot estimators. The preflight suite passed 16 tests including gradient checks. Two additional scoring tests passed for paired resampling and support geometry. Some tests run at multiple stages. The scoring job checked test-site uniqueness, saved prediction alignment, seed and mode ordering, finite neural predictions and 20 history rows for each of the 100 fits.

| SHA-256 input or output | Digest |
|---|---|
| Pilot configuration | `39b7e7283da724d35a4d2f5d80a5d5d88bff6d254594720e6343930fd8ed6d04` |
| Strict cohort | `511df3dc17f2d46ab68f16dde1f9ce346713e4e24fb432b8f1c83dc3c94d4638` |
| Run configuration | `471fb2fd0a3eaa70f214ebf4f31117a0766b4623ff8a3676a6fad2073f10d21c` |
| Development partition | `21f1a79f5785f4ec3a62b0bc1b5d0e95862965518e1195f0977eae3964db93a6` |
| Candidate reserve | `9a11fc851c2f46757742ecfc9322b3dd90f58f3f637b7cd3a20a0602e8773b02` |
| Aggregate results ZIP | `463d281389f0e46f2d25fa9d770b788fff9b63724366e376f3aadf67d2ce6511` |

The frozen manifest includes separate checksums of each fold's episode file and site assignment. In the aggregate export see `run/frozen.json`, `run/baselines.json`, `run/gpu.json` and `results/summary.json`. The five replicate IDs are training seeds. Treat the site as the evaluation unit and keep all replicates of a site together when interpreting intervals.
