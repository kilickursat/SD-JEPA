# Reproducing the virtual corridor experiment

## Provenance and resources

Modal workspace `qwen35-9b`, environment `main`, private Volume `sd-jepa-geodata-ai-data`. The public source is [KoreaGeoTechDB v1.0](https://doi.org/10.5281/zenodo.19777659). The [data card](../DATASET_CARD.md) describes transformations and licensing. This stage requires pilot `pilot-20261217-045145-f7de00c1` and development partition `cv-10555800bb0e4e` already present on that Volume. The [configuration](../../configs/corridor.json) pins the parent inventory checksum and the preparation code verifies all inputs before loading development observations.

The run is stored under `/sdjepa/runs/gap-825398321fa54b/`. Each stage has a separate folder and manifest. The presentation files and Git history are in `/sdjepa/reports/gap-825398321fa54b/`. The run has no persistent deployment. Raw observations, per-site predictions, checkpoints, masks, support IDs and the reserve remain private on Modal.

## Execution log

All times are UTC on 17 December 2026. The table gives launch and stop times for each app. The first CPU startup lacked a module and was stopped. The next revision included the required image definition directly. No training or scoring occurred in the failed attempt. There was no separate usage line for the failed app.

| Stage and commit | App ID | Start | Stop | Reported usage USD |
|---|---|---|---|---:|
| prepare-a575928 | ap-jS9aFjpT8UHHeRHpF0jeUQ | 07:49:02 | 07:49:56 | — |
| prepare-43b60bb | ap-2I4dwBuJpypexlKhKAE9et | 07:50:11 | 07:50:32 | 0.00061678 |
| baselines-59e6dfe | ap-tfAW8yp8ktmvac33Bi3tD9 | 07:51:59 | 07:52:27 | 0.00095313 |
| check-3be98f2 | ap-2RoFRDP5TR2iWRuYrmUnSi | 07:53:33 | 07:53:57 | 0.00070485 |
| fit-3be98f2 | ap-iGvhJdHxL1cZxlav619pRl | 07:54:11 | 07:55:23 | 0.03997799 |
| score-461eada | ap-kQDt75pCz5MDluhnRxZSyO | 07:56:16 | 07:56:42 | 0.00079300 |
| verify-461eada | ap-OfaZarC2E7P4gpH8uBEtaY | 07:57:00 | 07:57:12 | 0.00017624 |
| diagnose-d20adc6 | ap-wyryekMpZ79fg7ErQ4upMM | 07:58:33 | 07:58:59 | 0.00092026 |

The Modal hourly resource report for these app IDs shows $0.03648363 for the L40S, $0.00421820 for CPU and $0.00344042 for memory, totaling $0.04414225. Ongoing storage, credits and other runs are separate. The timed GPU function took 61.89 seconds. Within it, the eight warm-up epochs took 27.99 seconds and the twelve supervised epochs took 31.35 seconds, including checkpoint work. The device was one NVIDIA L40S with PyTorch 2.5.1+cu124 and CUDA 12.4.

CPU stages and the GPU use at most one container per function, with two CPU cores, no configured retries and timeouts of 600 seconds for CPU or 1,200 seconds for GPU. CPU requests 8 GiB and the GPU function requests 12 GiB of system memory. Timeouts limit duration and do not enforce a monetary cap.

## Historical commands

These commands document the completed run. Repeating training incurs charges and requires an approved budget. Use a clean Git checkout with the pinned Modal client. The controller checks the active profile and environment. For a fresh experiment, take the new RUN identifier and digest from preparation. For every subsequent command replace the prior stage directory and digest with the new receipt. The directory name after preparation consists of the stage name, a hyphen and the first ten characters of that stage’s Git revision. Use the same clean revision for check and fit. Verification and diagnosis both read the score receipt.

```bash
python run_corridor.py prepare
RUN=gap-825398321fa54b
python run_corridor.py baselines --run "$RUN" --previous prepare --digest 2ccafd647821500cf72ac9b72385d288fae182d3d88de45f89e2cdbdc9a18668
python run_corridor.py check --run "$RUN" --previous baselines-59e6dfea87 --digest 70409f73d869b3dd0696bcebf6c6f8e2a9412819be82e63b3234cdd8b61f6351
python run_corridor.py fit --run "$RUN" --previous check-3be98f272d --digest 81bddaf589d8659744bda62354bbda956e3e78d9320e1de115df5fdba795aaf1
python run_corridor.py score --run "$RUN" --previous fit-3be98f272d --digest 08b8e687c7e54096631da346c3f668fe9979bc4d2b92b52f333df470b40544b3
python run_corridor.py verify --run "$RUN" --previous score-461eadaca5 --digest e65363bf048f21d8141409c46ae3ba25fc7b8b43ac27fbc9ec004db0fe78fa1b
python run_corridor.py diagnose --run "$RUN" --previous score-461eadaca5 --digest e65363bf048f21d8141409c46ae3ba25fc7b8b43ac27fbc9ec004db0fe78fa1b
```

The preparation tests checked exclusion boundaries and disjointness. Baseline tests compared the co-kriging solution with the full constrained linear system. Neural tests checked feature masks, gradient isolation, per-epoch persistence and the absence of test answers. Scoring checked the identity and order of all 961 paired rows. The latest CPU suite passed 26 tests, including the supplemental whole-project deletion check.

## File checks

A fresh CPU worker verified all five experiment manifests and 30 files. The diagnostic output was independently re-read and hashed. SHA-256 values below identify the score export and the post hoc manifest.

- Aggregate results ZIP `dbd55e351a3a351d0cd747228ca3770a052e2f2d198dc4fda9fbe3edfabe41ff`
- Diagnostic manifest `0f719920095e660bdb9cee3c850fd962d69820a8ca9a1e879743e11c2e4d63ee`

The aggregate results ZIP is the original export. It includes coverage, environment, conventional tuning results, model training histories, checkpoint metrics, support geometry, aggregate scores and two editable SVG figures. The supplemental influence CSV is kept separately so the original results remain immutable. The LaTeX tables can be regenerated from the aggregate CSVs using the [paper instructions](../../paper/README.md). Any use outside this development study should retain the [limitations](RUN_REPORT.md) and [post hoc designation](DIAGNOSTIC.md).
