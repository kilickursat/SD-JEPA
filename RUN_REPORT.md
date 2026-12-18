# SD-JEPA · Gate 0 · 17 December 2026 UTC

**Passed on synthetic data.** Six tests passed on Modal CPU, four variants trained on a single NVIDIA L4, and a separate CPU container reloaded and verified 65 output files. Both apps stopped. Modal reported **$0.01409454** for the two initial apps. A subsequent seven-test CPU check brought synthetic usage to **$0.01462493** against a $5 limit. No real observations were downloaded or used during this gate.

| Stage | Modal application | Reported USD |
|---|---|---:|
| CPU tests, synthetic preparation, baselines and one GPU invocation | [Training](https://modal.com/apps/qwen35-9b/main/ap-KUYEmuau5bJ68l8xKc8iX1) | 0.01215608 |
| CPU evaluation and independent Volume verification | [Evaluation](https://modal.com/apps/qwen35-9b/main/ap-iiHTYUNMzOSVGKYZRtFkEc) | 0.00193846 |

The hourly Modal billing report includes CPU, memory, network egress and $0.00575551 of L4 usage. Rates were $0.74/L4-hour, $0.04730/core-hour and $0.008/GiB-hour. GPU function elapsed time was 24.27 seconds including imports and Volume commits, with about 28 seconds of L4 usage implied by billing. These are app charges recorded at review time, before credits or future storage. No persistent service, scaled sweep or recharge was configured.

## What ran

The controller verified the active workspace `qwen35-9b` and environment `main`. It used Python 3.12 and Modal 1.7.1 with proxy support. The remote image used Python 3.11, Torch 2.5.1+cu124 and CUDA 12.4. See `environment.json` and `gpu.json` for versions. Source archive SHA-256 was `c264469c24794ba1911487c5645fda4f5693a85da63945a0fc10f67d3ed7ec21`.

```bash
modal profile list
modal environment list
modal billing rates
# b82e8515b6c9c052aa28efd97e65b92187536d63
python run_smoke.py --workspace qwen35-9b --environment main
# 67335ceb6ae7c2a9aa1dea7c811c458a780dfda7, recovery only
python run_smoke.py --workspace qwen35-9b --environment main --score-existing \
  smoke-20261217-043316-2e77cbaa ab23e099b1249ee66b2e45a275300c8191f6d3a6c5c809e71d99f30e6c9d2159
modal billing report --for 2026-12-17 -r h --show-resources --csv
```

Both remote calls in the first app succeeded. The controller could not deserialize the PyTorch version object after training. The second revision converts that metadata to a string and adds CPU-only recovery. Evaluation checked the frozen config and input hashes and used the original saved predictions. No GPU rerun occurred. The changed metadata return path has not had a second GPU invocation. Use a new ID for new experiments. Do not replay recovery against this completed run.

## Checks and findings

- The CPU suite passed in 5.27 seconds. It checks spatial and project isolation, train-only normalization, radial masks, teacher gradients, finite losses, constant-field interpolation, padding invariance, undefined skill at zero reference error and rejection of missing CRS.
- Seed 7 generated 2,500 synthetic sites. Seed 42 allocated whole 2 km blocks before capping at 700 train, 80 validation and 80 test sites. No cross-partition near duplicates were removed. All sites had at least four training neighbors within 5 km at both 0 and 100 m exclusion radii, with a 1 m minimum separation.
- All seven methods matched 814 validation and 864 test target-by-radius rows. The test rows come from 80 sites. The evaluator checks for missing or duplicated rows, truth differences and inconsistent support metadata. It preserves abstentions and resamples spatial blocks.
- Each supervised phase used four batches of 32, as did each JEPA pretraining phase. Finite losses and no dispersion warnings were observed. Predictor mean dimension standard deviations ranged from 0.0693 to 0.0894 and effective ranks from 8.01 to 9.53. Teacher standard deviations exceeded 0.25. This short smoke cannot establish long-run stability. The extra pretraining means the methods have unequal compute.

**Synthetic bedrock depth RMSE in metres** on 73 sites in five test blocks at each radius, rounded from `evaluation/metrics.csv`.

| Method | 0 m | 100 m |
|---|---:|---:|
| Ordinary kriging | 3.631 | 3.629 |
| Anisotropic kriging | 4.227 | 4.239 |
| IDW | 4.400 | 4.405 |
| SD-JEPA | 5.113 | 5.114 |
| JEPA without distance | 5.131 | 5.132 |
| Supervised spatial | 5.501 | 5.501 |
| Supervised without distance | 5.518 | 5.518 |

Ordinary kriging had the lowest error here. The synthetic radial task supplies no evidence of performance on Korean geology or real tunnel corridors.

## Storage and research limits

Volume `sd-jepa-geodata-ai-data`, path `/sdjepa/runs/smoke-20261217-043316-2e77cbaa/`. The SHA-256 of `artifacts.json` is `233c2fbf604bc1e46f7bb924f977f214c3248c90a59f9263466885d7062e0ca5`. Its 65 verified files include split manifests, tests, model histories, best and last checkpoints, paired predictions, coverage, skill, calibration, distance summaries, 12 SVGs and 12 PNGs. The report and source archive are separate from this manifest.

The scalar pilot remains exploratory. The subsequent [source audit](docs/audit/RUN_REPORT.md) was approved and completed separately. See the [dataset card](docs/DATASET_CARD.md) for verified fields and remaining limitations. Full corridor holdouts, depth profiles, categorical indicators, matched budgets, independent test regions, multiple seeds and publication tables remain open. No locked test or publication action was taken.
