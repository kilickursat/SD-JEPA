# Gate 1 · KoreaGeoTechDB audit · 17 December 2026 UTC

**Completed on Modal CPU** in `qwen35-9b/main`. [Dataset card](../DATASET_CARD.md) · [Full profile](profile.json) · [Hashes](manifest.json) · [Verified schema](../../configs/schema.json)

The five versioned CSVs passed integrity checks. SQL and pandas independently reproduced 224,965 paper-rule sites from 295,851 raw sites. Removing entire sites carrying IR reproduced seven published SPT counts. Stricter screening yielded 164,488 candidate sites, including 98,472 observed geological bedrock depths. The audit created no real splits, trained no models and examined no locked test.

## Execution and cost

Each audit invocation was sequential, capped at two CPU cores and 8 GiB RAM, with a 1,200-second timeout. No GPU was requested. Reported costs are from Modal's hourly app report at review time. Ongoing Volume storage, credits and subsequent adjustments are separate.

| Stage and code revision | Modal app | USD |
|---|---|---:|
| Source review 66240f3, halted on parallel SQL dump | [Inventory](https://modal.com/apps/qwen35-9b/main/ap-QSIvYWxu521JqALzyKwled) | 0.00063823 |
| Recheck existing files, complete five CSVs d38606a | [Download](https://modal.com/apps/qwen35-9b/main/ap-VlDUPCoSB7n7M3zW2U2CHY) | 0.00273532 |
| Initial diagnostic e3b6d6f, superseded | [Literal-zero filter](https://modal.com/apps/qwen35-9b/main/ap-ZgI4s5yT15l6Y1blfTQqgc) | 0.00114547 |
| Full audit 5d140ca | [Reconstructed QC](https://modal.com/apps/qwen35-9b/main/ap-mx30KYqXGcsAX2Wn9pBEgL) | 0.00105734 |
| Independent reader 0391ce2 | [Reader](https://modal.com/apps/qwen35-9b/main/ap-kkH70j9zf7SDc7zYm2XqZI) | 0.00061680 |
| Irregular interval and penetration checks b6f3edf | [SPT checks](https://modal.com/apps/qwen35-9b/main/ap-BtnTa7WDhBd2JWGCSwf83N) | 0.00038748 |
| Verify pinned reader 47a1ed5 | [Final validation](https://modal.com/apps/qwen35-9b/main/ap-YfYin6RieZQhIe6hv5Xe4L) | 0.00052864 |

**Audit app total $0.00710928 against $2.** The separate [synthetic report](../../RUN_REPORT.md) records the original smoke. The subsequent [CPU regression run](https://modal.com/apps/qwen35-9b/main/ap-CO8BA01bblOg7oUWb9rRFl) passed 7 tests in 3.24 seconds and added $0.00053039 to that gate. The synthetic total is $0.01462493 against $5. **Combined app usage $0.02173421.**

## Commands and artifacts

The controller used Modal 1.7.1. The audit used Python 3.11, DuckDB 1.3.2, pandas 2.2.3 and pyproj 3.7.0. Each command was run from a clean commit. See the table for the history of each invocation. These commands document execution, and their outputs already exist.

```bash
python run_audit.py download --workspace qwen35-9b --environment main
python run_audit.py profile --workspace qwen35-9b --environment main
python run_audit.py validate --workspace qwen35-9b --environment main
python run_audit.py intervals --workspace qwen35-9b --environment main
python run_smoke.py --tests-only --workspace qwen35-9b --environment main
modal billing report --for today -r h --show-resources --csv
```

Volume `sd-jepa-geodata-ai-data` contains `/sdjepa/sources/19777659/raw/` (record response, manifest, five CSVs) and `/sdjepa/sources/19777659/audit/` (header sample, full profiles and checks). The CLI received aggregate metadata only. Verified SHA-256 digests follow.

| File | SHA-256 |
|---|---|
| raw/manifest.json | `9cfc9e8fc1c9b24765a5438e063356df1619fedd5ed50e43358be3397e9ea73d` |
| audit/profile-5d140caf65.json | `49d37afc4fcd64207edb396b06e0a213bf1c704aaca5b264e3e54cc012e77699` |
| audit/intervals-b6f3edfa89.json | `66527bc0497a91e8b70ae9edde81d6cca4b0791c3bcb885a50e1ac415c2e86e9` |
| audit/validation-47a1ed59ed.json | `b7cc9980ded7ea17f94752b09783251aa84331f3123d9d86a65acf5e87e24356` |

## Decisions before a real-data pilot

Review the conservative removal of coincident positions, 268 site-to-project mismatches, the 66,016 possible censored bedrock cases in the strict subset, and sensitivity to very large MN values or PR flags. The release supports source averages above 50. Upper clipping was retained only for the synthetic configuration. The reader and baseline clipping rule passed checks. Training and the revised neural prediction path have not been exercised on real data. Any pilot requires separate approval. Preserve geographic holdouts for the later locked evaluation.
