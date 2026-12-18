# Reproduction record for the geographic study and residual extension

Run labels retain the original Git identifiers. Use the [commit lookup table](../public-revisions.tsv) to find the corresponding public revisions after removal of the manuscript contact address. Unlisted identifiers are unchanged.

## Status

The geographic reserve was scored once. The residual model was developed later using only the original development corridors. Any new independent test must use fresh data. See the [locked protocol](HOLDOUT.md), [geographic report](RUN_REPORT.md) and [extension report](../residual/RUN_REPORT.md).

The source is [KoreaGeoTechDB v1.0](https://doi.org/10.5281/zenodo.19777659). The parent runs are `cv-10555800bb0e4e` and `gap-825398321fa54b`. Their manifest digests are pinned in `configs/phase5.json` and `configs/residual.json`. Refer to the [prior workflow](../phase4/REPRODUCE.md) for upstream artifacts. The private Volume `sd-jepa-geodata-ai-data` in Modal workspace `qwen35-9b`, environment `main`, holds per-stage files under `/sdjepa/runs/`. Manifests include hashes of private files. Only aggregate data leave the Volume.

## Execution

All 13 apps stopped. Times are UTC on 17 December 2026. Charges are Modal's hourly resource report for the listed app IDs. These exclude ongoing Volume storage, billing credits, taxes and earlier work. Profile training took 146.80 s and residual-model training took 44.80 s in two separate single-L40S functions. Both used PyTorch 2.5.1+cu124. Package inventories are included in the audit and residual check exports.

The first review ran into missing spans for one-sided sites. The corrected review used two-sided sites for spacing and kept every eligible observation for the other comparisons. The correction preceded the geographic freeze. The last pre-evaluation suite passed 35 tests. The extension scored after passing 40 tests. Separate workers verified 48 files across seven study manifests and 19 files across three extension manifests.

## Historical invocations

The following commands are records of runs already completed. They cannot overwrite existing stage folders. The controllers require a clean Git checkout and the listed workspace, plus access to the hash-verified parent runs. The private history bundle can be cloned with `git clone history.bundle SD-JEPA`. For an authorized repeat use the new run name and each new receipt's digest. Keep check and fit at the same revision, freeze and evaluate together, and residual scoring and verification together. Pass `--previous review` to freeze even though the corrected review folder is `review2`. Repeating a comparison would reproduce an analysis on known outcomes and would incur charges.

### study-2bd99dca4ea241

| Stage and commit | App ID | Start | Stop | USD |
|---|---|---|---|---:|
| audit-33fc184 | ap-afs8qaXsPA35Z3iES1UwzL | 08:10:41 | 08:11:12 | 0.00115854 |
| develop-6deee2a | ap-KrSUfqJ9F3hbBl9RPg0IeU | 08:13:03 | 08:14:01 | 0.00321530 |
| check-3468f44 | ap-8XnGPv6A7Ig4CCeI8tnc4a | 08:14:21 | 08:14:50 | 0.00088115 |
| fit-3468f44 | ap-A2inke4vAx4mUHV9zRyRdo | 08:14:58 | 08:17:41 | 0.09514081 |
| review-1ac913a | ap-eYfGGJl5nbJ16pp3QAx7xs | 08:18:05 | 08:18:42 | 0.00124171 |
| review-929097d | ap-9ZCo1z63EwHdlXNi6OPSpC | 08:19:51 | 08:20:13 | 0.00061676 |
| freeze-1599ab7 | ap-64Nsr8o9XvUcdGi6mXA5vZ | 08:20:29 | 08:21:20 | 0.00240046 |
| evaluate-1599ab7 | ap-hoWu3I0aV162khmuuVGlzD | 08:21:42 | 08:22:02 | 0.00061679 |
| verify-bedcb90 | ap-n7FwlzL58ZecwmmNBNfVDd | 08:22:18 | 08:22:38 | 0.00061683 |

USD 0.10588835 total including 0.08556911 L40S, 0.00968655 CPU and 0.01063269 memory.

~~~bash
python run_study.py audit
RUN=study-2bd99dca4ea241
python run_study.py develop --run "$RUN" --previous audit --digest 4bbd83c61367f355d2515fdc0ee39a4b1c27be94ce6f0e75115fa8cfe89b6ae6
python run_study.py check --run "$RUN" --previous develop --digest 8f5d94f3fbb120934a35deccf010c40a947662b40bad67008c1e937ceaf7bc74
python run_study.py fit --run "$RUN" --previous check --digest 0b36464f4d39c31db881133c881662e98926e81c39c617500e1858d17247ec9c
python run_study.py review --run "$RUN" --previous fit --digest 5084c330c2be162a25d4aa5baaa0f224a689577919f4a1742d5751db87c2b1a1
python run_study.py freeze --run "$RUN" --previous review --digest b233c0f80f4e3643b5d71d8e362560994ec2e0e1a770cf77aaa8e3937637571e
python run_study.py evaluate --run "$RUN" --previous freeze --digest 6f1cb6220dc80f013eb646f311b2bd5ee432cf085f0f9d75b32473e3acd0b8c7
python run_study.py verify --run "$RUN" --previous evaluate --digest dfd6f756d1b70d2a50bd2b39b4dbd97121aaeff0f9475b85b98b037fd939d858
~~~

SHA-256 of `aggregates.zip` is `c6de1fb474bb6e315396476d6c473ac28594e81ac0735dedae3b637448df7fc2`.

### residual-adc31822573643

| Stage and commit | App ID | Start | Stop | USD |
|---|---|---|---|---:|
| check-2c64206 | ap-GavFtKUSd7bterbWugJ3F0 | 08:30:00 | 08:30:29 | 0.00092454 |
| fit-2c64206 | ap-Nqg0yGTdBx1PkTGsNM0Afd | 08:30:49 | 08:31:43 | 0.03098463 |
| score-a3fa93c | ap-hFlNmpRFmHyNzbDCWNz0Vg | 08:32:22 | 08:32:58 | 0.00124417 |
| verify-a3fa93c | ap-bnebSmjPK9f49sduPSsw01 | 08:34:24 | 08:34:34 | 0.00017621 |

USD 0.03332955 total including 0.02827635 L40S, 0.00274286 CPU and 0.00231034 memory.

~~~bash
python run_residual.py check
RUN=residual-adc31822573643
python run_residual.py fit --run "$RUN" --previous check --digest 5077c9d6af49c0eb5044d13b10cc8d598b2fc4a91173b862320dbd8a9d4363ad
python run_residual.py score --run "$RUN" --previous fit --digest f7d0fda7b45ef71858135f69454fcfa7c78cf5ef7a961faecf88fe910e8143c2
python run_residual.py verify --run "$RUN" --previous score --digest 2107924932fdfec0e79cb4cf3de4b976fd16eeccb2ee3762018f0325d1838920
~~~

SHA-256 of `residual.zip` is `97aecf4213ef0d81ea824da1b3c994c6861fc6483dee7a355d486f7e03e9eaf3`.

Combined reported compute usage was **$0.13921790** against the $5 cap for these two runs. The companion file `execution.csv` records the manifest digests. The failed review produced no receipt and the final residual verification returned a file count and archive hash only.
