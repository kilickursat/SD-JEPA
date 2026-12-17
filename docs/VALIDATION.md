# Validation history

See [the run report](../RUN_REPORT.md) for the Modal smoke, its two application IDs and the verification results. The earlier authoring record below uses different synthetic sample sizes and predates the Modal run.

## Original authoring record

- Local isolated authoring environment (not user's machine): `python -m pytest -q` passed 2 tests (constant-field IDW/kriging; spatial split and radius checks; JEPA backward and frozen teacher).
- Synthetic CPU end-to-end smoke executed on 1,000 generated sites with smoke config: split train 700, validation 80, test 80; baseline, all four model variants and paired evaluation completed; 848 paired synthetic test target/episode rows. This is execution evidence only, not scientific performance evidence.
- No user Modal account was accessed; no jobs submitted and no charges incurred on user account. Modal SDK unavailable in the authoring environment; Modal deployment and GPU compatibility must be smoke-tested by Codex.
- Source publication and Zenodo record description verified via web; raw CSV headers, license and exact source CRS not verified. Schema aliases are provisional and intentionally fail closed.
- Pilot predicts site-summary continuous targets, not full lithological profiles. Actual corridor splits and manuscript-grade extensions remain work items. No superiority claim.
