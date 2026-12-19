# Modal budget and spend ledger

## Approved cap

| Item | Value |
|---|---|
| Approved by | Project author, in the Claude Code session of 18 December 2026 |
| Scope | All new Modal compute for the SD-JEPA redesign (data audit, baselines, neural training, evaluation, figures) |
| Hard cap | **USD 10.00** of incremental Modal app charges, as reported by `modal billing report` |
| Workspace / environment | `qwen35-9b` / `main` |
| Volume | `sd-jepa-geodata-ai-data` (storage is billed separately at the workspace volume rate) |
| Baseline | No SD-JEPA app charges on 2026-12-18 before the first redesign stage (checked with `modal billing report --for today`) |

Rules:

1. Before each stage, estimate its cost from current rates (`modal billing rates`) and the planned
   container shape and timeout. Do not launch a stage whose worst-case cost (timeout × rate) would
   take cumulative spend above the cap.
2. After each stage, record the actual charge for its app from `modal billing report` (hourly
   resolution) in the ledger below.
3. No persistent deployments, no retries configured, no auto-scaling sweeps. GPU escalation beyond L4
   only when justified by measured cost/performance.
4. Stop and ask the author before exceeding 80% of the cap (USD 8.00).

## Rates at approval (from `modal billing rates`, 2026-12-18)

CPU $0.0473/core-hour · memory $0.008/GiB-hour · L4 $0.74/h · A10G $0.99/h · L40S $1.99/h ·
A100-40GB $2.19/h · H100 $4.29/h · volumes $0.09/GiB-month · egress $0.04/GiB.

## Prior spend (before this cap; for context only)

The 2026-12-17 Codex-era stages (smoke, audit, pilot, cv, gap, study, residual, world, PyVista) are
listed per app in the run reports under `docs/`. Their combined daily total is visible with
`modal billing report --start 2026-12-17 --end 2026-12-18 -r d`.

## Ledger (redesign, against the USD 10.00 cap)

Every call, with its worst-case estimate, the budget check that preceded it, the code commit and
the returned summary, is in `docs/v2/ledger.jsonl` (append-only, written by `run_v2.py`). Billing is
reported per app (`sdjepa-v2`) and full hour, so the table records hourly totals.

| Hour (UTC) | Stages running in that hour | Reported USD | Cumulative USD |
|---|---|---:|---:|
| 2026-12-18 10:00 | preflight ×3, smoke_gpu (L4), cohort, prepare, baselines, baselines-grid2 (start), train seed-0 sweep (8 × L4, most of it) | 1.4961 | 1.50 |
| 2026-12-18 11:00 | train seed-0 tail, baselines-grid2, train seeds 1–2 (8 × L4) | 3.1270 | 4.62 |
| 2026-12-19 05:00 | preflight ×5, develop, report ×5, freeze, test, paper ×3 | 0.1213 | 4.74 |
| 2026-12-19 06:00 | preflight ×3, report ×3, paper ×3 (figure and layout passes) | not yet reported (worst-case bound 0.18) | — |
