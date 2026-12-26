# Experiment index: paper-reported items → files

This index covers only the reported items of the packaged manuscript snapshot `paper/paper1-2col` (2026-12-26). The older broader package (`experiment-package-20261223`) remains the archive for unreported agent-run metadata, DL registries, and development variants.

## 1. Nine main results (Tables 1–3, unified metrics, AUC/ECE)

| Paper item | Dataset | Reported BA | Source | Package location |
|---|---|---:|---|---|
| Table 1 | TUAB | .8461 | `exp-oof-full-20261125/run_tuab.py` | `results/nine/tuab/`, `results/source-runs/exp-oof-full-20261125/` |
| Table 1 | TUEV | .6737 | `exp-oof-full-20261125-opt/run_tuev_reported.py` | `results/nine/tuev/`, `results/source-runs/exp-oof-full-20261125-opt/` |
| Table 1 | SEED | .7911 | `exp-oof-full-20261125-opt/run_seed_opt.py` | `results/nine/seed/`, `results/source-runs/exp-oof-full-20261125-opt/` |
| Table 2 | TDBrain | .8498 | `exp109-tdbrain-models2-20261113` | `results/nine/tdbrain/`, `results/source-runs/exp109-.../` |
| Table 2 | ADFTD | .8099 | `exp219-adftd-spatial-20261117` | `results/nine/adftd/`, `results/source-runs/exp219-.../` |
| Table 2 | BCIC-IV-2a | .5851 | `exp193-bcic2a-test-transductive-v1fix-20261114` | `results/nine/bcic/`, `results/source-runs/exp193-.../`, `results/source-runs/audit-replay-20261117/` |
| Table 3 | Workload (Zyma) | .7690 | `exp197-zyma-test-calib-20261114` | `results/nine/zyma/`, `results/source-runs/exp197-.../`, `results/source-runs/audit-replay-20261117/` |
| Table 3 | HMC | .7334 | `exp174-hmc-test-oneshot-20261114` | `results/nine/hmc/`, `results/source-runs/exp174-.../`, `results/source-runs/audit-replay-20261117/` |
| Table 3 | TUSL | .7625 | `exp-oof-full-20261125/run_tusl.py` | `results/nine/tusl/`, `results/source-runs/exp-oof-full-20261125/` |

Verification of predictions/metrics: `scripts/verify_reported_numbers.py`.

## 2. Ablation (SEED, TUSL)

- `results/ablation/` from `runs/exp-ablation-space-20261203`.
- Files: `summary.md`, `summary.json`, `summary.csv`, `seed_ablation.json`, `tusl_ablation.json`, `cost_accuracy.json`, `run_ablation.py`, plots.
- Reporting in paper: “Ablation Analysis” and Figure `fig:ablation-cost`.

## 3. Audit evidence

- `docs/audit/audit-report-21-2026-12-03.md` (21 error events / 18 root causes / 63 decision objects).
- `docs/audit/decision-ledger-2026-12-03.md`.
- `docs/audit/audit-ledger-2026-12-03.md`.
- `docs/protocol/predictions-gap-audit-2026-11-17.md`.
- The paper's audit statistics are in `paper1-2col/sections/04-experimental-setup.tex` and the audit figure data in `paper/paper1-figure-regen/`.

## 4. Traceability case (ADFTD)

- `results/source-runs/exp219-adftd-spatial-20261117/` (`adftd_spatial.json`, `adftd_ci.json`, `arm.json`, `timing.json`, logs).
- Rules/task card: `code/rules/` and `code/experiments/task_cards/adftd.yaml`.

## 5. Environment

- `code/dsh-env/` (portable DSH profile, bootstrap, manifest, roles).
- `code/plugins/` (analagent packages and role prompts; no node_modules).
- `docs/environment/` (hardware/software and known gaps).
- `docs/agent/` (orchestration, evaluation, plugin, pipeline, final-number notes).
- `code/tools/`, `code/pipelines/` (numeric toolchain/environment).
- Agent-run metadata under the old package's `results/agent-runs/` is **not** included here; the paper's agent-layer environment code and audit records are retained.

## 6. Paper and figure data

- Paper source/PDF: `paper/paper1-2col/`.
- Figure data and regeneration: `paper/paper1-figure-regen/`.
- Protocol/caveat notes: `docs/protocol/`.

## 7. Removed from this strict package

- `results/agent-runs/` (33 meta files), `results/metrics-registry/` (arm D/T etc.), `results/runs-INDEX.md` (549-run index).
- Non-reported task cards/spaces/label maps and all non-reported `code/experiments` items.
- Unreported source-run variant scripts: SEED/TUEV full/old variants, TUEV diagnostic/trainonly, etc.
- `code/dl-env/`.
- UBM and 2026-12-24 heatmap work: not in the packaged `paper1-2col` snapshot.
