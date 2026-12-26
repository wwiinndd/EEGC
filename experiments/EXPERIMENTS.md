# Experiment index

This index maps each paper-reported experiment to its files in this archive. All paths are relative to the archive root.

## Main results (Tables 1–3)

- **TUAB** — `results/nine/tuab/`; source run `results/source-runs/exp-oof-full-20261125/`.
- **TUEV** — `results/nine/tuev/`; source run `results/source-runs/exp-oof-full-20261125-opt/`.
- **SEED** — `results/nine/seed/`; source run `results/source-runs/exp-oof-full-20261125-opt/`.
- **TDBrain** — `results/nine/tdbrain/`; source run `results/source-runs/exp109-tdbrain-models2-20261113/`.
- **ADFTD** — `results/nine/adftd/`; source run `results/source-runs/exp219-adftd-spatial-20261117/`.
- **BCIC-IV-2a** — `results/nine/bcic/`; source run `results/source-runs/exp193-bcic2a-test-transductive-v1fix-20261114/` (and `results/source-runs/audit-replay-20261117/`).
- **Workload** — `results/nine/zyma/`; source run `results/source-runs/exp197-zyma-test-calib-20261114/` (and `results/source-runs/audit-replay-20261117/`).
- **HMC** — `results/nine/hmc/`; source run `results/source-runs/exp174-hmc-test-oneshot-20261114/` (and `results/source-runs/audit-replay-20261117/`).
- **TUSL** — `results/nine/tusl/`; source run `results/source-runs/exp-oof-full-20261125/`.

Each `results/nine/<dataset>/` contains `metrics.json`, per-unit `predictions.jsonl` and the probability/decision-score files. The reported values and their protocol qualifiers are in `results/paper-values.json`; `scripts/verify_reported_numbers.py` recomputes them.

## Other components

- **Ablation (SEED, TUSL):** `results/ablation/` — summaries, plots and `run_ablation.py`.
- **Audit evidence:** `docs/audit/` — the 21-error audit report, decision ledger and audit ledger.
- **Traceability case (ADFTD 0.810):** `results/source-runs/exp219-adftd-spatial-20261117/`, with rules in `code/rules/` and task card `code/experiments/task_cards/adftd.yaml`.
- **Protocol and caveats:** `docs/protocol/`.
- **Environment and agent notes:** `docs/environment/`, `docs/agent/`, `code/dsh-env/`, `code/plugins/`.
- **Numeric toolchain:** `code/tools/`, `code/pipelines/`.
- **Data provenance:** `data-provenance/`.
- **Paper and figures:** `paper/paper1-2col/` (packaged snapshot) and `paper/paper1-figure-regen/`.

## Not included

Raw EEG, pretrained weights, API keys and full agent transcripts are excluded, as are unreported development runs, non-reported task cards, spaces and label maps, DL representation experiments, and other model runs not reported in the paper. The packaged `paper1-2col` snapshot predates the later UBM comparison table and channel-attribution heatmap; those are not part of this archive.
