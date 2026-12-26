# Data sources

- `metrics-full/<dataset>/metrics.json` — copied from `runs/exp-metrics-full-20261126/<dataset>/metrics.json`.
  Provides final BA/AUC/ECE, per-class recall, and row-normalised confusion matrices.
- `ablation/cost_accuracy.json` — copied from `runs/exp-ablation-space-20261203/cost_accuracy.json`.
  Provides SEED/TUSL cost–accuracy curves and K/G/Fixed/Oracle values.
- `audit/decision-ledger-2026-12-03.md` — audit ledger used for the 21-event/18-root-cause counts
  (the plotting scripts currently hard-code those counts).

Radar constants (Uni-NTFM comparison values + local Ours) live in `../tools/paper_figures.py`.
Parameter and timing values live in `../scripts/regen_double_col_set.py` (and the single-column variant),
with provenance notes in `../README.md`.
