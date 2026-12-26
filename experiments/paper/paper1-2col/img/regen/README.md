# Regenerated data figures

New copies of the data-driven figures only. Schematic figures (`03-method/*.png`) are untouched.

| New file | Replaces | Data source |
|---|---|---|
| `radar-pair.{png,pdf}` | `05-results/fig-radar-pair.pdf` | `tools/paper_figures.py` (Uni-NTFM tables + local Ours) |
| `model-params.{png,pdf}` | `05-results/fig12-model-params.png` | `paper/paper1/scripts/fig08_params.py` |
| `time-cost.{png,pdf}` | `05-results/fig09-time.png` | `paper/paper1/scripts/fig09_cost.py` |
| `ablation-cost.{png,pdf}` | `05-results/fig-ablation-cost.png` | `runs/exp-ablation-space-20261203/cost_accuracy.json` |
| `audit-errors.{png,pdf}` | `05-results/fig-audit-errors.png` | `notes/decision-ledger-2026-12-03.md` |
| `recall-range.{png,pdf}` | `appendix/figA1-recall-range.png` | `runs/exp-metrics-full-20261126/*/metrics.json` |
| `calibration.{png,pdf}` | `appendix/figA2-calibration.png` | same |
| `confusion.{png,pdf}` | `appendix/figA3-confusion.png` | same (row-normalised confusion matrices) |

Regenerate with:

```bash
.venv/bin/python paper/paper1/scripts/regen_data_figures.py
```

Style: Times-family serif, 11–13 pt ticks/labels, compact figures, PNG at 300 dpi plus vector PDF.
