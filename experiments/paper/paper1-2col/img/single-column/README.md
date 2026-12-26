# Single-column readable figures

Figures are regenerated at ~3.6 in width with 7–10 pt fonts, so they remain legible at `\linewidth` in a one-column layout.

| File | Replaces | Note |
|---|---|---|
| `radar-single-task.{png,pdf}` | left panel of `fig-radar-pair` | all 13 single-task/fine-tuned baselines + Ours |
| `radar-multitask.{png,pdf}` | right panel of `fig-radar-pair` | 3 frozen linear-probe baselines + Ours |
| `model-params.{png,pdf}` | `fig12-model-params` | stacked/compact |
| `time-cost.{png,pdf}` | `fig09-time` | two rows |
| `ablation-cost.{png,pdf}` | `fig-ablation-cost` | SEED/TUSL stacked |
| `audit-errors.{png,pdf}` | `fig-audit-errors` | three stacked panels |
| `recall-range.{png,pdf}` | `figA1-recall-range` | single panel |
| `calibration.{png,pdf}` | `figA2-calibration` | single panel |
| `confusion-part1/2/3.{png,pdf}` | `figA3-confusion` | 3 datasets per file, 3 rows |

The radar was split into two figures and the 9-panel confusion matrix into three figures so that each can be read at single-column width.

Regenerate:

```bash
.venv/bin/python paper/paper1/scripts/regen_single_col_set.py
```
