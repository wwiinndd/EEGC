# Double-column figure set

All figures are designed for `figure*`/`\textwidth`, with enlarged fonts and tight spacing.

| File | Notes |
|---|---|
| `radar-pair` | all methods, two radar panels, double-column |
| `model-params` | horizontal 13-row scale plot |
| `time-cost` | two panels side by side |
| `ablation-cost` | two panels side by side |
| `audit-errors` | three panels side by side |
| `recall-range` | single wide panel |
| `calibration` | single wide panel |
| `confusion` | 3×3 matrices, double-column |

Regenerate:

```bash
.venv/bin/python paper/paper1/scripts/regen_double_col_set.py
```
