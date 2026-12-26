# Paper 1 data-figure regeneration package

Standalone scripts + data for redrawing the data-driven figures.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Regenerate all

```bash
./run_all.sh
```

or individually:

```bash
python scripts/regen_data_figures.py
python scripts/regen_single_col_set.py
python scripts/regen_double_col_set.py
```

Outputs:

- `output/regen/` — first-pass compact versions
- `output/single-column/` — single-column versions (radar split in two; confusion split in three)
- `output/double-column/` — double-column versions (radar + all other wide figures)

## Data sources

- `data/metrics-full/<dataset>/metrics.json` — final BA, AUC, ECE, per-class recall, confusion matrices
- `data/ablation/cost_accuracy.json` — SEED/TUSL ablation cost–accuracy curves
- `data/audit/decision-ledger-2026-12-03.md` — audit counts (the scripts currently hard-code the 21-event/18-root-cause numbers from this ledger)
- `tools/paper_figures.py` — radar constants (Uni-NTFM tables + local Ours)
- `tools/plot_style.py` — font resolution and shared style

Schematic figures (`03-method/*.png`) are **not** included and are not regenerated.

## Fonts

`tools/plot_style.py` uses Times-family fonts from `assets/fonts/` if present. Without them it falls back to Nimbus Roman/Liberation Serif/DejaVu Serif.
