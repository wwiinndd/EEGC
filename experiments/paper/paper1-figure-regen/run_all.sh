#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python scripts/regen_data_figures.py
python scripts/regen_single_col_set.py
python scripts/regen_double_col_set.py
echo "Figures written to output/regen, output/single-column, output/double-column"
