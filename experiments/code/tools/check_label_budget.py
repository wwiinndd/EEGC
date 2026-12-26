#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_label_budget.py — 校验每个 process/v1 都有可机读的 labels 块（缺失即失败）。

用法：python3 tools/check_label_budget.py [--runs runs] [--write]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_budget import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
