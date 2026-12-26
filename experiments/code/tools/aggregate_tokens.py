#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""aggregate_tokens.py — 把段/窗级 token 聚合到「评测单位」（被试/文件/clip）。

为什么：ADFTD/TDBrain/Zyma/SEED 的主口径是**被试/文件/clip**级。T0 若在段级训练与评估，
数字与报告的最佳设置不同层、不可比。本工具按 `unit` 求均值，产出被试级 token 目录，
后续 `train_head.py --tokens <unit dir>` 即按单位训练与评估。

规则：
  - 每个 unit 的 token = 该 unit 内所有行的均值；
  - 标签：unit 内标签唯一时取该值，否则按多数（并记 inconsistent_units）；
  - split/group：取 unit 内的值（必须在同一 split/group 内，否则报错）。

用法：.venv-dl/bin/python tools/aggregate_tokens.py --tokens runs/<rid>/tokens/adftd --out runs/<rid>/tokens/adftd_unit
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    src = Path(args.tokens); out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(src / "index.npz", allow_pickle=True)
    X = np.load(src / "tokens.npy", mmap_mode="r")
    y = np.asarray(d["y"]).astype(int); unit = np.asarray(d["unit"]).astype(int)
    split = np.asarray(d["split"]).astype(str); group = np.asarray(d["group"]).astype(str)
    uu = np.unique(unit)
    feats, ys, sp, gp = [], [], [], []
    incons = 0
    for u in uu:
        idx = np.where(unit == u)[0]
        feats.append(np.asarray(X[idx]).astype(np.float32).mean(axis=0))
        vals, cnt = np.unique(y[idx], return_counts=True)
        if len(vals) > 1:
            incons += 1
        ys.append(int(vals[np.argmax(cnt)]))
        ss = np.unique(split[idx])
        gg = np.unique(group[idx])
        if len(ss) != 1:
            raise SystemExit(f"unit {u} 跨 split：{ss}")
        sp.append(ss[0]); gp.append(gg[0])
    Xo = np.stack(feats).astype(np.float16)
    np.save(out / "tokens.npy", Xo)
    np.savez_compressed(out / "index.npz", y=np.array(ys), unit=np.arange(len(uu)),
                        split=np.array(sp), group=np.array(gp),
                        offsets=np.array([0, len(uu)]), K=Xo.shape[1],
                        token_kind=str(d["token_kind"]),
                        pooled=Xo.astype(np.float32).mean(axis=1))
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    meta.update({"aggregated_to": "unit", "n_rows": int(len(uu)), "n_source_rows": int(len(y)),
                 "inconsistent_units": int(incons), "source": str(src)})
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"units": int(len(uu)), "K": int(Xo.shape[1]), "inconsistent_units": incons},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
