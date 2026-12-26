#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""aggregate_centered.py — 逐被试中心化 + 按 unit（文件/clip）均值聚合 token。

对齐报告口径里的「逐被试无标签 z/中心化 + file 级」。只用该被试自己的无标签窗口，
不用标签，属转导（需在台账声明）。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--center", default="subject", choices=("subject", "none"))
    ap.add_argument("--group-val-frac", type=float, default=0.0,
                    help=">0 时按 group 重新切 val（避免同被试跨 split 泄漏）")
    a = ap.parse_args(argv)
    src = Path(a.tokens); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(src / "index.npz", allow_pickle=True)
    X = np.load(src / "tokens.npy", mmap_mode="r")
    y = np.asarray(d["y"]).astype(int); unit = np.asarray(d["unit"]).astype(int)
    sp = np.asarray(d["split"]).astype(str); g = np.asarray(d["group"]).astype(str)
    Xf = np.asarray(X, dtype=np.float32)
    if a.center == "subject":
        for s in np.unique(g):
            m = g == s
            Xf[m] -= Xf[m].mean(axis=0, keepdims=True)
    uu = np.unique(unit)
    feats, ys, spv, gpv = [], [], [], []
    for u in uu:
        idx = np.where(unit == u)[0]
        feats.append(Xf[idx].mean(axis=0))
        ys.append(int(np.bincount(y[idx]).argmax()))
        spv.append(sp[idx][0]); gpv.append(g[idx][0])
    Xo = np.stack(feats).astype(np.float16)
    np.save(out / "tokens.npy", Xo)
    spv = np.array(spv)
    gpv = np.array(gpv)
    if a.group_val_frac > 0:
        rng = np.random.RandomState(20261120)
        uniq = np.unique(gpv[spv == "train"])
        vg = set(rng.choice(uniq, size=max(1, int(round(len(uniq) * a.group_val_frac))), replace=False).tolist())
        spv = np.where(np.isin(gpv, list(vg)), "val", np.where(spv == "train", "train", spv))
    np.savez_compressed(out / "index.npz", y=np.array(ys), unit=np.arange(len(uu)),
                        split=spv, group=gpv, K=Xo.shape[1],
                        token_kind=str(d["token_kind"]) if "token_kind" in d else "chan")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8")) if (src / "meta.json").exists() else {}
    meta.update({"aggregated_to": "unit", "center": a.center, "n_units": int(len(uu)),
                 "n_source_rows": int(len(y))})
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"units": int(len(uu)), "K": int(Xo.shape[1]), "center": a.center}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
