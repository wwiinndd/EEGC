#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""predict_test_t2.py — 用 T2 训练保存的 best_state.pt 做 test 一次性预测（冻结后只跑一次）。"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import torch, torch.nn as nn
    from tools.dl_embed import _apply_scale, load_encoder
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True); a.add_argument("--weights", required=True)
    a.add_argument("--state", required=True); a.add_argument("--out", required=True)
    a.add_argument("--batch", type=int, default=128); a.add_argument("--scale", default="zscore")
    args = a.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pre = Path(args.data)
    d = np.load(pre.with_suffix(".index.npz"), allow_pickle=True)
    X = np.load(pre.with_suffix(".npy"), mmap_mode="r")
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"]); te = np.where(sp == "test")[0]
    net, dev = load_encoder("cbramod", args.weights, device="auto")
    with torch.inference_mode():
        o = net(torch.zeros(2, X.shape[1], X.shape[2], device=dev))
    flat = int(np.prod(o.shape[1:]))
    head = nn.Linear(flat, len(cls)).to(dev)
    state = torch.load(args.state, map_location="cpu")
    head_sd = {k: v for k, v in state.items() if k in ("weight", "bias")}
    if not head_sd:
        head_sd = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
    net_sd = {k[len("__net__"):]: v for k, v in state.items() if k.startswith("__net__")}
    head.load_state_dict(head_sd); net.load_state_dict(net_sd)
    net.eval()
    P = []
    with torch.inference_mode():
        for s in range(0, len(te), args.batch):
            b = te[s:s + args.batch]
            xb = torch.from_numpy(_apply_scale(np.asarray(X[b], dtype=np.float32), args.scale)).to(dev)
            P.append(torch.softmax(head(net(xb).flatten(1)), 1).cpu().numpy())
    P = np.concatenate(P)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    recs = [{"row": int(r), "y_true": int(cls[y[r]]), "prob": [float(v) for v in P[i]]} for i, r in enumerate(te)]
    txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n"
    (out / "predictions_test.jsonl").write_text(txt, encoding="utf-8")
    sha = hashlib.sha256(txt.encode()).hexdigest()
    (out / "test_freeze.json").write_text(json.dumps({"data": str(pre), "state": str(args.state),
        "n_test": int(len(te)), "sha256": sha, "authorized_by": "notes/test-auth-arm-t-2026-11-21.md"},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n_test": int(len(te)), "sha256": sha}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
