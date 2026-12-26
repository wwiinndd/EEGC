#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_fusion.py — 非 DL 先验 + DL 表示的融合头。

特征 = [token 通道均值(200), token 通道 std(200), token 通道 max(200)] ⊕ 手工 bandpower（默认 128 维）
分类器 = 2–3 层 MLP（Grouped CV，按 group 分折；只用 train/val，不碰 test）。

动机：手工 bandpower 在多个数据集上强于纯 token；这里检验"两者拼接"是否互补。
用法：.venv-dl/bin/python tools/train_fusion.py --tokens <dir> --windows <index.npz> --out <run> --folds 3
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import torch, torch.nn as nn
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_class_weight
    a = argparse.ArgumentParser()
    a.add_argument("--tokens", required=True); a.add_argument("--windows", required=True)
    a.add_argument("--keys", default="X_bp80,X_se16,X_slope16,X_tot16")
    a.add_argument("--hidden", type=int, default=256); a.add_argument("--dropout", type=float, default=0.3)
    a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch", type=int, default=256); a.add_argument("--folds", type=int, default=3)
    a.add_argument("--center", default="none", choices=("none", "subject"))
    a.add_argument("--out", required=True)
    args = a.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261120)
    d = np.load(Path(args.tokens) / "index.npz", allow_pickle=True)
    X = np.load(Path(args.tokens) / "tokens.npy", mmap_mode="r")
    w = np.load(args.windows, allow_pickle=True)
    keys = [k.strip() for k in args.keys.split(",") if k.strip() in w]
    bp = np.concatenate([np.asarray(w[k], dtype=np.float32) for k in keys], axis=1)
    assert len(bp) == len(d["y"]), (len(bp), len(d["y"]))
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"]); g = np.asarray(d["group"])
    tr = np.where(sp == "train")[0]; va = np.where(sp == "val")[0]
    T = np.asarray(X, dtype=np.float32)
    stat = np.concatenate([T.mean(1), T.std(1), T.max(1)], axis=1)
    F = np.concatenate([stat, bp], axis=1)
    print(f"features {F.shape}, bandpower {bp.shape[1]}, tokens {T.shape[1]}x{T.shape[2]}", flush=True)
    if args.center == "subject":
        for gg in np.unique(g):
            m = g == gg
            if m.sum() > 1:
                F[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-6)
    F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
    Xt = torch.from_numpy(F).float()
    def fit(idx_tr, idx_va, seed):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(F.shape[1], args.hidden), nn.GELU(), nn.Dropout(args.dropout),
                            nn.Linear(args.hidden, args.hidden // 2), nn.GELU(), nn.Dropout(args.dropout),
                            nn.Linear(args.hidden // 2, len(cls))).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        cw = torch.tensor(compute_class_weight("balanced", classes=np.unique(y[idx_tr]), y=y[idx_tr]),
                          dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=cw)
        rng = np.random.RandomState(seed)
        for ep in range(args.epochs):
            net.train(); perm = rng.permutation(idx_tr)
            for s in range(0, len(perm), args.batch):
                b = perm[s:s+args.batch]
                xb = Xt[b].to(dev); yb = torch.from_numpy(y[b]).to(dev)
                opt.zero_grad(set_to_none=True); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        net.eval()
        with torch.inference_mode():
            p = net(Xt[idx_va].to(dev)).argmax(1).cpu().numpy()
        return p
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=20261120)
    oof = np.zeros(len(tr), dtype=int)
    for k, (a_, b_) in enumerate(skf.split(tr, y[tr], g[tr])):
        oof[b_] = fit(tr[a_], tr[b_], 20261120 + k)
    res = {"schema": "arm_t_fusion/v1", "tokens": args.tokens, "windows": args.windows,
           "keys": keys, "n_features": int(F.shape[1]),
           "train_oof": float(balanced_accuracy_score(y[tr], oof)), "n_train": int(len(tr))}
    if len(va):
        pv = fit(tr, va, 20261120)
        res["val"] = {"balanced_accuracy": float(balanced_accuracy_score(y[va], pv)),
                      "confusion": confusion_matrix(y[va], pv).tolist()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"oof": round(res["train_oof"], 4), "val": round(res.get("val", {}).get("balanced_accuracy", 0), 4)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
