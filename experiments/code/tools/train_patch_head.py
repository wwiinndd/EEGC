#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_patch_head.py — patch 时序卷积 head（保留 patch 维的 token）。

输入 tokens.npy (N, K=C*P, 200)（channel-major，相邻 K 为同通道的相邻 patch）。
模型：逐 token Linear(200→h) → Conv1d(h→h,k=3)（沿 K，跨 patch 时序）→ GELU → 均值池化 → Linear(h,n)。
目的：验证非 DL 的"时序卷积 + 池化"先验在冻结 token 上是否优于均值/注意力池化。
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
    a.add_argument("--tokens", required=True); a.add_argument("--out", required=True)
    a.add_argument("--hidden", type=int, default=128); a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--lr", type=float, default=2e-3); a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch", type=int, default=64); a.add_argument("--folds", type=int, default=3)
    a.add_argument("--max-train", type=int, default=60000)
    args = a.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261120)
    d = np.load(Path(args.tokens) / "index.npz", allow_pickle=True)
    X = np.load(Path(args.tokens) / "tokens.npy", mmap_mode="r")
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"]); g = np.asarray(d["group"])
    tr = np.where(sp == "train")[0]; va = np.where(sp == "val")[0]
    if args.max_train and len(tr) > args.max_train:
        rng = np.random.RandomState(0); parts = []
        for c in np.unique(y[tr]):
            ic = tr[y[tr] == c]; k = max(1, int(round(len(ic) * args.max_train / len(tr))))
            parts.append(rng.choice(ic, size=min(k, len(ic)), replace=False))
        tr = np.sort(np.concatenate(parts))
    class Net(nn.Module):
        def __init__(self, k_in, n_cls):
            super().__init__()
            self.proj = nn.Linear(200, args.hidden)
            self.conv = nn.Conv1d(args.hidden, args.hidden, 3, padding=1)
            self.act = nn.GELU(); self.drop = nn.Dropout(args.dropout)
            self.fc = nn.Linear(args.hidden, n_cls)
        def forward(self, x):
            z = self.proj(x)                    # (B,K,h)
            z = self.conv(z.transpose(1, 2))    # (B,h,K)
            z = self.drop(self.act(z)).mean(dim=2)
            return self.fc(z)
    def fit(idx_tr, idx_va, seed):
        torch.manual_seed(seed)
        net = Net(X.shape[1], len(cls)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        cw = torch.tensor(compute_class_weight("balanced", classes=np.unique(y[idx_tr]), y=y[idx_tr]),
                          dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=cw)
        rng = np.random.RandomState(seed)
        for ep in range(args.epochs):
            net.train(); perm = rng.permutation(idx_tr)
            for s in range(0, len(perm), args.batch):
                b = perm[s:s+args.batch]
                xb = torch.from_numpy(np.asarray(X[b], dtype=np.float32)).to(dev)
                yb = torch.from_numpy(y[b]).to(dev)
                opt.zero_grad(set_to_none=True); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        net.eval()
        with torch.inference_mode():
            p = net(torch.from_numpy(np.asarray(X[idx_va], dtype=np.float32)).to(dev)).argmax(1).cpu().numpy()
        return p
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=20261120)
    oof = np.zeros(len(tr), dtype=int)
    for k, (a_, b_) in enumerate(skf.split(tr, y[tr], g[tr])):
        oof[b_] = fit(tr[a_], tr[b_], 20261120 + k)
    res = {"schema": "arm_t_patch_head/v1", "tokens": args.tokens, "K": int(X.shape[1]),
           "hidden": args.hidden, "train_oof": float(balanced_accuracy_score(y[tr], oof)), "n_train": int(len(tr))}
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
