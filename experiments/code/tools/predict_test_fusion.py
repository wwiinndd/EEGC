#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""predict_test_fusion.py — 融合头（token 统计 ⊕ bandpower）的 test 一次性预测（冻结选型后）。

流程：train 上重训（固定 seed/超参）→ 预测 test → 写 predictions_test.jsonl + sha256 冻结文件；
只允许在 dev 选型冻结后运行一次。
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import torch, torch.nn as nn
    from sklearn.utils.class_weight import compute_class_weight
    a = argparse.ArgumentParser()
    a.add_argument("--tokens", required=True); a.add_argument("--windows", required=True)
    a.add_argument("--keys", default="X_bp80,X_se16,X_slope16,X_tot16")
    a.add_argument("--hidden", type=int, default=256); a.add_argument("--dropout", type=float, default=0.3)
    a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch", type=int, default=256); a.add_argument("--out", required=True)
    args = a.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261120)
    d = np.load(Path(args.tokens) / "index.npz", allow_pickle=True)
    X = np.load(Path(args.tokens) / "tokens.npy", mmap_mode="r")
    w = np.load(args.windows, allow_pickle=True)
    keys = [k.strip() for k in args.keys.split(",") if k.strip() in w]
    bp = np.concatenate([np.asarray(w[k], dtype=np.float32) for k in keys], axis=1)
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"]); tr = np.where(sp == "train")[0]; te = np.where(sp == "test")[0]
    T = np.asarray(X, dtype=np.float32)
    F = np.concatenate([T.mean(1), T.std(1), T.max(1), bp], axis=1)
    F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
    Xt = torch.from_numpy(F).float()
    net = nn.Sequential(nn.Linear(F.shape[1], args.hidden), nn.GELU(), nn.Dropout(args.dropout),
                        nn.Linear(args.hidden, args.hidden // 2), nn.GELU(), nn.Dropout(args.dropout),
                        nn.Linear(args.hidden // 2, len(cls))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    cw = torch.tensor(compute_class_weight("balanced", classes=np.unique(y[tr]), y=y[tr]), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=cw)
    rng = np.random.RandomState(20261120)
    for ep in range(args.epochs):
        net.train(); perm = rng.permutation(tr)
        for s in range(0, len(perm), args.batch):
            b = perm[s:s+args.batch]
            xb = Xt[b].to(dev); yb = torch.from_numpy(y[b]).to(dev)
            opt.zero_grad(set_to_none=True); loss = lossf(net(xb), yb); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode():
        logits = []
        for s in range(0, len(te), 1024):
            b = te[s:s+1024]
            logits.append(torch.softmax(net(Xt[b].to(dev)), 1).cpu().numpy())
    P = np.concatenate(logits)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    recs = [{"row": int(r), "y_true": int(cls[y[r]]), "prob": [float(v) for v in P[i]]} for i, r in enumerate(te)]
    txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n"
    (out / "predictions_test.jsonl").write_text(txt, encoding="utf-8")
    sha = hashlib.sha256(txt.encode()).hexdigest()
    (out / "test_freeze.json").write_text(json.dumps({"tokens": args.tokens, "windows": args.windows,
        "keys": keys, "n_test": int(len(te)), "sha256": sha,
        "authorized_by": "notes/test-auth-arm-t-2026-11-21.md"}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n_test": int(len(te)), "sha256": sha}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
