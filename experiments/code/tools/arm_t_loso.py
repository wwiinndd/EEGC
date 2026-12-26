#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arm_t_loso.py — 臂 T 的 LOSO 评估（被试级，逐被试留一）。

与报告口径对齐：ADFTD 报告最佳 = 88 人 LOSO、1 s 段、被试级聚合。
做法：每个留出被试，用其余被试的段训练 head（固定 epochs），预测留出被试的所有段 →
**段概率按被试求均值** → 被试级 BA；可选 `--zsubj`（逐被试无标签 z，转导，必须声明）。

用法：
    .venv-dl/bin/python tools/arm_t_loso.py --tokens <dir> --space spaces/head/adftd-t0-v1.yaml \
      --plan-id p01 --out runs/<rid> [--zsubj] [--epochs 20] [--max-seg 200]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def main(argv=None) -> int:
    import torch
    import torch.nn as nn
    import yaml
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
    from sklearn.utils.class_weight import compute_class_weight

    from tools.heads import build_head

    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--space", required=True)
    ap.add_argument("--plan-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-seg", type=int, default=0, help="每被试最多用多少段（0=全部）")
    ap.add_argument("--zsubj", action="store_true", help="逐被试无标签 z（转导）")
    ap.add_argument("--seed", type=int, default=20261120)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed); torch.use_deterministic_algorithms(True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(Path(args.tokens) / "index.npz", allow_pickle=True)
    X = np.load(Path(args.tokens) / "tokens.npy", mmap_mode="r")
    y_raw = np.asarray(d["y"]).astype(int); classes = np.unique(y_raw); y = np.searchsorted(classes, y_raw)
    g = np.asarray(d["group"]).astype(str)
    plan = {p["id"]: p for p in yaml.safe_load(Path(args.space).read_text(encoding="utf-8"))["plans"]}[args.plan_id]
    epochs = args.epochs or plan["epochs"]
    subs = np.unique(g)
    rows = {s: np.where(g == s)[0] for s in subs}
    if args.max_seg:
        rows = {s: r[:args.max_seg] for s, r in rows.items()}

    def get(s):
        x = np.asarray(X[rows[s]]).astype(np.float32)
        if args.zsubj:
            mu = x.mean(axis=0, keepdims=True); sd = x.std(axis=0, keepdims=True) + 1e-6
            x = (x - mu) / sd
        return x

    cache = {s: get(s) for s in subs}
    def clf():
        return build_head(plan["head_template"], n_classes=len(classes),
                          hidden=plan.get("hidden", 128), dropout=plan.get("dropout", 0.1)).to(dev)
    preds, trues = [], []
    t0 = time.time()
    for i, held in enumerate(subs):
        tr_rows = [r for s in subs if s != held for r in range(len(cache[s]))]
        tr_x = np.concatenate([cache[s] for s in subs if s != held], axis=0)
        tr_y = np.concatenate([y[rows[s]] for s in subs if s != held])
        head = clf()
        opt = torch.optim.AdamW(head.parameters(), lr=plan["lr"], weight_decay=1e-4)
        cw = torch.tensor(compute_class_weight("balanced", classes=np.unique(tr_y), y=tr_y),
                          dtype=torch.float32, device=dev)
        loss_fn = nn.CrossEntropyLoss(weight=cw)
        rng = np.random.RandomState(args.seed + i)
        head.train()
        for ep in range(epochs):
            perm = rng.permutation(len(tr_x))
            for s0 in range(0, len(perm), args.batch):
                idx = perm[s0:s0 + args.batch]
                xb = torch.from_numpy(tr_x[idx]).to(dev); yb = torch.from_numpy(tr_y[idx]).to(dev)
                opt.zero_grad(set_to_none=True); loss = loss_fn(head(xb), yb)
                loss.backward(); opt.step()
        head.eval()
        with torch.inference_mode():
            prob = torch.softmax(head(torch.from_numpy(cache[held]).to(dev)), dim=1).cpu().numpy()
        preds.append(int(prob.mean(axis=0).argmax())); trues.append(int(y[rows[held][0]]))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(subs)} held-out done", flush=True)
    preds = classes[np.array(preds)]; trues = classes[np.array(trues)]
    res = {"schema": "arm_t_loso/v1", "tokens": str(args.tokens), "plan": plan,
           "zsubj": bool(args.zsubj), "epochs": epochs, "n_subjects": int(len(subs)),
           "balanced_accuracy": float(balanced_accuracy_score(trues, preds)),
           "recall_per_class": [float(recall_score(trues, preds, labels=[c], average="macro", zero_division=0)) for c in classes],
           "confusion": confusion_matrix(trues, preds, labels=list(classes)).tolist(),
           "elapsed_s": round(time.time() - t0, 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("balanced_accuracy", "n_subjects", "zsubj", "elapsed_s")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
