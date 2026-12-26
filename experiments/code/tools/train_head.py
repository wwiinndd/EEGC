#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_head.py — 臂 T 的 T0 训练器（只训 head，backbone 冻结在 token 缓存里）。

输入
----
- `--tokens <run dir>`：`tools/dl_tokens.py` 的产物（tokens.npy / index.npz / meta.json）
- `--plan <json>`：一条 head_plan（head_space 选出来的），字段见 `spaces/head/README.md`

纪律
----
- **只读 train/val**：test 行在训练器里被显式 mask 掉；test 评分只能由 `dl_score_test.py`（先冻结后评分）。
- 内层 CV：train 内按 `group`（患者/被试）分 5 折 → OOF BA；用于选型/报告，不用于早停到 test。
- 确定性：固定 seed + `torch.use_deterministic_algorithms(True)`；AMP 关闭（head 很小，无必要）。
- 产物：`epochs.jsonl`（每 epoch 的 train loss / val BA）、`predictions.jsonl`（train OOF + val）、
  `metrics.json`、`head_plan.json`、`timing.json`。

用法
----
    .venv-dl/bin/python tools/train_head.py --tokens runs/exp310-.../ --plan spaces/head/plans/tuev-p00.json \
        --out runs/exp311-train-tuev-t0-20261120
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")   # 确定性 + CUDA>=10.2 必需
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.heads import build_head, n_params  # noqa: E402


def metrics(y, p) -> dict:
    from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                                 confusion_matrix, f1_score, recall_score)
    return {
        "n": int(len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "cohen_kappa": float(cohen_kappa_score(y, p)),
        "weighted_f1": float(f1_score(y, p, average="weighted")),
        "recall_per_class": [float(recall_score(y, p, labels=[k], average="macro", zero_division=0))
                             for k in sorted(np.unique(y))],
        "confusion": confusion_matrix(y, p).tolist(),
    }


def load_tokens(tdir: Path):
    d = np.load(tdir / "index.npz", allow_pickle=True)
    X = np.load(tdir / "tokens.npy", mmap_mode="r")
    return d, X


def make_batches(idx: np.ndarray, batch: int, rng: np.random.RandomState | None = None):
    order = idx if rng is None else rng.permutation(idx)
    for s in range(0, len(order), batch):
        yield order[s:s + batch]


def fit_head(X, y, tr_idx, epochs, lr, batch, template, hidden, dropout, seed, class_weight):
    import torch
    import torch.nn as nn
    from sklearn.utils.class_weight import compute_class_weight

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = build_head(template, n_classes=int(len(np.unique(y))), hidden=hidden, dropout=dropout).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    cw = None
    if class_weight == "balanced":
        w = compute_class_weight("balanced", classes=np.unique(y), y=y)
        cw = torch.tensor(w, dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    rng = np.random.RandomState(seed)
    hist = []
    for ep in range(epochs):
        head.train()
        tot, n = 0.0, 0
        for bidx in make_batches(tr_idx, batch, rng):
            xb = torch.from_numpy(np.asarray(X[bidx], dtype=np.float32)).to(dev)
            yb = torch.from_numpy(y[bidx].astype(np.int64)).to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(bidx); n += len(bidx)
        hist.append({"epoch": ep + 1, "train_loss": tot / max(n, 1)})
    head.eval()
    return head, hist, dev


def predict(head, X, idx, dev, batch=256) -> np.ndarray:
    import torch
    outs = []
    with torch.inference_mode():
        for bidx in make_batches(idx, batch):
            xb = torch.from_numpy(np.asarray(X[bidx], dtype=np.float32)).to(dev)
            outs.append(torch.softmax(head(xb), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--plan", default=None, help="head_plan json（单条）")
    ap.add_argument("--space", default=None, help="head_space yaml（与 --plan-id 联用）")
    ap.add_argument("--plan-id", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0, help="只取 train 的前 N 行（冒烟用）")
    args = ap.parse_args(argv)

    from sklearn.model_selection import StratifiedGroupKFold

    tdir = Path(args.tokens)
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    else:
        if not (args.space and args.plan_id):
            raise SystemExit("需要 --plan，或 --space + --plan-id")
        import yaml
        space = yaml.safe_load(Path(args.space).read_text(encoding="utf-8"))
        plans = {p["id"]: p for p in space["plans"]}
        if args.plan_id not in plans:
            raise SystemExit(f"{args.space} 里没有 plan {args.plan_id}")
        plan = plans[args.plan_id]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    d, X = load_tokens(tdir)
    y_raw = np.asarray(d["y"]).astype(int)
    classes = np.unique(y_raw)
    y = np.searchsorted(classes, y_raw).astype(np.int64)   # 映射到 0..K-1（CE 要求）
    split = np.asarray(d["split"])
    group = np.asarray(d["group"])
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    if args.max_train and len(tr) > args.max_train:
        rng0 = np.random.RandomState(args.seed)
        parts = []
        for c in np.unique(y[tr]):
            idx_c = tr[y[tr] == c]
            k = max(1, int(round(len(idx_c) * args.max_train / len(tr))))
            parts.append(rng0.choice(idx_c, size=min(k, len(idx_c)), replace=False))
        tr = np.sort(np.concatenate(parts))

    tmpl = plan["head_template"]
    hp = plan.get("hidden", 128); dropout = plan.get("dropout", 0.1)
    lr = plan["lr"]; epochs = plan["epochs"]; batch = plan.get("batch", 64)
    cw = plan.get("class_weight", "balanced")

    # 内层 CV（train 内、按 group 分折）
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(tr), dtype=int)
    fold_scores = []
    for k, (a, b) in enumerate(skf.split(tr, y[tr], group[tr])):
        head, hist, dev = fit_head(X, y, tr[a], epochs, lr, batch, tmpl, hp, dropout,
                                   args.seed + k, cw)
        prob = predict(head, X, tr[b], dev)
        oof[b] = prob.argmax(axis=1)
        fold_scores.append(float((oof[b] == y[tr][b]).mean()))
        print(f"  fold {k + 1}/{args.folds} acc={fold_scores[-1]:.4f}", flush=True)

    # 全 train 重训（固定 epochs，不在 val 上早停）
    head, hist, dev = fit_head(X, y, tr, epochs, lr, batch, tmpl, hp, dropout, args.seed, cw)
    prob_tr = predict(head, X, tr, dev)
    prob_va = predict(head, X, va, dev) if len(va) else np.zeros((0, len(np.unique(y))))

    res = {
        "schema": "arm_t_train/v1",
        "tokens": str(tdir), "plan": plan,
        "head_params": int(n_params(head)),
        "n_train": int(len(tr)), "n_val": int(len(va)),
        "inner_cv": {"folds": args.folds, "fold_ba": fold_scores},
        "classes": [int(c) for c in classes],
        "train_oof": metrics(classes[y[tr]], classes[oof]),
        "epochs": hist,
        "elapsed_s": None,
    }
    if len(va):
        res["val"] = metrics(classes[y[va]], classes[prob_va.argmax(axis=1)])
    res["elapsed_s"] = round(time.time() - t0, 1)
    (out / "head_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "epochs.jsonl").open("w", encoding="utf-8") as f:
        for h in hist:
            f.write(json.dumps(h) + "\n")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for i, row in enumerate(tr):
            f.write(json.dumps({"split": "train_oof", "row": int(row), "y_true": int(classes[y[row]]),
                                "y_pred": int(classes[oof[i]]),
                                "prob": [round(float(p), 6) for p in prob_tr[i]]}) + "\n")
        for i, row in enumerate(va):
            f.write(json.dumps({"split": "val", "row": int(row), "y_true": int(classes[y[row]]),
                                "y_pred": int(classes[prob_va[i].argmax()]),
                                "prob": [round(float(p), 6) for p in prob_va[i]]}) + "\n")
    print(json.dumps({"train_oof_ba": res["train_oof"]["balanced_accuracy"],
                      "val_ba": res.get("val", {}).get("balanced_accuracy"),
                      "head_params": res["head_params"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
