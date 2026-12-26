#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_ft.py — 臂 T 的 T1：解冻最后 k 个 transformer block + head（backbone 部分可训）。

与 T0 的区别：T0 只用缓存 token；T1 需要 backbone 前向+反向，所以直接读**窗张量**。
纪律：只读 train/val；test 只能由 `dl_score_test.py` 在用户逐数据集批准后评分。
确定性：CUBLAS_WORKSPACE_CONFIG=:16:8、固定 seed、deterministic algorithms。

用法：
    .venv-dl/bin/python tools/train_ft.py --windows runs/.../index.npz \
      --weights runs/exp257-dl-env-weights-20261119 --model cbramod \
      --space spaces/head/tuev-t0-v1.yaml --plan-id p01 --unfreeze 2 \
      --out runs/<rid> [--max-train 20000] [--epochs 5] [--batch 32] [--amp]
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
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_class_weight

    from tools.dl_embed import _apply_scale, _forward_labram, load_encoder
    from tools.heads import build_head, n_params

    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model", default="cbramod", choices=("cbramod", "labram"))
    ap.add_argument("--space", required=True)
    ap.add_argument("--plan-id", required=True)
    ap.add_argument("--unfreeze", type=int, required=True, help="解冻最后 k 个 block（k>=1）")
    ap.add_argument("--scale", default="zscore")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖 plan 的 epochs")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--ch-names", default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    plan = {p["id"]: p for p in yaml.safe_load(Path(args.space).read_text(encoding="utf-8"))["plans"]}[args.plan_id]
    epochs = args.epochs or plan["epochs"]

    idx = np.load(args.windows, allow_pickle=True)
    files = [str(x) for x in idx["file_win_files"]] if "file_win_files" in idx else None
    y_raw = np.asarray(idx["y"]).astype(int); classes = np.unique(y_raw)
    y = np.searchsorted(classes, y_raw)
    split = np.asarray(idx["split"]).astype(str)
    if split.ndim and len(split) != len(y):
        unit = np.asarray(idx["unit"]).astype(int)
        split = split[unit]
    group = np.asarray(idx["group"]) if "group" in idx else np.arange(len(y))
    if len(group) != len(y):
        group = group[np.asarray(idx["unit"]).astype(int)]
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

    net, dev = load_encoder(args.model, args.weights, device="auto")
    for p_ in net.parameters():
        p_.requires_grad_(False)
    blocks = list(net.encoder.layers) if hasattr(net, "encoder") else None
    if blocks is None:
        raise SystemExit("该 backbone 不支持 encoder.layers 解冻")
    for blk in blocks[-args.unfreeze:]:
        for p_ in blk.parameters():
            p_.requires_grad_(True)

    head = build_head(plan["head_template"], n_classes=len(classes),
                      hidden=plan.get("hidden", 128), dropout=plan.get("dropout", 0.1)).to(dev)
    params = [{"params": head.parameters(), "lr": plan["lr"]},
              {"params": [p_ for p_ in net.parameters() if p_.requires_grad_], "lr": args.lr_backbone}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    present = np.unique(y[tr])
    if len(present) < len(classes):
        cw = torch.ones(len(classes), dtype=torch.float32, device=dev)
    else:
        cw = torch.tensor(compute_class_weight("balanced", classes=present, y=y[tr]),
                          dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    scaler = torch.amp.GradScaler("cuda") if (args.amp and dev == "cuda") else None
    ch_names = [c.strip() for c in args.ch_names.split(",")] if args.ch_names else None

    def fwd(xb):
        if args.model == "labram":
            tok = _forward_labram(net, xb, ch_names)
        else:
            o = net(xb)                     # (B,C,P,200)
            tok = o.mean(dim=2)             # (B,C,200)
        return head(tok)

    def batches(rows, bs, rng=None):
        order = rows if rng is None else rng.permutation(rows)
        for s in range(0, len(order), bs):
            yield order[s:s + bs]

    if "file_idx" in idx:
        fidx = np.asarray(idx["file_idx"]).astype(int)
    elif "unit" in idx and "file_win_files" in idx and len(np.unique(np.asarray(idx["unit"]))) == len(np.asarray(idx["file_win_files"])):
        fidx = np.asarray(idx["unit"]).astype(int)   # 这些数据集的 unit 就是文件序号
    else:
        fidx = None
    if fidx is None or files is None:
        raise SystemExit("T1 需要 file_idx 与 file_win_files 指向的窗张量")
    rows_by_file = {i: np.where(fidx == i)[0] for i in np.unique(fidx)}
    is_train = np.zeros(len(y), dtype=bool); is_train[tr] = True
    train_files = [i for i, rr in rows_by_file.items() if is_train[rr].any()]
    Cache = {}

    def load_file(i):
        if i not in Cache:
            Cache[i] = np.load(files[i])
        return Cache[i]

    def forward_rows(rowidx):
        """按文件分组取窗，返回 (B, n_classes) 概率。"""
        out = []
        for i, rr in rows_by_file.items():
            sel = np.intersect1d(rowidx, rr, assume_unique=True)
            if len(sel) == 0:
                continue
            W = load_file(i)
            x = W[sel - rr[0]]
            if x.ndim == 2:
                x = x[None]
            xb = torch.from_numpy(_apply_scale(x.astype(np.float32), args.scale)).to(dev)
            out.append((sel, fwd(xb)))
        idx_all = np.concatenate([o[0] for o in out])
        prob = torch.cat([o[1] for o in out]).softmax(dim=1).cpu().numpy()
        order = np.argsort(idx_all)
        return prob[order]

    rng = np.random.RandomState(args.seed)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        net.train(); head.train()
        tot, n = 0.0, 0
        order_files = rng.permutation(train_files)
        step = 0
        for i in order_files:
            rr = rows_by_file[i][is_train[rows_by_file[i]]]
            if len(rr) == 0:
                continue
            W = load_file(i)
            for s0 in range(0, len(rr), args.batch):
                sel = rr[s0:s0 + args.batch]
                x = W[sel - rr[0]]
                if x.ndim == 2:
                    x = x[None]
                xb = torch.from_numpy(_apply_scale(x.astype(np.float32), args.scale)).to(dev)
                yb = torch.from_numpy(y[sel].astype(np.int64)).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=bool(scaler)):
                    loss = loss_fn(fwd(xb), yb)
                if scaler:
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                else:
                    loss.backward(); opt.step()
                tot += float(loss.detach()) * len(sel); n += len(sel)
                step += 1
                if step % 50 == 0:
                    print(f"  ep{ep+1} step{step} loss={tot/max(n,1):.4f}", flush=True)
        hist.append({"epoch": ep + 1, "train_loss": tot / max(n, 1)})
        print(f"epoch {ep + 1}/{epochs} loss={hist[-1]['train_loss']:.4f}", flush=True)
    net.eval()
    with torch.inference_mode():
        pred = forward_rows(va).argmax(1) if len(va) else np.array([])
    res = {"schema": "arm_t_ft/v1", "model": args.model, "unfreeze": args.unfreeze,
           "plan": plan, "epochs": hist, "head_params": int(n_params(head)),
           "n_train": int(len(tr)), "n_val": int(len(va)), "elapsed_s": round(time.time() - t0, 1),
           "classes": [int(c) for c in classes]}
    if len(va):
        res["val"] = {"balanced_accuracy": float(balanced_accuracy_score(classes[y[va]], classes[pred])),
                      "recall_per_class": [float(recall_score(classes[y[va]], classes[pred], labels=[c],
                                                              average="macro", zero_division=0)) for c in classes],
                      "confusion": confusion_matrix(classes[y[va]], classes[pred]).tolist()}
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k in ("model", "unfreeze", "head_params")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
