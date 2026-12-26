#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""predict_test.py — 冻结选型后在 test 上**一次性**预测（臂 T）。

流程：读 dev 空间/plan（选型已冻结）→ 在 train 上重训 → 预测 test → 写
predictions_test.jsonl 与 sha256；**本脚本只做一次**，重复运行会覆盖并需重新记录授权。
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import torch, yaml
    from tools.heads import build_head, n_params
    import torch.nn as nn
    from sklearn.utils.class_weight import compute_class_weight
    a = argparse.ArgumentParser()
    a.add_argument("--tokens", required=True)
    a.add_argument("--space", default=None)
    a.add_argument("--plan-id", default=None)
    a.add_argument("--plan", default=None)
    a.add_argument("--out", required=True)
    args = a.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261120)
    d = np.load(Path(args.tokens) / "index.npz", allow_pickle=True)
    X = np.load(Path(args.tokens) / "tokens.npy", mmap_mode="r")
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"]); tr = np.where(sp == "train")[0]; te = np.where(sp == "test")[0]
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    else:
        plan = {p["id"]: p for p in yaml.safe_load(Path(args.space).read_text(encoding="utf-8"))["plans"]}[args.plan_id]
    head = build_head(plan["head_template"], len(cls), plan.get("hidden", 128), plan.get("dropout", 0.1)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=plan["lr"], weight_decay=1e-4)
    cw = torch.tensor(compute_class_weight("balanced", classes=np.unique(y[tr]), y=y[tr]), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    def batches(rows, bs, rng=None, shuffle=True):
        order = rng.permutation(rows) if shuffle and rng is not None else rows
        for s in range(0, len(order), bs): yield order[s:s+bs]
    rng = np.random.RandomState(20261120)
    for ep in range(plan["epochs"]):
        head.train()
        for b in batches(tr, plan.get("batch", 64), rng):
            xb = torch.from_numpy(np.asarray(X[b], dtype=np.float32)).to(dev)
            yb = torch.from_numpy(y[b]).to(dev)
            opt.zero_grad(set_to_none=True); loss = loss_fn(head(xb), yb); loss.backward(); opt.step()
    head.eval()
    probs = []
    with torch.inference_mode():
        for b in batches(te, 256, shuffle=False):
            probs.append(torch.softmax(head(torch.from_numpy(np.asarray(X[b], dtype=np.float32)).to(dev)), 1).cpu().numpy())
    prob = np.concatenate(probs) if probs else np.zeros((0, len(cls)))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    recs = [{"row": int(r), "y_true": int(cls[y[r]]), "prob": [float(v) for v in prob[i]]} for i, r in enumerate(te)]
    txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n"
    (out / "predictions_test.jsonl").write_text(txt, encoding="utf-8")
    sha = hashlib.sha256(txt.encode()).hexdigest()
    (out / "test_freeze.json").write_text(json.dumps({"plan": plan, "tokens": str(args.tokens),
        "n_test": len(te), "sha256": sha, "authorized_by": "notes/test-auth-arm-t-2026-11-21.md"},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n_test": int(len(te)), "sha256": sha, "head_params": int(n_params(head))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
