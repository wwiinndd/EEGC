#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_ft2.py — T2 全参数微调（CBraMod 全部解冻 + 官方 flatten-linear 头）。

配方（对齐常见 EEG foundation model 微调实践）：
  - 全参数解冻；backbone lr 2e-5、head lr 1e-3；AdamW wd 1e-4；
  - 线性 warmup（10%）+ cosine 衰减；AMP；按 step 调度；
  - 全局打乱 batch（窗已拼成 memmap，随机访问）；
  - 评估用 dev val（balanced accuracy），保存最好 epoch 的 state。

用法：.venv-dl/bin/python tools/train_ft2.py --data /data0/.../tuev_cat --weights <dir> \
        --out runs/tuev-t2 --epochs 10 --batch 64 --amp
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import torch, torch.nn as nn
    from sklearn.metrics import balanced_accuracy_score
    from tools.dl_embed import _apply_scale, load_encoder

    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True, help="concat 前缀（.npy 与 .index.npz）")
    a.add_argument("--weights", required=True)
    a.add_argument("--model", default="cbramod", choices=("cbramod", "labram"))
    a.add_argument("--out", required=True)
    a.add_argument("--epochs", type=int, default=10)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--lr-backbone", type=float, default=2e-5)
    a.add_argument("--lr-head", type=float, default=1e-3)
    a.add_argument("--wd", type=float, default=1e-4)
    a.add_argument("--warmup-frac", type=float, default=0.1)
    a.add_argument("--scale", default="zscore")
    a.add_argument("--amp", action="store_true")
    a.add_argument("--class-weight", default="balanced", choices=("none", "balanced"))
    a.add_argument("--max-train", type=int, default=0)
    a.add_argument("--seed", type=int, default=20261120)
    a.add_argument("--log-steps", type=int, default=0)
    a.add_argument("--head-dropout", type=float, default=0.0)
    a.add_argument("--patience", type=int, default=0, help=">0 时 val 连续 N epoch 不提升则早停")
    a.add_argument("--head-template", default="official", help="official=Flatten→Linear；或 heads.py 模板（conv2/gated_mlp/resmlp3/conv1d_head/linear）")
    a.add_argument("--head-hidden", type=int, default=128)
    a.add_argument("--label-smoothing", type=float, default=0.0)
    args = a.parse_args(argv)

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pre = Path(args.data)
    d = np.load(pre.with_suffix(".index.npz"), allow_pickle=True)
    X = np.load(pre.with_suffix(".npy"), mmap_mode="r")
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"])
    tr = np.where(sp == "train")[0]; va = np.where(sp == "val")[0]
    if args.max_train and len(tr) > args.max_train:
        rng = np.random.RandomState(0); parts = []
        for c in np.unique(y[tr]):
            ic = tr[y[tr] == c]; k = max(1, int(round(len(ic) * args.max_train / len(tr))))
            parts.append(rng.choice(ic, size=min(k, len(ic)), replace=False))
        tr = np.sort(np.concatenate(parts))

    net, dev = load_encoder(args.model, args.weights, device="auto")
    for p in net.parameters():
        p.requires_grad_(True)
    with torch.inference_mode():
        probe = torch.zeros(2, X.shape[1], X.shape[2], device=dev)
        o = net(probe)
    flat = int(np.prod(o.shape[1:]))
    from tools.heads import build_head
    if args.head_template == "official":
        head = nn.Sequential(nn.Dropout(args.head_dropout), nn.Linear(flat, len(cls))).to(dev)
        head_forward = lambda x: head(x.flatten(1))
    else:
        head = build_head(args.head_template, len(cls), args.head_hidden, args.head_dropout).to(dev)
        head_forward = lambda x: head(x.reshape(len(x), -1, x.shape[-1]))
    params = [{"params": net.parameters(), "lr": args.lr_backbone},
              {"params": head.parameters(), "lr": args.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=args.wd)
    steps_per_epoch = max(1, math.ceil(len(tr) / args.batch))
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup_frac))
    def lr_scale(step):
        if step < warm: return step / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    if args.class_weight == "balanced":
        from sklearn.utils.class_weight import compute_class_weight
        present = np.unique(y[tr])
        vals = compute_class_weight("balanced", classes=present, y=y[tr])
        cw = torch.ones(len(cls), dtype=torch.float32, device=dev)
        cw[torch.from_numpy(present).to(dev)] = torch.tensor(vals, dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=args.label_smoothing)
    else:
        lossf = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    # AMP 在 CBraMod（含 FFT/复数运算）上会导致 scaler 反复跳过 step（实测 loss 卡住），
    # 默认 fp32；--amp 改用 bf16 autocast（无 scaler）。
    bf16 = bool(args.amp and dev == "cuda")
    rng = np.random.RandomState(args.seed)
    hist, best, best_state, stale = [], -1.0, None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        net.train(); head.train()
        perm = rng.permutation(tr); tot, n = 0.0, 0
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            xb = torch.from_numpy(_apply_scale(np.asarray(X[b], dtype=np.float32), args.scale)).to(dev)
            yb = torch.from_numpy(y[b]).to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = head_forward(net(xb))
                loss = lossf(logits, yb)
            loss.backward(); opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b); n += len(b)
            if args.log_steps and (s // args.batch) % args.log_steps == 0:
                print(f"  ep{ep+1} step{s//args.batch} loss={float(loss.detach()):.4f} "
                      f"lr_b={opt.param_groups[0]['lr']:.2e}", flush=True)
        net.eval()
        preds = []
        with torch.inference_mode():
            for s in range(0, len(va), 256):
                b = va[s:s + 256]
                xb = torch.from_numpy(_apply_scale(np.asarray(X[b], dtype=np.float32), args.scale)).to(dev)
                preds.append(head_forward(net(xb)).argmax(1).cpu().numpy())
        pred = np.concatenate(preds) if preds else np.array([], dtype=int)
        ba = float(balanced_accuracy_score(y[va], pred)) if len(va) else float("nan")
        hist.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "val_ba": ba})
        print(json.dumps(hist[-1]), flush=True)
        if ba > best:
            best = ba
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_state.update({"__net__" + k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        else:
            stale += 1
        if args.patience and stale >= args.patience:
            print(f"early stop at epoch {ep+1} (best {best:.4f})", flush=True)
            break
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {"schema": "arm_t_t2/v1", "model": args.model, "epochs": hist,
           "best_val_ba": best, "n_train": int(len(tr)), "n_val": int(len(va)),
           "flat": flat, "elapsed_s": round(time.time() - t0, 1),
           "lr_backbone": args.lr_backbone, "lr_head": args.lr_head,
           "batch": args.batch, "amp": bool(args.amp), "classes": [int(c) for c in cls]}
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if best_state is not None:
        torch.save(best_state, out / "best_state.pt")
    print(json.dumps({"best_val_ba": best, "elapsed_s": res["elapsed_s"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
