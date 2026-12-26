#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_tokens.py — 把窗张量转成「冻结 backbone 的 token 缓存」（臂 T 的 T0 输入）。

为什么要 token 而不是 200 维池化（臂 D 的做法）：
  臂 D 在全通道上取均值 → 丢掉通道身份；臂 T 的 head 要能在**通道/时序 token** 上做注意力汇聚。

两种 token 形态（`--token-kind`）：
  - `chan`：CBraMod 的 (C, P, 200) 对 patch 维取均值 → (C, 200)（保留通道，最常用）；
  - `patch`：LaBraM 的 (P, 200)（该模型天然把通道混在一起，没有通道维）。

产物（目录）：
  tokens.npy        float16, (N, K, 200) 连续内存（memmap 训练用）
  index.npz         y / unit / split / group / offsets / K / token_kind / pooled
  meta.json         backbone/revision/pool/scale/sfreq/窗口数/校验信息

用法：
    .venv-dl/bin/python tools/dl_tokens.py --windows runs/exp258-dl-tuev-windows-20261119/win_index.npz \
        --weights runs/exp257-dl-env-weights-20261119 --model cbramod --kind chan \
        --out runs/exp310-dl-tuev-tokens-20261120
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.dl_embed import _apply_scale, _forward_labram, _weights_dir, load_encoder  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model", default="cbramod", choices=("cbramod", "labram"))
    ap.add_argument("--kind", default="chan", choices=("chan", "patch"))
    ap.add_argument("--scale", default="zscore", choices=("zscore", "microvolt", "x1e5"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--keep-patches", action="store_true",
                    help="保留 patch 维：token 形状 (C*P,200)，供 patch 时序卷积使用")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ch-names", default=None, help="labram 必需")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = np.load(args.windows, allow_pickle=True)
    files = [str(x) for x in idx["file_win_files"]]
    nwin = idx["file_nwin"].astype(int)
    y_all = np.asarray(idx["y"]).astype(np.int64)
    n_rows_all = len(y_all)
    # 逐行 unit / split / group：优先用逐行键，否则用逐文件键按 file_idx 展开
    if "unit" in idx:
        unit_all = np.asarray(idx["unit"])
    elif "file_idx" in idx:
        unit_all = np.asarray(idx["file_idx"]).astype(np.int64)
    else:
        unit_all = np.concatenate([np.full(n, i) for i, n in enumerate(nwin)])
    def per_row(key_row, key_file, unit):
        if key_row in idx:
            a = np.asarray(idx[key_row])
            return a if len(a) == n_rows_all else a[unit]
        a = np.asarray(idx[key_file])
        return a[unit]
    split = per_row("split", "file_splits", unit_all)
    group = per_row("group", "file_prefixes", unit_all)

    ch_names = [x.strip() for x in args.ch_names.split(",")] if args.ch_names else None
    net, dev = load_encoder(args.model, args.weights, device=args.device)
    n_total = int(sum(n for f, n in zip(files, nwin) if f))
    if args.limit:
        n_total = min(n_total, args.limit)

    # 先探测 K
    K = None
    t0 = time.time()
    with torch.inference_mode():
        for f, n in zip(files, nwin):
            if not f:
                continue
            W = np.load(f)
            if W.ndim == 2:
                W = W[None]
            xb = torch.from_numpy(_apply_scale(W[:1].astype(np.float32), args.scale)).to(dev)
            if args.model == "labram":
                tok = _forward_labram(net, xb, ch_names)       # (1, P, 200)
                K = int(tok.shape[1]) if args.kind == "patch" else None
                if args.kind == "chan":
                    raise ValueError("labram 没有通道维，请用 --kind patch")
            else:
                o = net(xb)                                     # (1, C, P, 200)
                K = int(o.shape[1]) if args.kind == "chan" else int(o.shape[2])
            break
    if K is None:
        print("FAIL 无法推断 K")
        return 1
    if args.keep_patches:
        f0, n0 = next(((f, n) for f, n in zip(files, nwin) if f), (None, 0))
        W0 = np.load(f0); W0 = W0[None] if W0.ndim == 2 else W0
        with torch.inference_mode():
            xb0 = torch.from_numpy(_apply_scale(W0[:min(4, len(W0))].astype(np.float32), args.scale)).to(dev)
            o0 = net(xb0)
        P = int(o0.shape[2]); K = int(o0.shape[1] * P)
        del W0, xb0, o0
    print(f"K={K} token_kind={args.kind} n_total={n_total} keep_patches={args.keep_patches}", flush=True)

    # 预分配 memmap（float16）
    tok_path = out / "tokens.npy"
    mm = np.lib.format.open_memmap(tok_path, mode="w+", dtype=np.float16, shape=(n_total, K, 200))
    pooled = np.empty((n_total, 200), dtype=np.float32)
    offsets = np.zeros(len(files) + 1, dtype=np.int64)
    row = 0
    with torch.inference_mode():
        for i, (f, n) in enumerate(zip(files, nwin)):
            offsets[i] = row
            if not f or row >= n_total:
                continue
            W = np.load(f)
            if W.ndim == 2:
                W = W[None]
            take = min(len(W), n, n_total - row)
            for s in range(0, take, args.batch):
                e = min(s + args.batch, take)
                xb = torch.from_numpy(_apply_scale(W[s:e].astype(np.float32), args.scale)).to(dev)
                if args.model == "labram":
                    tok = _forward_labram(net, xb, ch_names)                  # (B, P, 200)
                    arr = tok.detach().float().cpu().numpy()                  # (B,P,200)
                else:
                    o = net(xb)                                               # (B, C, P, 200)
                    if args.keep_patches:
                        arr = o.detach().float().cpu().numpy().reshape(len(xb), -1, 200)   # (B, C*P, 200)
                    else:
                        arr = o.detach().float().cpu().numpy()
                        arr = arr.mean(axis=2) if args.kind == "chan" else arr.mean(axis=1)
                mm[row + s:row + e] = arr.astype(np.float16)
                pooled[row + s:row + e] = arr.mean(axis=1)
            row += take
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(files)} files, rows {row}", flush=True)
    offsets[len(files)] = row
    mm.flush(); del mm

    # 以「已写入的 windows」为准重排 y/split/group/unit（保持与 tokens 行对齐）
    keep = np.zeros(len(y_all), dtype=bool)
    row = 0
    for i, n in enumerate(nwin):
        take = min(n, max(0, n_total - row))
        if take > 0:
            keep[row:row + take] = True
        row += take
    # 用文件边界更稳：直接按 offsets 重算每行来自哪个文件
    y_keep = np.asarray(idx["y"])[:row]
    np.savez_compressed(out / "index.npz",
                        y=y_keep, unit=unit_all[:row], split=split[:row], group=group[:row],
                        offsets=offsets, K=K, token_kind=args.kind, pooled=pooled[:row])
    meta = {
        "schema": "dl_tokens/v1", "model": args.model, "token_kind": args.kind,
        "scale": args.scale, "K": K, "n_rows": int(row),
        "weights_dir": str(_weights_dir(Path(args.weights), args.model)),
        "windows": str(args.windows),
        "windows_sha256": hashlib.sha256(Path(args.windows).read_bytes()).hexdigest(),
        "tokens_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": int(row), "K": K, "elapsed_s": meta["elapsed_s"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
