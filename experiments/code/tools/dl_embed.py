#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_embed.py — 冻结预训练 EEG 编码器提特征（臂 D：固定表示）。

契约
----
输入窗张量 `X`：`(N, C, T)`，**必须是 200 Hz**（各数据集切窗脚本已统一到 200 Hz），
`T` 为 200 的整数倍（CBraMod patch=200 采样=1 s）；不是整数倍时按 pad 处理并告警。

输出嵌入：默认 `--pool mean` → `(N, 200)`（对 patch 维与通道维取均值）。
**禁止默认展开** `C×P×200`（54 万窗会到 ~246 GB），展开只在 `mean_chan/mean_patch` 诊断时用。

缩放（`--scale`）——必须审计，不能猜：
  braindecode 的 CBraMod/Labram 前向**不做任何输入缩放**（源码核实），官方下游口径需自定。
  - `zscore`（默认）：逐窗逐导去均值除标准差（幅度信息丢失，但对静息/事件任务最稳）
  - `microvolt`：视为已是 µV，仅做 `x * 1e-4` 到 ~O(1)（LaBraM 系官方口径）
  - `x1e5`：视为 V，乘 1e5 到 µV 量级
  三者在小样本上各跑一次线性探针，选 BA 最高者并写入 meta；这是 sanity ①。

用法
----
    # 1) 提特征
    .venv-dl/bin/python tools/dl_embed.py --windows runs/<rid>/win_tuev.npz \
        --weights runs/<rid> --out runs/<rid>/features_dl_tuev.npz --pool mean --scale zscore

    # 2) 确定性校验（同 seed 两次，比较嵌入字节 sha256）
    .venv-dl/bin/python tools/dl_embed.py --windows ... --weights ... \
        --out /tmp/a.npz --check-determinism

产物：`<out>` npz（X_emb/y/subject/file_idx/split/n_win 原样透传）+ `<out>.meta.json`。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "cbramod"
POOL_MODES = ("mean", "mean_std", "mean_chan", "mean_patch")
SCALES = ("zscore", "microvolt", "x1e5")


# --------------------------------------------------------------------------- #
# 编码器加载
# --------------------------------------------------------------------------- #
def _weights_dir(weights_root: Path, model: str) -> Path | None:
    """weights_root 可以是 run 目录（含 weights/<slug>/）或直接是权重目录。"""
    slug = {"cbramod": "braindecode__cbramod-pretrained",
            "labram": "braindecode__labram-pretrained",
            "eegpt": "braindecode__eegpt-pretrained"}[model]
    for cand in (weights_root / "weights" / slug, weights_root / slug, weights_root):
        if (cand / "config.json").exists():
            return cand
    return None


def load_encoder(model: str = DEFAULT_MODEL, weights_root: str | Path | None = None,
                 device: str = "auto", random_init: bool = False):
    """加载冻结编码器。random_init=True 时不加载权重（同架构对照）。"""
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if model == "cbramod":
        from braindecode.models import CBraMod
        cls = CBraMod
    elif model == "labram":
        from braindecode.models import Labram
        cls = Labram
    elif model == "eegpt":
        from braindecode.models import EEGPT
        cls = EEGPT
    else:
        raise ValueError(f"未知模型 {model}")

    if model == "labram":
        # LaBraM 的接口是 forward(return_features=True) → dict(features, cls_token)，
        # 没有 return_encoder_output；随机初始化对照用 n_outputs=2 的默认构造。
        if random_init:
            net = cls(n_chans=19, n_times=800, n_outputs=2, sfreq=200,
                      input_window_seconds=4.0)
        else:
            if weights_root is None:
                raise ValueError("需要 weights_root（runs/<rid>）来定位本地权重")
            wdir = _weights_dir(Path(weights_root), model)
            if wdir is None:
                raise FileNotFoundError(f"在 {weights_root} 下找不到 {model} 权重")
            net = cls.from_pretrained(str(wdir))
        net = net.to(device); net.eval()
        for p_ in net.parameters():
            p_.requires_grad_(False)
        return net, device
    if random_init:
        net = cls(n_chans=None, n_times=None, n_outputs=None, return_encoder_output=True,
                  sfreq=200, input_window_seconds=None)
    else:
        if weights_root is None:
            raise ValueError("需要 weights_root（runs/<rid>）来定位本地权重")
        wdir = _weights_dir(Path(weights_root), model)
        if wdir is None:
            raise FileNotFoundError(f"在 {weights_root} 下找不到 {model} 权重（先跑 dl_weights.py）")
        net = cls.from_pretrained(str(wdir), return_encoder_output=True)
    net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, device


# --------------------------------------------------------------------------- #
# 前向 + 池化
# --------------------------------------------------------------------------- #
def _apply_scale(x: np.ndarray, scale: str) -> np.ndarray:
    # 防御：float16 窗里可能有溢出成 inf 的样本（SEED 部分窗实测），统一压成有限值
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if scale == "zscore":
        mu = x.mean(axis=-1, keepdims=True)
        sd = x.std(axis=-1, keepdims=True) + 1e-6
        return (x - mu) / sd
    if scale == "microvolt":
        return x * 1e-4
    if scale == "x1e5":
        return x * 1e5
    raise ValueError(scale)


def _pool(out, mode: str):
    """out: (B, C, P, D) → np.ndarray。"""
    x = out.detach().float().cpu().numpy()
    if mode == "mean":
        return x.mean(axis=(1, 2))                       # (B, D)
    if mode == "mean_std":
        m = x.mean(axis=(1, 2))                          # (B, D)
        s = x.mean(axis=2).std(axis=1)                   # (B, D) 通道间离散度
        return np.concatenate([m, s], axis=1)            # (B, 2D)
    if mode == "mean_chan":
        return x.mean(axis=2).reshape(x.shape[0], -1)    # (B, C*D)
    if mode == "mean_patch":
        return x.mean(axis=1).reshape(x.shape[0], -1)    # (B, P*D)
    raise ValueError(mode)


def _forward_labram(net, xb, ch_names):
    out = net(xb, return_features=True, ch_names=ch_names)
    return out["features"]          # (B, n_patch, emb)


def embed_array(net, X: np.ndarray, device: str, batch: int = 64,
                pool: str = "mean", scale: str = "zscore",
                verbose: bool = True, model: str = "cbramod",
                ch_names: list[str] | None = None) -> np.ndarray:
    import torch

    n, c, t = X.shape
    if t % 200 != 0:
        raise ValueError(f"T={t} 不是 200 的整数倍（CBraMod patch=200 采样）")
    feats = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, n, batch):
            xb = _apply_scale(X[i:i + batch], scale).astype(np.float32)
            xb = torch.from_numpy(xb).to(device, non_blocking=True)
            if model == "labram":
                if ch_names is None:
                    raise ValueError("labram 需要 --ch-names")
                tok = _forward_labram(net, xb, ch_names)   # (B, P, D)
                feats.append(tok.mean(dim=1).detach().float().cpu().numpy())
            else:
                out = net(xb)                              # (B, C, P, D)
                feats.append(_pool(out, pool))
            if verbose and (i // batch) % 50 == 0:
                done = min(i + batch, n)
                print(f"  [embed] {done}/{n} 窗  {time.time() - t0:.1f}s", flush=True)
    F = np.concatenate(feats, axis=0)
    if verbose:
        print(f"  [embed] done N={n} dim={F.shape[1]} {time.time() - t0:.1f}s", flush=True)
    return F


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _split_npz(d: np.lib.npyio.NpzFile) -> tuple[np.ndarray, dict]:
    """取出窗张量 X，其余字段原样透传（y/subject/file_idx/split/n_win...）。"""
    if "X" not in d:
        raise KeyError(f"窗文件缺 'X'，现有键：{list(d.keys())}")
    meta = {}
    for k in d.keys():
        if k == "X":
            continue
        meta[k] = d[k]
    return d["X"], meta


def run(windows: Path, weights: Path | None, out: Path, model: str = DEFAULT_MODEL,
        pool: str = "mean", scale: str = "zscore", batch: int = 64,
        device: str = "auto", random_init: bool = False,
        limit: int | None = None, verbose: bool = True,
        ch_names: list[str] | None = None) -> dict:
    d = np.load(windows, allow_pickle=True)
    X, extra = _split_npz(d)
    if limit:
        X = X[:limit]
        extra = {k: v[:limit] if hasattr(v, "__len__") and len(v) == len(d["X"]) else v
                 for k, v in extra.items()}
    net, dev = load_encoder(model, weights, device=device, random_init=random_init)
    t0 = time.time()
    F = embed_array(net, X, dev, batch=batch, pool=pool, scale=scale, verbose=verbose,
                    model=model, ch_names=ch_names)
    dt_s = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"X_emb": F.astype(np.float32)}
    payload.update({k: v for k, v in extra.items()})
    np.savez_compressed(out, **payload)
    meta = {
        "schema": "dl_embed/v1",
        "model": model,
        "random_init": bool(random_init),
        "weights_root": str(weights) if weights else None,
        "pool": pool,
        "scale": scale,
        "batch": batch,
        "ch_names": ch_names,
        "device": dev,
        "n_windows": int(F.shape[0]),
        "dim": int(F.shape[1]),
        "n_chans": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "embed_seconds": round(dt_s, 2),
        "torch": __import__("torch").__version__,
        "braindecode": __import__("braindecode").__version__,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "emb_sha256": hashlib.sha256(F.astype(np.float32).tobytes()).hexdigest(),
        "windows_npz": str(windows),
        "windows_sha256": hashlib.sha256(Path(windows).read_bytes()).hexdigest(),
    }
    Path(str(out) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def run_from_win_files(index: Path, weights: Path | None, out: Path,
                       model: str = DEFAULT_MODEL, pool: str = "mean",
                       scale: str = "zscore", batch: int = 64,
                       device: str = "auto", random_init: bool = False,
                       limit: int | None = None, verbose: bool = True,
                       ch_names: list[str] | None = None) -> dict:
    """流式版本：index npz 里用 `file_win_files` 指向逐文件的窗张量 npy。

    约定 index 键：`file_win_files`（每文件一个 npy，路径；空串表示跳过）、`file_nwin`。
    其余键（y/file_idx/file_splits/...）原样透传到输出。
    """
    d = np.load(index, allow_pickle=True)
    win_files = [str(x) for x in d["file_win_files"]]
    nwin = [int(x) for x in d["file_nwin"]]
    extra = {k: d[k] for k in d.keys() if k not in ("file_win_files",)}
    net, dev = load_encoder(model, weights, device=device, random_init=random_init)
    t0 = time.time()
    feats, used = [], []
    done = 0
    total = sum(n for n, f in zip(nwin, win_files) if f)
    for f, n in zip(win_files, nwin):
        if not f:
            continue
        if limit is not None and done >= limit:
            break
        X = np.load(f)
        if X.dtype == np.float16:
            X = X.astype(np.float32)
        k = n if limit is None else min(n, limit - done)
        F = embed_array(net, X[:k], dev, batch=batch, pool=pool, scale=scale,
                        verbose=False, model=model, ch_names=ch_names)
        feats.append(F)
        used.append(k)
        done += k
        if verbose:
            print(f"  [embed] file {len(used)}  {done}/{total} 窗  "
                  f"{time.time() - t0:.1f}s", flush=True)
    F = np.concatenate(feats, axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"X_emb": F.astype(np.float32)}
    for k, v in extra.items():
        if hasattr(v, "__len__") and getattr(v, "ndim", 1) == 1 and len(v) == len(d["y"]):
            payload[k] = v[:F.shape[0]] if limit is not None else v
        else:
            payload[k] = v
    np.savez_compressed(out, **payload)
    meta = {
        "schema": "dl_embed/v1",
        "mode": "streamed_from_win_files",
        "model": model,
        "random_init": bool(random_init),
        "weights_root": str(weights) if weights else None,
        "pool": pool,
        "scale": scale,
        "batch": batch,
        "ch_names": ch_names,
        "device": dev,
        "n_windows": int(F.shape[0]),
        "dim": int(F.shape[1]),
        "n_files_used": len(used),
        "n_files_total": len(win_files),
        "embed_seconds": round(time.time() - t0, 2),
        "torch": __import__("torch").__version__,
        "braindecode": __import__("braindecode").__version__,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "emb_sha256": hashlib.sha256(F.astype(np.float32).tobytes()).hexdigest(),
        "index_npz": str(index),
        "index_sha256": hashlib.sha256(Path(index).read_bytes()).hexdigest(),
    }
    Path(str(out) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def _chn(args):
    return [x.strip() for x in args.ch_names.split(",")] if getattr(args, "ch_names", None) else None


def _dispatch(windows: Path, weights: Path | None, out: Path, args, verbose: bool) -> dict:
    keys = set(np.load(windows, allow_pickle=True).keys())
    if "X" in keys:
        return run(windows, weights, out, model=args.model, pool=args.pool,
                   scale=args.scale, batch=args.batch, device=args.device,
                   random_init=args.random_init, limit=args.limit, verbose=verbose,
                   ch_names=_chn(args))
    if "file_win_files" in keys:
        return run_from_win_files(windows, weights, out, model=args.model,
                                  pool=args.pool, scale=args.scale, batch=args.batch,
                                  device=args.device, random_init=args.random_init,
                                  limit=args.limit, verbose=verbose, ch_names=_chn(args))
    raise KeyError(f"{windows} 既没有 'X' 也没有 'file_win_files'：{sorted(keys)[:12]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="窗张量 npz（键 X, (N,C,T) @200Hz）")
    ap.add_argument("--weights", default=None, help="runs/<rid>（含 weights/<slug>/）")
    ap.add_argument("--out", required=True, help="输出 npz")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pool", default="mean", choices=POOL_MODES)
    ap.add_argument("--scale", default="zscore", choices=SCALES)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--ch-names", default=None,
                    help="LaBraM 必需：逗号分隔的通道名（大小写不敏感匹配 10-20 表）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-determinism", action="store_true",
                    help="跑两遍并比较嵌入 sha256；不一致则非零退出")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    import torch
    torch.manual_seed(args.seed)
    if args.check_determinism:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    verbose = not args.quiet
    m1 = _dispatch(Path(args.windows), Path(args.weights) if args.weights else None,
                   Path(args.out), args, verbose)
    if args.check_determinism:
        out2 = Path(str(args.out) + ".run2.npz")
        m2 = _dispatch(Path(args.windows), Path(args.weights) if args.weights else None,
                       out2, args, False)
        ok = m1["emb_sha256"] == m2["emb_sha256"]
        print(f"[determinism] {'PASS' if ok else 'FAIL'}  {m1['emb_sha256'][:16]} vs {m2['emb_sha256'][:16]}")
        out2.unlink(missing_ok=True)
        Path(str(out2) + ".meta.json").unlink(missing_ok=True)
        if not ok:
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
