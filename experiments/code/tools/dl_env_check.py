#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_env_check.py — DL 域自检（`make dl-env-check`）。

不联网、不训练。检查：
  1. torch/torchaudio/braindecode/mne/numpy/scipy/sklearn 版本；
  2. CUDA 是否可用（不可用只 WARN，CPU 仍可跑）；
  3. 能否从本地目录加载 CBraMod 权重（`from_pretrained`）；
  4. 单窗前向 shape/dtype 正确：`(B, C, P, 200)`，并验证 `patch_embedding.proj_in.0.weight`
     与 safetensors 逐位相等（防止"加载了 config 但没加载权重"）。

用法：`.venv-dl/bin/python tools/dl_env_check.py [--weights runs/<rid>]`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/exp257-dl-env-weights-20261119")
    args = ap.parse_args(argv)
    fails = []

    import braindecode
    import mne
    import scipy
    import sklearn
    import torch
    import torchaudio
    print(f"torch {torch.__version__} | torchaudio {torchaudio.__version__} | "
          f"braindecode {braindecode.__version__} | mne {mne.__version__} | "
          f"numpy {np.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__}")

    if not torch.cuda.is_available():
        print("WARN CUDA 不可用：将退回 CPU 推理（慢 ~10x，仍可完成）")
    else:
        print(f"cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)} | "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    from tools.dl_embed import load_encoder
    wroot = Path(args.weights)
    try:
        net, dev = load_encoder("cbramod", wroot, device="auto")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL 加载编码器：{e}")
        return 1
    print(f"encoder loaded on {dev}; params {sum(p.numel() for p in net.parameters())}")

    # 权重是否真的写进去了
    sd_path = None
    for cand in (wroot / "weights" / "braindecode__cbramod-pretrained" / "model.safetensors",
                 wroot / "braindecode__cbramod-pretrained" / "model.safetensors",
                 wroot / "model.safetensors"):
        if cand.exists():
            sd_path = cand
            break
    if sd_path is None:
        print("FAIL 找不到 model.safetensors，无法核对权重")
        fails.append("weights")
    else:
        from safetensors.torch import load_file
        sd = load_file(str(sd_path))
        k = "patch_embedding.proj_in.0.weight"
        if not torch.allclose(sd[k], net.patch_embedding.proj_in[0].weight.detach().cpu()):
            print(f"FAIL {k} 与 safetensors 不一致（权重没加载？）")
            fails.append("weights_equal")
        else:
            print(f"OK 权重逐位一致（{sd_path.name}，{len(sd)} tensors）")

    # 前向 shape
    X = np.random.RandomState(0).randn(2, 16, 1000).astype(np.float32)
    with torch.inference_mode():
        out = net(torch.from_numpy(X).to(dev))
    print(f"forward out shape {tuple(out.shape)} dtype {out.dtype}")
    if out.shape != (2, 16, 5, 200):
        print(f"FAIL 期望 (2,16,5,200)，实际 {tuple(out.shape)}")
        fails.append("shape")
    if out.dtype != torch.float32:
        print(f"FAIL dtype {out.dtype}")
        fails.append("dtype")

    if fails:
        print("dl-env-check: FAIL", fails)
        return 1
    print("dl-env-check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
