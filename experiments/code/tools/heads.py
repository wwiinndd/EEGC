#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""heads.py — 臂 T 的「小型微调层」模板表（T0/T1 共用）。

设计约束（与 `docs/analagent/38-arm-d-representation.md` §7 一致）：
  - 输入是冻结 backbone 的 **token 矩阵** `(B, K, 200)`（K = 通道数或 patch 数）；
  - 模板全部 ≤ 5 万参数、无 batch norm、无数据相关初始化，**确定性**；
  - 新增模板必须登记在 `TEMPLATES`，并走人工 review 闸（`make head-template-check`）。

模板：
  - `linear`：对 K 取均值 → Linear(200, n_classes)
  - `mlp2`：均值 → Linear(200,h) → GELU → Dropout → Linear(h,n)
  - `attn_pool_mlp`：每 token 打分 → softmax 加权 → MLP（对 K 无假设）
  - `conv1d_head`：把 token 当序列 → Conv1d(200→h,k=3) → GELU → 均值池化 → Linear
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tools.head_registry import TEMPLATES  # noqa: E402  （无 torch 依赖，门禁脚本也用）


class MeanLinear(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(200, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B,K,200)
        return self.fc(x.mean(dim=1))


class MeanMLP(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(200, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.mean(dim=1))


class AttnPoolMLP(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.score = nn.Linear(200, 1)
        self.net = nn.Sequential(
            nn.Linear(200, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)      # (B,K)
        z = (x * w.unsqueeze(-1)).sum(dim=1)                     # (B,200)
        return self.net(z)


class Conv1dHead(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(200, hidden, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:         # (B,K,200)
        z = x.transpose(1, 2)                                   # (B,200,K)
        z = self.drop(self.act(self.conv(z)))                   # (B,h,K)
        z = z.mean(dim=2)                                       # (B,h)
        return self.fc(z)


class DeepMLP(nn.Module):
    """2–4 层 MLP（宽度逐层减半），对 K 取均值。depth=3/4 由模板名决定。"""

    def __init__(self, n_classes: int, hidden: int = 256, dropout: float = 0.2, depth: int = 3):
        super().__init__()
        widths = [hidden]
        for _ in range(depth - 2):
            widths.append(max(32, widths[-1] // 2))
        layers, d = [], 200
        for w in widths:
            layers += [nn.Linear(d, w), nn.GELU(), nn.Dropout(dropout)]
            d = w
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.mean(dim=1))


class ResMLP(nn.Module):
    """均值 → Linear(200,h) → 2 个残差块 → Linear(h,n)。"""

    def __init__(self, n_classes: int, hidden: int = 256, dropout: float = 0.2, blocks: int = 2):
        super().__init__()
        self.inp = nn.Linear(200, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, hidden))
            for _ in range(blocks)])
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x):
        z = self.inp(x.mean(dim=1))
        for b in self.blocks:
            z = z + b(z)
        return self.out(z)


class Conv2Head(nn.Module):
    """两层 Conv1d（token 当序列），kernel=3，均值池化。"""

    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(200, hidden, 3, padding=1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(), nn.Dropout(dropout))
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        z = self.net(x.transpose(1, 2)).mean(dim=2)
        return self.fc(z)


class GatedMLP(nn.Module):
    """concat[mean, max] → 2 层 MLP（同时用均值和峰值信息）。"""

    def __init__(self, n_classes: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(400, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes))

    def forward(self, x):
        z = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=1)
        return self.net(z)


class SpatialCovHead(nn.Module):
    """非 DL 先验：通道间协方差（空间信息）。token (B,K,200) → C=K×K 上三角 → MLP。"""

    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(200)
        self.proj = None
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(4096, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        z = self.norm(x)
        z = z - z.mean(dim=1, keepdim=True)
        c = torch.matmul(z, z.transpose(1, 2)) / z.shape[-1]     # (B,K,K)
        b, k, _ = c.shape
        iu = torch.triu_indices(k, k, offset=0)
        f = c[:, iu[0], iu[1]]                                   # (B, K*(K+1)/2)
        if self.mlp[1].in_features != f.shape[1]:
            self.mlp[1] = nn.Linear(f.shape[1], self.mlp[1].out_features).to(f.device)
        return self.mlp(f)


class ChannelDiffHead(nn.Module):
    """非 DL 先验：相邻/全对通道差（双极思想）。token (B,K,200) → K(K-1)/2 维 → MLP。"""

    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(4096, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        b, k, _ = x.shape
        iu = torch.triu_indices(k, k, offset=1)
        d = (x[:, iu[0]] - x[:, iu[1]]).abs().mean(dim=-1)       # (B, K(K-1)/2)
        if self.mlp[1].in_features != d.shape[1]:
            self.mlp[1] = nn.Linear(d.shape[1], self.mlp[1].out_features).to(d.device)
        return self.mlp(d)

class OfficialFlatHead(nn.Module):
    """复现 CBraMod 官方任务头：Flatten 后接单个 Linear（无池化、无隐层）。

    官方 `final_layer = Sequential(Flatten(), Linear(flat_dim, n_outputs))`；
    这里对 token (B,K,200) 做 flatten → Linear(K*200, n)，可加 dropout 作正则。
    """

    def __init__(self, n_classes: int, hidden: int = 3200, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.fc(self.drop(x).flatten(1))

_CLASSES = {"linear": MeanLinear, "mlp2": MeanMLP,
            "attn_pool_mlp": AttnPoolMLP, "conv1d_head": Conv1dHead,
            "mlp3": lambda **kw: DeepMLP(depth=3, **kw),
            "mlp4": lambda **kw: DeepMLP(depth=4, **kw),
            "resmlp3": lambda **kw: ResMLP(**kw),
            "conv2": Conv2Head,
            "gated_mlp": GatedMLP,
            "spatial_cov": SpatialCovHead,
            "channel_diff": ChannelDiffHead,
            "official_flat": OfficialFlatHead}


def build_head(template: str, n_classes: int, hidden: int = 128, dropout: float = 0.1) -> nn.Module:
    if template not in _CLASSES:
        raise ValueError(f"未登记的 head 模板 {template!r}；允许：{sorted(_CLASSES)}")
    return _CLASSES[template](n_classes=n_classes, hidden=hidden, dropout=dropout)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())