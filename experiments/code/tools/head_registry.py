# -*- coding: utf-8 -*-
"""head_registry.py — 臂 T head 模板白名单（**不依赖 torch**，供门禁脚本导入）。

新增模板必须：在 `tools/heads.py` 实现、登记到这里、补 pytest、过人工 review。
"""
TEMPLATES = ("linear", "mlp2", "attn_pool_mlp", "conv1d_head", "mlp3", "mlp4", "resmlp3", "conv2", "gated_mlp", "spatial_cov", "channel_diff", "official_flat")
