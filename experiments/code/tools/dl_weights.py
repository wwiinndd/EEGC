#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_weights.py — 下载并钉死冻结预训练 EEG 编码器权重（臂 D）。

原则（对齐 INV-016 / docs/ENVIRONMENT.md §2）：
  - **版本钉死**：先解析 HF `main` 的 commit sha，再按该 sha 下载；manifest 记录 revision。
  - **可复核**：每个文件记 sha256 + 字节数；`--offline` 只校验不联网。
  - **诚实标注**：manifest 写死预训练语料与**下游污染清单**（TUEG ⊃ TUAB/TUEV/TUSL/TUSZ；
    EEGPT 另含 SEED → 不能在 SEED 上评估）。这一条直接进论文脚注。

用法：
    .venv-dl/bin/python tools/dl_weights.py --model cbramod --out runs/<rid>
    .venv-dl/bin/python tools/dl_weights.py --model cbramod --out runs/<rid> --offline

产物：
    <out>/weights/<repo-slug>/{model.safetensors,config.json,README.md}
    <out>/weights_manifest.json      （schema: dl_weights/v1）
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

MODELS = {
    "cbramod": {
        "repo_id": "braindecode/cbramod-pretrained",
        "license": "BSD-3-Clause",
        "params_m": 4.0,
        "pretrain_corpus": "TUEG (Temple University Hospital EEG Corpus, >9,000 h)",
        "contaminated_tasks": ["TUAB", "TUEV", "TUSL", "TUSZ", "TUAR"],
        "note": "TUEG 含 TUAB/TUEV/TUSL 的原始 recordings；作者未声明排除下游 recordings",
    },
    "labram": {
        "repo_id": "braindecode/labram-pretrained",
        "license": "BSD-3-Clause",
        "params_m": 5.7,
        "pretrain_corpus": "约 2,500 h 公开 EEG（含 TUEG 与多个 BCI 数据集）",
        "contaminated_tasks": ["TUAB", "TUEV", "TUSL", "SEED"],
        "note": "需 10-20 导联名；bipolar 任务（TUEV/TUAB）能否映射需单独核对",
    },
    "eegpt": {
        "repo_id": "braindecode/eegpt-pretrained",
        "license": "BSD-3-Clause",
        "params_m": 25.0,
        "pretrain_corpus": "TUEG + OpenNeuro on004362/nm000172 + Wang2016 + SEED + M3CV",
        "contaminated_tasks": ["TUAB", "TUEV", "TUSL", "SEED"],
        "note": "固定 62 导 @256 Hz；基本只对 SEED 可用，而 SEED 又在其预训练语料里",
    },
}

WANT_FILES = ("model.safetensors", "config.json", "README.md")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(model: str, out: Path, offline: bool) -> dict:
    spec = MODELS[model]
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE

    slug = spec["repo_id"].replace("/", "__")
    dest = out / "weights" / slug
    dest.mkdir(parents=True, exist_ok=True)
    # 每个模型一份 manifest：同一 run 目录可同时放 CBraMod 与 LaBraM，互不覆盖
    manifest_path = out / f"weights_manifest_{model}.json"

    api = HfApi()
    if offline:
        if not manifest_path.exists():
            sys.exit(f"[dl_weights] --offline 但缺 {manifest_path}")
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if man["model"] != model:
            sys.exit(f"[dl_weights] manifest 的 model={man['model']} != {model}")
        for f in man["files"]:
            p = dest / f["name"]
            if not p.exists():
                sys.exit(f"[dl_weights] 缺文件 {p}")
            if sha256_file(p) != f["sha256"]:
                sys.exit(f"[dl_weights] sha256 不符 {p}")
        print(f"[dl_weights] offline 校验通过：{len(man['files'])} 个文件")
        return man

    info = api.model_info(spec["repo_id"])
    revision = info.sha
    files = []
    for name in WANT_FILES:
        try:
            path = hf_hub_download(
                repo_id=spec["repo_id"], filename=name, revision=revision,
                cache_dir=str(dest.parent), local_dir=None,
            )
        except Exception as e:  # noqa: BLE001
            if name == "README.md":
                print(f"[dl_weights] 跳过 {name}（{e}）", file=sys.stderr)
                continue
            raise
        src = Path(path)
        target = dest / name
        data = src.read_bytes()
        target.write_bytes(data)
        files.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(),
                      "bytes": len(data)})

    man = {
        "schema": "dl_weights/v1",
        "model": model,
        "repo_id": spec["repo_id"],
        "revision": revision,
        "license": spec["license"],
        "params_m": spec["params_m"],
        "pretrain_corpus": spec["pretrain_corpus"],
        "contaminated_tasks": spec["contaminated_tasks"],
        "contamination_note": spec["note"],
        "files": files,
        "hf_endpoint": __import__("os").environ.get("HF_ENDPOINT", "https://huggingface.co"),
        "hf_hub_cache": str(HF_HUB_CACHE),
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "local_dir": str(dest),
    }
    manifest_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"[dl_weights] {model} @ {revision[:12]} → {manifest_path}（{len(files)} 文件）")
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fetch(args.model, out, args.offline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
