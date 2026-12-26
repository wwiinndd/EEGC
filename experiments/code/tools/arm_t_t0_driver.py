#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arm_t_t0_driver.py — 臂 T 的 T0：逐数据集建 token 缓存 + 跑空间内 4 个 plan（单卡串行）。

纪律：一次只跑一个数据集（避免抢 GPU）；结果写 runs/<run>/<dataset>/<plan>/metrics.json，
汇总写 runs/<run>/summary.json。所有 plan 都报告，不挑最好。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv-dl" / "bin" / "python"

DATASETS = {
    "tuab":    dict(windows="runs/exp275-dl-tuab-windows-20261119/win_index.npz", max_train=60000, folds=3),
    "bcic2a":  dict(windows="runs/exp263-dl-bcic-windows-20261119/index.npz", max_train=0, folds=5),
    "adftd":   dict(windows="runs/exp264-dl-adftd-windows-20261119/index.npz", max_train=0, folds=5),
    "zyma":    dict(windows="runs/exp276-dl-zyma-windows-20261119/index.npz", max_train=0, folds=5),
    "hmc":     dict(windows="runs/exp280-dl-hmc-windows-20261119/index.npz", max_train=60000, folds=3),
    "tdbrain": dict(windows="runs/exp287-dl-tdbrain-windows-20261119/index.npz", max_train=0, folds=5),
    "tusl":    dict(windows="runs/exp291-dl-tusl-20261119/index.npz", max_train=0, folds=5),
    "seed":    dict(windows="runs/exp292-dl-seed-20261119/index.npz", max_train=30000, folds=3),
}
PLANS = ("p00", "p01", "p02", "p03")


def ensure_dev_split(tdir: Path, seed: int = 20261120) -> str:
    """给没有 val 的 token index 造一个**只用 train 组**的 dev val（不碰 test）。

    - 全是 'dev'（ADFTD）：先把全部标成 train，再按 group 分层切 20% 作 val；
    - 只有 train/test（TDBrain/SEED）：从 train 的 group 里分层切 20% 作 val。
    """
    idx = tdir / "index.npz"
    d = dict(np.load(idx, allow_pickle=True))
    split = np.asarray(d["split"]).astype(object)
    if "val" in set(split.tolist()):
        return "already"
    if set(split.tolist()) == {"dev"}:
        split[:] = "train"
    train_groups = np.unique(np.asarray(d["group"])[split == "train"])
    y = np.asarray(d["y"]).astype(int); g = np.asarray(d["group"])
    rng = np.random.RandomState(seed)
    val_groups = set()
    for c in np.unique(y[split == "train"]):
        cand = [gg for gg in train_groups
                if np.any((g == gg) & (split == "train") & (y == c))]
        cand = sorted(cand)
        k = max(1, int(round(len(cand) * 0.2)))
        val_groups.update(rng.choice(cand, size=k, replace=False).tolist())
    is_val = np.isin(g, list(val_groups)) & (split == "train")
    split[is_val] = "val"
    d["split"] = split.astype(str)
    np.savez_compressed(idx, **d)
    return f"carved val groups={len(val_groups)}"


def run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--weights", default="runs/exp257-dl-env-weights-20261119")
    ap.add_argument("--tokens-root", default=None)
    args = ap.parse_args(argv)
    out = ROOT / args.run
    out.mkdir(parents=True, exist_ok=True)
    troot = Path(args.tokens_root) if args.tokens_root else out / "tokens"
    summary = {}
    for key in [k.strip() for k in args.datasets.split(",") if k.strip()]:
        cfg = DATASETS[key]
        tdir = troot / key
        t0 = time.time()
        if not (tdir / "tokens.npy").exists():
            rc = run([str(PY), "tools/dl_tokens.py", "--windows", str(ROOT / cfg["windows"]),
                      "--weights", str(ROOT / args.weights), "--model", "cbramod", "--kind", "chan",
                      "--out", str(tdir), "--batch", "128"], out / f"{key}.tokens.log")
            if rc != 0:
                summary[key] = {"error": f"tokens rc={rc}"}
                continue
        carved = ensure_dev_split(tdir)
        per = {"dev_split": carved}
        for pid in PLANS:
            rc = run([str(PY), "tools/train_head.py", "--tokens", str(tdir),
                      "--space", str(ROOT / "spaces/head" / f"{key}-t0-v1.yaml"),
                      "--plan-id", pid, "--out", str(out / key / pid),
                      "--folds", str(cfg["folds"]), "--max-train", str(cfg["max_train"])],
                     out / f"{key}.{pid}.log")
            mpath = out / key / pid / "metrics.json"
            if rc == 0 and mpath.exists():
                m = json.loads(mpath.read_text(encoding="utf-8"))
                per[pid] = {"template": m["plan"]["head_template"],
                            "oof_ba": m["train_oof"]["balanced_accuracy"],
                            "val_ba": m.get("val", {}).get("balanced_accuracy"),
                            "params": m["head_params"]}
            else:
                per[pid] = {"error": f"rc={rc}"}
        summary[key] = {"elapsed_s": round(time.time() - t0, 1), "plans": per}
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
        print(key, json.dumps(per, ensure_ascii=False), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
