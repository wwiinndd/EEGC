#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""head_search.py — 按 val 反馈「按需加/减层」的小型贪心搜索。

做法：从基线 plan（默认 conv1d）出发，依次尝试候选 head（更深/更宽/不同池化），
每次用 train_head 在 train 上训练、在 dev val 上评估：
  - val 提升 ≥ --min-gain → 接受，继续下一个更深的候选；
  - 连续 --patience 次不提升 → 停止（回退到当前最好）。
所有尝试都写入 search.json，可复现。
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_ = ROOT / ".venv-dl" / "bin" / "python"


CANDIDATES = [
    dict(id="c00", head_template="linear", hidden=64, dropout=0.0, lr=0.01, epochs=30, batch=256),
    dict(id="c01", head_template="conv1d_head", hidden=64, dropout=0.1, lr=0.003, epochs=30, batch=256),
    dict(id="c02", head_template="conv2", hidden=128, dropout=0.1, lr=0.002, epochs=30, batch=256),
    dict(id="c03", head_template="gated_mlp", hidden=256, dropout=0.2, lr=0.002, epochs=30, batch=256),
    dict(id="c04", head_template="resmlp3", hidden=256, dropout=0.2, lr=0.0015, epochs=30, batch=256),
    dict(id="c05", head_template="mlp3", hidden=256, dropout=0.2, lr=0.002, epochs=30, batch=256),
    dict(id="c06", head_template="mlp4", hidden=256, dropout=0.2, lr=0.0015, epochs=30, batch=256),
    dict(id="c07", head_template="conv2", hidden=192, dropout=0.2, lr=0.0015, epochs=30, batch=256),
    dict(id="c08", head_template="gated_mlp", hidden=384, dropout=0.3, lr=0.0015, epochs=30, batch=256),
]


def run_plan(tokens: str, space: str, plan: dict, out: Path, folds: int, max_train: int) -> float:
    pj = out / f"plan-{plan['id']}.json"
    out.mkdir(parents=True, exist_ok=True)
    pj.write_text(json.dumps(plan), encoding="utf-8")
    d = out / plan["id"]
    cmd = [str(PY_), str(ROOT / "tools/train_head.py"), "--tokens", tokens, "--plan", str(pj),
           "--out", str(d), "--folds", str(folds)]
    if max_train: cmd += ["--max-train", str(max_train)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return float("nan")
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    return float(m.get("val", {}).get("balanced_accuracy", float("nan")))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-train", type=int, default=60000)
    ap.add_argument("--min-gain", type=float, default=0.002)
    ap.add_argument("--patience", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hist, best, best_id, fails = [], -1.0, None, 0
    for plan in CANDIDATES:
        v = run_plan(a.tokens, "", plan, out, a.folds, a.max_train)
        rec = {"plan": plan, "val": v, "accepted": v >= best + a.min_gain}
        hist.append(rec)
        print(f"{plan['id']} {plan['head_template']}(h={plan['hidden']}) val={v:.4f} "
              f"{'ACCEPT' if rec['accepted'] else ''}", flush=True)
        if rec["accepted"]:
            best, best_id, fails = v, plan["id"], 0
        else:
            fails += 1
            if fails >= a.patience:
                break
    res = {"schema": "head_search/v1", "tokens": a.tokens, "history": hist,
           "best_plan": best_id, "best_val": best}
    (out / "search.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"best": best_id, "val": round(best, 4)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
