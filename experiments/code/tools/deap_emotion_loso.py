#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deap_emotion_loso.py — EXP-060 预注册执行器（DEAP 32 被试 LOSO，valence 主端点）。

方法**冻结**在 `experiments/EXP-060-deap-valence-loso/items/frozen_method.json`；
预注册 `experiments/EXP-060-deap-valence-loso/prereg.yaml` 记录其 sha256。
本工具在跑之前校验 hash，跑完把 hash 写进 `loso.json`，保证“跑的就是冻结的那份”。

标签来源（2026-11-12 审计）：
  - python `.dat` 的 valence/arousal 标签有一部分被写成 `9−x`；
  - `.mat` 的 labels 与官方 `metadata_csv/participant_ratings.csv` 完全一致；
  - EEG 数据 `.dat` 与 `.mat` 逐被试逐元素相同。
  因此：**EEG 取 `.dat`，labels 取 `.mat`**。审计见
  `notes/deap-python-label-corruption-2026-11-12.md`。

用法（分析域环境）：
  .venv-analysis/bin/python tools/deap_emotion_loso.py \
      --prereg experiments/EXP-060-deap-valence-loso/prereg.yaml --check
  .venv-analysis/bin/python tools/deap_emotion_loso.py \
      --prereg experiments/EXP-060-deap-valence-loso/prereg.yaml \
      --run-dir runs/exp060-deap-valence-loso-$(date +%Y%m%d-%H%M%S)

纪律：
  - 每个 run 目录只允许产生一次 `loso.json`；重复执行需 `--force`（仅技术失败重跑，
    同一冻结配置），并在 `loso.json` 里留 `forced_rerun: true`；
  - 不读 E-test 子集、不碰 `data/subsets/deap-*-eval.json`；只用 32 个 `.dat` + `.mat`；
  - 主端点失败即负结果，不回调特征/标签/参数（见 34 §5）。

指标口径（34 §3）：
  - 主指标：held-out trial 池化 BA（ITT；本流程无弃权）；
  - CI：被试聚类 bootstrap（`tools/ci_subject_bootstrap.py` 口径，2000 次，seed 20261112）；
  - 并列：逐被试 BA、逐类 recall、coverage、kappa。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from primitives import bandpass_epochs  # noqa: E402
from tools.ci_subject_bootstrap import arm_block  # noqa: E402
from tools.deap_emotion_labels import (  # noqa: E402
    LABELERS,
    class_recall,
    cohen_kappa,
    pooled_ba,
)

SCHEMA_RESULT = "deap_emotion_loso/v1"
DIM_INDEX = {"valence": 0, "arousal": 1}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prereg(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 分析域环境应装有 pyyaml
        raise SystemExit("需要 pyyaml：用 .venv-analysis/bin/python 运行，或 pip install pyyaml") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"预注册不是 YAML 对象：{path}")
    return data


def load_method(prereg: dict, prereg_path: Path) -> tuple[dict, Path, str]:
    if prereg.get("status") != "frozen":
        raise SystemExit(f"预注册状态必须是 frozen，当前：{prereg.get('status')!r}")
    method_path = (prereg_path.parent / prereg["method_file"]).resolve()
    digest = sha256_file(method_path)
    expected = prereg.get("method_sha256")
    if digest != expected:
        raise SystemExit(
            "冻结方法 hash 不匹配：\n"
            f"  文件 {method_path}\n  实际 {digest}\n  预注册 {expected}\n"
            "改 frozen_method.json 必须同时重新预注册；否则不能跑。"
        )
    method = json.loads(method_path.read_text(encoding="utf-8"))
    return method, method_path, digest


def build_classifier(spec: dict):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegression

    kind = spec.get("type")
    params = dict(spec.get("params") or {})
    if kind == "logreg":
        allowed = {"max_iter", "class_weight", "C"}
        unknown = set(params) - allowed
        if unknown:
            raise SystemExit(f"logreg 参数超出冻结集：{sorted(unknown)}")
        return LogisticRegression(**params)
    if kind == "lda":
        allowed = {"solver", "shrinkage"}
        unknown = set(params) - allowed
        if unknown:
            raise SystemExit(f"lda 参数超出冻结集：{sorted(unknown)}")
        return LDA(**params)
    raise SystemExit(f"未知分类器：{kind}")


def extract_subject(dat_path: Path, mat_path: Path, method: dict) -> tuple["object", "object"]:
    import numpy as np
    from scipy.io import loadmat

    fcfg = method["features"]
    with open(dat_path, "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    start = int(fcfg["start_sample"])
    samples = int(fcfg["samples"])
    X_raw = np.asarray(d["data"], dtype=np.float64)[:, : int(fcfg["n_channels"]), start:start + samples]
    sfreq = float(fcfg["sfreq"])
    order = int(fcfg["filter_order"])
    per_band = []
    for band in fcfg["bands"]:  # 顺序即 frozen_method.json 的 bands 顺序
        filtered = bandpass_epochs(X_raw, sfreq, tuple(float(x) for x in band), order=order)
        per_band.append(np.log(np.var(filtered, axis=-1) + 1e-12))
    per_ch = np.stack(per_band, axis=1)  # (trials, bands, channels)
    band_mean = per_ch.mean(axis=2)
    idx = fcfg["channel_index"]
    alpha = int(fcfg["band_index"]["alpha"])
    beta = int(fcfg["band_index"]["beta"])
    dasm = per_ch[:, alpha, int(idx["F4"])] - per_ch[:, alpha, int(idx["F3"])]
    rasm = per_ch[:, beta, int(idx["F8"])] - per_ch[:, beta, int(idx["F7"])]
    X = np.concatenate([band_mean, dasm[:, None], rasm[:, None]], axis=1)

    # labels 只从 .mat 读（.dat 的 valence/arousal 有 9−x 缺陷）
    mat = loadmat(mat_path, variable_names=["labels"])
    ratings = np.asarray(mat["labels"], dtype=np.float64)[
        :, [DIM_INDEX["valence"], DIM_INDEX["arousal"]]
    ]
    return X, ratings


def build_dataset(method: dict, data_dir: Path, label_dir: Path, verbose: bool = True) -> dict:
    import numpy as np

    subjects = [f"s{i:02d}" for i in range(1, 33)]
    missing = [s for s in subjects if not (data_dir / f"{s}.dat").is_file() or not (label_dir / f"{s}.mat").is_file()]
    if missing:
        raise SystemExit(f"缺少 DEAP 文件：{data_dir} / {label_dir} 下 {missing}")

    Xs, ys = [], []
    for i, s in enumerate(subjects):
        X, ratings = extract_subject(data_dir / f"{s}.dat", label_dir / f"{s}.mat", method)
        Xs.append(X)
        ys.append(ratings)
        if verbose:
            print(f"  [{i + 1:02d}/32] {s}  X={X.shape} ratings={ratings.shape}", file=sys.stderr)
    return {"subjects": subjects, "X": Xs, "ratings": ys}


def run_arm(dataset: dict, arm: dict, method: dict) -> dict:
    import numpy as np

    subjects = dataset["subjects"]
    dim = DIM_INDEX[arm["dimension"]]
    labeler = LABELERS[arm["label_policy"]]
    clf_spec = method["classifiers"][arm["classifier"]]

    Xs, ys = [], []
    label_counts = {"n0": 0, "n1": 0, "excluded": 0}
    for X, ratings in zip(dataset["X"], dataset["ratings"]):
        labels = labeler(ratings[:, dim].tolist())
        keep = [i for i, y in enumerate(labels) if y is not None]
        label_counts["n0"] += sum(1 for i in keep if labels[i] == 0)
        label_counts["n1"] += sum(1 for i in keep if labels[i] == 1)
        label_counts["excluded"] += len(labels) - len(keep)
        Xs.append(X[keep])
        ys.append(np.asarray([labels[i] for i in keep], dtype=int))

    rows: list[dict] = []
    for target in range(len(subjects)):
        train_idx = [i for i in range(len(subjects)) if i != target]
        X_train = np.concatenate([Xs[i] for i in train_idx])
        y_train = np.concatenate([ys[i] for i in train_idx])
        clf = build_classifier(clf_spec)
        if len(set(y_train.tolist())) < 2:
            preds = np.zeros(len(ys[target]), dtype=int)
            decided = np.zeros(len(ys[target]), dtype=bool)
        else:
            clf.fit(X_train, y_train)
            preds = clf.predict(Xs[target])
            decided = np.ones(len(ys[target]), dtype=bool)
        scores = None
        if decided.all() and hasattr(clf, "predict_proba"):
            scores = clf.predict_proba(Xs[target])[:, 1]
        for j, (y, p) in enumerate(zip(ys[target].tolist(), preds.tolist())):
            rows.append({
                "trial_id": f"{subjects[target]}:t{j:02d}",
                "subject_id": subjects[target],
                "y_true": int(y),
                "y_pred": int(p),
                "decided": bool(decided[j]),
                "score": None if scores is None else round(float(scores[j]), 6),
            })

    point = pooled_ba(rows)
    per_subject = {}
    for s in subjects:
        sr = [r for r in rows if r["subject_id"] == s]
        per_subject[s] = {
            "n": len(sr),
            "ba": pooled_ba(sr),
            "recall_0": class_recall(sr, 0),
            "recall_1": class_recall(sr, 1),
            "coverage": sum(1 for r in sr if r["decided"]) / len(sr),
        }
    boot = arm_block(rows, ["0", "1"], 2000, "20261112", arm["id"])
    return {
        "id": arm["id"],
        "role": arm["role"],
        "dimension": arm["dimension"],
        "label_policy": arm["label_policy"],
        "classifier": arm["classifier"],
        "n": len(rows),
        "n_subjects": len(subjects),
        "labels": label_counts,
        "pooled_ba": point,
        "ci95": boot["ci95"],
        "ci_method": boot["ci_method"],
        "n_boot": boot["n_boot"],
        "n_boot_dropped": boot["n_boot_dropped"],
        "coverage": sum(1 for r in rows if r["decided"]) / len(rows),
        "recall_0": class_recall(rows, 0),
        "recall_1": class_recall(rows, 1),
        "kappa": cohen_kappa(rows),
        "per_subject": per_subject,
        "per_subject_ba_mean": float(np.mean([v["ba"] for v in per_subject.values() if v["ba"] is not None])),
        "per_subject_ba_std": float(np.std([v["ba"] for v in per_subject.values() if v["ba"] is not None])),
        "predictions": rows,
    }


def decision(primary: dict, prereg: dict) -> dict:
    rule = prereg["decision"]
    lo = primary["ci95"][0] if primary["ci95"] else None
    threshold = float(rule["threshold"])
    success = lo is not None and lo > threshold
    return {
        "primary_arm": primary["id"],
        "rule": f"ci95_lower > {threshold}",
        "ci95_lower": lo,
        "success": bool(success),
        "interpretation": rule["if_success"] if success else rule["if_fail"],
    }


def write_markdown(path: Path, result: dict) -> None:
    lines = [
        "# EXP-060 · DEAP 32 被试 LOSO（预注册 A，valence 主端点）",
        "",
        f"> 预注册：`{result['prereg']['path']}`（sha256 `{result['prereg']['sha256'][:12]}…`）",
        f"> 冻结方法：`{result['method']['path']}`（sha256 `{result['method']['sha256'][:12]}…`）",
        "> 状态：**新协议（不是 EXP-057 E-test 的确认）**；labels 来自 `.mat`（.dat 有 9−x 缺陷）。",
        "",
        "| arm | 角色 | 维度 | 标签 | 分类器 | n | BA | 95% CI | coverage | κ |",
        "|---|---|---|---|---|---:|---:|---|---:|---:|",
    ]
    for arm in result["arms"]:
        ci = arm["ci95"]
        ci_s = "null" if not ci else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
        lines.append(
            f"| `{arm['id']}` | {arm['role']} | {arm['dimension']} | {arm['label_policy']} | "
            f"{arm['classifier']} | {arm['n']} | {arm['pooled_ba']:.4f} | {ci_s} | "
            f"{arm['coverage']:.3f} | {arm['kappa']:.4f} |"
        )
    lines += [
        "",
        f"**主端点判定**：{result['decision']['rule']} → "
        f"{'PASS' if result['decision']['success'] else 'FAIL'}"
        f"（CI 下界 {result['decision']['ci95_lower']:.4f}，阈值 {result['decision']['rule'].split('> ')[-1]}）",
        "",
        f"解读：{result['decision']['interpretation']}",
        "",
        "## 标签计数",
        "",
        "| arm | n0 | n1 | 排除 |",
        "|---|---:|---:|---:|",
    ]
    for arm in result["arms"]:
        lines.append(f"| `{arm['id']}` | {arm['labels']['n0']} | {arm['labels']['n1']} | {arm['labels']['excluded']} |")
    lines += [
        "",
        "## 逐被试 BA",
        "",
        "| 被试 | " + " | ".join(f"`{a['id']}`" for a in result["arms"]) + " |",
        "|---|" + "---:|" * len(result["arms"]),
    ]
    for s in result["data"]["subjects"]:
        cells = []
        for a in result["arms"]:
            v = a["per_subject"][s]["ba"]
            cells.append("null" if v is None else f"{v:.3f}")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 边界",
        "",
        "- 这是**新协议**：s25–s32 已被 EXP-057 E-test 使用，s01–s24 参与过方法/主端点选择；",
        "  因此本结果不是对 EXP-057 的确认，也不能写成 held-out 确认；",
        "- EXP-057 的 DEAP E-test 用的是损坏 `.dat` 标签，其结果本身不可作为证据；",
        "- `subject_median` 臂用目标被试自己的评分分布定义标签，不是严格 zero-shot（34 §4.2）；",
        "- 主端点失败即接受负结论，不回调特征/标签/参数。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-060 DEAP 32 被试 LOSO（冻结方法，valence 主端点）")
    ap.add_argument("--prereg", default=str(ROOT / "experiments/EXP-060-deap-valence-loso/prereg.yaml"))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--check", action="store_true", help="只校验预注册/hash/数据文件，不跑模型")
    ap.add_argument("--force", action="store_true", help="仅技术失败重跑；会在结果里标记")
    ap.add_argument("--no-hash-data", action="store_true", help="结果不记录 64 个数据文件 sha256（默认记录）")
    args = ap.parse_args(argv)

    prereg_path = Path(args.prereg).resolve()
    if not prereg_path.is_file():
        print(f"输入错误：预注册不存在：{prereg_path}", file=sys.stderr)
        return 2
    prereg = load_prereg(prereg_path)
    method, method_path, method_digest = load_method(prereg, prereg_path)

    data_dir = Path(prereg["data"]["dir"])
    label_dir = Path(prereg["data"]["label_dir"])
    subjects = [f"s{i:02d}" for i in range(1, 33)]
    missing = [
        s for s in subjects
        if not (data_dir / f"{s}.dat").is_file() or not (label_dir / f"{s}.mat").is_file()
    ]
    arms = method["arms"]

    if args.check:
        print(f"prereg: {prereg_path} (status={prereg['status']})")
        print(f"method: {method_path} sha256={method_digest}")
        print(f"data:   {data_dir}  labels: {label_dir} ({method['data']['labels_source']})")
        print(f"        subjects={len(subjects)} missing={len(missing)}")
        print("arms:")
        for arm in arms:
            print(f"  - {arm['id']}: {arm['dimension']} / {arm['label_policy']} / {arm['classifier']} ({arm['role']})")
        if missing:
            print(f"FAIL：缺少 {len(missing)} 个文件：{missing}")
            return 1
        print("SUMMARY: PASS — 预注册、冻结 hash、数据文件齐全")
        return 0

    if not args.run_dir:
        print("输入错误：需要 --run-dir（或先用 --check）", file=sys.stderr)
        return 2
    if missing:
        print(f"输入错误：缺少 DEAP 文件 {missing}", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    result_path = run_dir / "loso.json"
    if result_path.exists() and not args.force:
        print(
            f"拒绝执行：{result_path} 已存在。预注册要求只跑一次；"
            "如确属技术失败重跑，用 --force（同一冻结配置）。",
            file=sys.stderr,
        )
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"提取特征：{len(subjects)} 被试（60 s × 32 导 × 5 频带；labels 取自 .mat）…", file=sys.stderr)
    dataset = build_dataset(method, data_dir, label_dir)

    results = []
    for arm in arms:
        print(f"跑 arm {arm['id']} …", file=sys.stderr)
        results.append(run_arm(dataset, arm, method))

    primary = next((r for r in results if r["role"] == "primary"), None)
    if primary is None:
        print("输入错误：冻结方法里没有 primary arm", file=sys.stderr)
        return 2

    for r in results:
        pred_path = run_dir / f"predictions_{r['id']}.jsonl"
        with open(pred_path, "w", encoding="utf-8", newline="\n") as f:
            for row in r.pop("predictions"):
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    data_files = None
    if not args.no_hash_data:
        data_files = {
            s: {
                "dat_sha256": sha256_file(data_dir / f"{s}.dat"),
                "mat_sha256": sha256_file(label_dir / f"{s}.mat"),
            }
            for s in subjects
        }

    result = {
        "schema": SCHEMA_RESULT,
        "experiment": prereg["experiment"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "prereg": {"path": str(prereg_path), "sha256": sha256_file(prereg_path)},
        "method": {"path": str(method_path), "sha256": method_digest},
        "data": {
            "dir": str(data_dir),
            "label_dir": str(label_dir),
            "labels_source": method["data"]["labels_source"],
            "label_audit": "notes/deap-python-label-corruption-2026-11-12.md",
            "subjects": subjects,
            "n_subjects": len(subjects),
            "sfreq": method["features"]["sfreq"],
            "samples_per_trial": method["features"]["samples"],
            "e_test_used": False,
            "files": data_files,
        },
        "forced_rerun": bool(args.force),
        "arms": results,
        "decision": decision(primary, prereg),
        "exposure": prereg["exposure"],
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(run_dir / "loso.md", result)

    d = result["decision"]
    print(
        f"SUMMARY: {primary['id']} BA={primary['pooled_ba']:.4f} "
        f"CI95=[{primary['ci95'][0]:.4f},{primary['ci95'][1]:.4f}] → "
        f"{'PASS' if d['success'] else 'FAIL'}；结果 {result_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
