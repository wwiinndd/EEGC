#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_r_multi_rules_v2.py — 臂 R 多分类求值器 v2（`r_multiclass_v2`，通道无关优先）。

模型
----
- 通道无关轴：`z_bal` = 全通道平均 log power 的频带差（YAML `evaluator.global_features.spectral_balance`，
  例如 gamma−alpha、beta2−alpha），只用频带名，不用任何电极名；
- 不对称轴：`z_v` = curated 对称电极对的 (logp_left − logp_right)，仅当 `use_asymmetry=1`；
- 打分：s_pos = ua·sign·z_v + w·a_pos·z_bal；s_neg = −ua·sign·z_v + w·a_neg·z_bal；
  s_neu = −ua·|z_v| + w·a_neu·z_bal；argmax；top1−top2 < margin 弃权；
- 校准：band ∈ {alpha,beta2}（仅不对称用）、ua ∈ {0,1}、sign ∈ {−1,+1}、w ∈ {0,0.5,1,2}、
  margin 网格；全部只在训练折 inner LOSO 内选，测试折不参与。ua=0 时完全通道无关。

数据：manifest → X；每 trial 每通道每频带 log variance（DE 等价代理）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from primitives import bandpass_epochs  # noqa: E402
from subset_any import load_subset_any  # noqa: E402
from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def die(m: str) -> None:
    raise SystemExit(f"E_R_MULTI_V2: {m}")


def channel_names(manifest: Path) -> list[str]:
    m = json.loads(Path(manifest).read_text(encoding="utf-8"))
    doc = yaml.safe_load((ROOT / "data" / "dataset_task_map.yaml").read_text(encoding="utf-8"))
    for ds in doc.get("datasets", []):
        if ds.get("id") == m.get("dataset_id"):
            names = (ds.get("channels") or {}).get("names") or []
            if not names:
                die(f"{m.get('dataset_id')} 缺 channels.names")
            return list(names)
    die(f"task map 没有 {m.get('dataset_id')}")


def band_feats(X: np.ndarray, sfreq: float, bands: dict[str, tuple[float, float]]) -> np.ndarray:
    out = []
    for b in bands:
        lo, hi = bands[b]
        out.append(np.log(np.var(bandpass_epochs(X, sfreq, (lo, hi)), axis=-1) + 1e-12))
    return np.stack(out, axis=1)  # (n, n_bands, C)


def ba_itt(y_true: np.ndarray, y_pred: list[str | None], classes: list[str]) -> float | None:
    vals = []
    for c in classes:
        mask = y_true == c
        if not mask.any():
            continue
        vals.append(float(np.mean([p == c for p, m in zip(y_pred, mask) if m])))
    return float(np.mean(vals)) if vals else None


def zstats(v: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = v[mask].mean(axis=0)
    sd = v[mask].std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def score_all(z_v, z_bal, sign, w, ua, axis):
    s = np.zeros((len(z_v), 3))
    vp = ua * sign * z_v
    s[:, 0] = -vp + w * float(axis["negative"]) * z_bal
    s[:, 1] = -ua * np.abs(z_v) + w * float(axis["neutral"]) * z_bal
    s[:, 2] = vp + w * float(axis["positive"]) * z_bal
    idx = np.argmax(s, axis=1)
    part = np.partition(s, -2, axis=1)
    margin = part[:, -1] - part[:, -2]
    # ua=0 时 positive 与 negative 的分数恒等：正负 valence 不可识别 → 并列即弃权，
    # 绝不默认落到 negative（v2 审查 V1）。
    tie = (ua == 0) & (np.abs(s[:, 0] - s[:, 2]) < 1e-12) & (idx != 1)
    return s, idx, margin, tie


def labels_from(idx, margin, thr, classes, tie=None):
    out = []
    for j, (i, m) in enumerate(zip(idx, margin)):
        if tie is not None and bool(tie[j]):
            out.append(None)
        else:
            out.append(classes[int(i)] if m >= thr else None)
    return out


def binary_block(preds, classes):
    """中性 vs 情绪 检测（独立决策规则，不是 3 类的折叠）：neutral 为 top → neutral，否则 emotional；
    覆盖恒为 1，BA 在全部 trial 上算。用于说明“无通道名时只能做中性检测”。"""
    if not preds:
        return {"n": 0, "balanced_accuracy": None}
    vals = []
    for c in ("neutral", "emotional"):
        ys = [p["y_true"] for p in preds if (p["y_true"] == "neutral") == (c == "neutral")]
        if not ys:
            continue
        vals.append(float(np.mean([(p["binary_y_pred"] == c) for p in preds
                                   if (p["y_true"] == "neutral") == (c == "neutral")])))
    return {"n": len(preds), "decision": "neutral_if_neutral_top_else_emotional",
            "balanced_accuracy": float(np.mean(vals)) if vals else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="臂 R 多分类求值器 v2（通道无关优先）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--test-manifest", default=None)
    ap.add_argument("--outer-fold", type=int, default=None)
    args = ap.parse_args(argv)

    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    ev = rules.get("evaluator") or {}
    if ev.get("kind") != "r_multiclass_v2":
        die(f"evaluator.kind 必须是 r_multiclass_v2，实际 {ev.get('kind')!r}")
    cal = ev["calibration"]
    bands_named = {b: tuple(float(x) for x in rng)
                   for b, rng in (ev["features"]["band_ranges_hz"]).items()}
    if (ev["features"].get("per_channel") or "log_variance") != "log_variance":
        die("本求值器只实现 features.per_channel=log_variance")
    if ev.get("scoring", {}).get("neutral_abs_valence", True) is not True:
        die("本求值器只实现 scoring.neutral_abs_valence=true")
    declared_bands = list(ev["features"].get("bands") or bands_named)
    if sorted(declared_bands) != sorted(bands_named):
        die(f"features.bands 与 band_ranges_hz 的键不一致：{declared_bands} vs {list(bands_named)}")
    asym_bands = list(cal["band"]["allowed"])
    for b in asym_bands:
        if b not in bands_named:
            die(f"calibration.band 引用了未定义频带 {b}")
    signals = [float(x) for x in cal["valence_sign"]["allowed"]]
    uas = [int(x) for x in cal["use_asymmetry"]["allowed"]]
    ws = [float(x) for x in cal["global_weight"]["allowed"]]
    margins = [float(x) for x in cal["abstain_margin"]["allowed"]]
    classes = list(ev["scoring"]["classes"])
    axis = ev["scoring"]["arousal_axis"]
    if len(classes) != 3:
        die("r_multiclass_v2 只实现 3 类")
    va = ev.get("scoring", {}).get("valence_axis") or {}
    if set(va) != set(classes):
        die(f"scoring.valence_axis 必须覆盖 classes：{sorted(va)} vs {classes}")
    ar = ev.get("scoring", {}).get("arousal_axis") or {}
    if not set(classes) <= set(ar):
        die(f"scoring.arousal_axis 缺少类：{classes}")

    pairs = (ev.get("asymmetry") or {}).get("pairs") or []
    bal_pairs = (ev.get("global_features") or {}).get("spectral_balance") or []
    if not bal_pairs:
        die("evaluator.global_features.spectral_balance 缺失（v2 必须定义通道无关轴）")
    _gb = set((ev.get("global_features") or {}).get("bands") or [])
    for pair in bal_pairs:
        for b in pair:
            if b not in _gb:
                die(f"spectral_balance 引用了未在 global_features.bands 中的频带：{b}")

    sfreq, sfreq_src = resolve_sfreq(args.manifest, args.sfreq)
    labels, labels_src = resolve_label_space(args.manifest, args.labels)
    if labels != classes:
        die(f"labels {labels} != classes {classes}")
    map_labels, _ = resolve_label_space(args.manifest, None)
    if map_labels != classes:
        die(f"dataset_task_map.label_space {map_labels} != classes {classes}")
    try:
        names = channel_names(Path(args.manifest))
        idx = {c: i for i, c in enumerate(names)}
        pair_idx = [(idx[a], idx[b]) for a, b in pairs if a in idx and b in idx]
        names_ok = len(pair_idx) == len(pairs) and len(pairs) > 0
    except SystemExit:
        names, pair_idx, names_ok = None, [], False
    if not names_ok:
        # 没有通道名 / 电极对不全：强制只允许通道无关模式（ua=0）
        uas = [u for u in uas if u == 0] or [0]
        pair_idx = []

    _, X_tr, y_tr, subj_tr, sess_tr, tid_tr, _ = load_subset_any(Path(args.manifest))
    X_tr = np.asarray(X_tr, dtype=np.float64)
    feat_bands = list(bands_named)
    F_tr = band_feats(X_tr, sfreq, {b: bands_named[b] for b in feat_bands})
    bidx = {b: feat_bands.index(b) for b in feat_bands}
    # 通道无关轴：各频带全通道平均 log power 的差
    def bal_from(F: np.ndarray) -> np.ndarray:
        gm = F.mean(axis=2)
        return np.mean([gm[:, bidx[a]] - gm[:, bidx[bb]] for a, bb in bal_pairs], axis=0)
    bad_tr = sorted(set(map(str, np.asarray(y_tr).tolist())) - set(classes))
    if bad_tr:
        die(f"train 标签不在 classes 内：{bad_tr}")
    bal_tr = bal_from(F_tr)
    # 不对称轴（每探针频带一列；只在 ua=1 时用）
    v_tr = np.stack([F_tr[:, bidx[b]][:, [a for a, _ in pair_idx]].mean(axis=1)
                     - F_tr[:, bidx[b]][:, [b2 for _, b2 in pair_idx]].mean(axis=1)
                     for b in asym_bands], axis=1) if pair_idx else np.zeros((len(F_tr), len(asym_bands)))

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    test_manifest = Path(args.test_manifest) if args.test_manifest else None

    def select_params(train_mask, subjects):
        subs = sorted(set(subjects[train_mask].tolist()))
        combos = [(bi, ua, sg, w, mg) for bi in range(len(asym_bands)) for ua in uas
                  for sg in signals for w in ws for mg in margins]
        acc = {c: [] for c in combos}
        cov = {c: [] for c in combos}
        yt = np.asarray(y_tr)
        for sub in subs:
            trm = train_mask & (subjects != sub)
            vam = train_mask & (subjects == sub)
            if not trm.any() or not vam.any():
                continue
            mu_v, sd_v = zstats(v_tr, trm)
            mu_b, sd_b = zstats(bal_tr[:, None], trm)
            z_v = (v_tr - mu_v) / sd_v
            z_b = (bal_tr - mu_b[0]) / sd_b[0]
            vidx = np.where(vam)[0]
            for c in combos:
                bi, ua, sg, w, mg = c
                _, ii, mm, tt = score_all(z_v[:, bi], z_b, sg, w, ua, axis)
                lab = labels_from(ii, mm, mg, classes, tie=tt)
                pv = [lab[k] for k in vidx]
                ba = ba_itt(yt[vidx], pv, classes)
                if ba is None:
                    continue
                acc[c].append(ba)
                cov[c].append(float(np.mean([p is not None for p in pv])))
        best = None
        for c, vals in acc.items():
            if not vals:
                continue
            key = (float(np.mean(vals)), float(np.mean(cov[c])), -c[4])
            if best is None or key > best[0]:
                best = (key, {"band": asym_bands[c[0]], "use_asymmetry": c[1],
                              "valence_sign": c[2], "global_weight": c[3],
                              "abstain_margin": c[4], "inner_ba": key[0], "inner_coverage": key[1]})
        if best is None:
            die("inner 校准没有可用组合")
        return best[1]

    def predict_block(tr_mask, params, v, bal):
        bi = asym_bands.index(params["band"])
        mu_v, sd_v = zstats(v, tr_mask)
        mu_b, sd_b = zstats(bal[:, None], tr_mask)
        z_v = (v - mu_v) / sd_v
        z_b = (bal - mu_b[0]) / sd_b[0]
        s, ii, mm, tt = score_all(z_v[:, bi], z_b, params["valence_sign"], params["global_weight"],
                                  int(params["use_asymmetry"]), axis)
        return s, ii, mm, tt

    results = []
    if test_manifest is None:
        folds = sorted({int(f["fold"]) for f in split["folds"]})
        if args.outer_fold is not None:
            folds = [args.outer_fold]
        for fold in folds:
            fd = next(f for f in split["folds"] if int(f["fold"]) == fold)
            trm = np.isin(subj_tr, sorted(set(fd["train_subjects"])))
            tem = np.isin(subj_tr, sorted(set(fd["test_subjects"])))
            params = select_params(trm, subj_tr)
            s, ii, mm, tt = predict_block(trm, params, v_tr, bal_tr)
            results.append({"fold": fold, "params": params, "scores": s, "idx": ii, "margin": mm,
                            "tie": tt, "mask": tem})
    else:
        _, X_te, y_te, subj_te, sess_te, tid_te, _ = load_subset_any(test_manifest)
        X_te = np.asarray(X_te, dtype=np.float64)
        if resolve_sfreq(test_manifest, args.sfreq)[0] != sfreq:
            die("train/test sfreq 不一致")
        if resolve_label_space(test_manifest, args.labels)[0] != classes:
            die("test manifest 的标签空间与 rules.classes 不一致")
        test_ds = json.loads(Path(test_manifest).read_text(encoding="utf-8")).get("dataset_id")
        train_ds = json.loads(Path(args.manifest).read_text(encoding="utf-8")).get("dataset_id")
        if test_ds != train_ds:
            die(f"train/test dataset_id 不一致：{train_ds} vs {test_ds}")
        if names_ok:
            test_names = channel_names(test_manifest)
            if test_names != names:
                die("train/test 的 curated 通道名/顺序不一致（不对称特征会错位）")
        F_te = band_feats(X_te, sfreq, {b: bands_named[b] for b in feat_bands})
        bal_te = bal_from(F_te)
        v_te = np.stack([F_te[:, bidx[b]][:, [a for a, _ in pair_idx]].mean(axis=1)
                         - F_te[:, bidx[b]][:, [b2 for _, b2 in pair_idx]].mean(axis=1)
                         for b in asym_bands], axis=1) if pair_idx else np.zeros((len(F_te), len(asym_bands)))
        if len(split["folds"]) != 1:
            die("跨 manifest 模式要求 split 只有一个 fold")
        fd = split["folds"][0]
        if X_te.shape[1] != X_tr.shape[1]:
            die(f"test/train 通道数不一致：{X_te.shape[1]} vs {X_tr.shape[1]}")
        bad = sorted(set(map(str, np.asarray(y_te).tolist())) - set(classes))
        if bad:
            die(f"test 标签不在 classes 内：{bad}")
        trm = np.isin(subj_tr, sorted(set(fd["train_subjects"])))
        if set(map(str, subj_tr.tolist())) != set(fd["train_subjects"]):
            die("train manifest 被试必须等于 split.train_subjects")
        if set(map(str, subj_te.tolist())) != set(fd["test_subjects"]):
            die("test manifest 被试必须等于 split.test_subjects")
        params = select_params(trm, subj_tr)
        v_all = np.concatenate([v_tr, v_te], axis=0)
        bal_all = np.concatenate([bal_tr, bal_te], axis=0)
        trm_all = np.concatenate([trm, np.zeros(len(v_te), dtype=bool)])
        s, ii, mm, tt = predict_block(trm_all, params, v_all, bal_all)
        results.append({"fold": 1, "params": params, "scores": s, "idx": ii, "margin": mm,
                        "tie": tt, "mask": np.arange(len(v_tr), len(v_all)), "cross": True,
                        "y_te": y_te, "subj_te": subj_te, "sess_te": sess_te, "tid_te": tid_te})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def rec(session: str) -> str:
        s = str(session)
        return f"rec{int(s[0]) + 1:02d}" if s[:1].isdigit() else f"rec_{s}"

    preds = []
    if test_manifest is None:
        for r in results:
            for k in np.where(r["mask"])[0]:
                pred = labels_from(r["idx"], r["margin"], r["params"]["abstain_margin"], classes, tie=r["tie"])[k]
                preds.append({"trial_id": str(tid_tr[k]), "subject_id": str(subj_tr[k]),
                              "session": str(sess_tr[k]), "recording_id": rec(sess_tr[k]),
                              "y_true": str(y_tr[k]), "y_pred": pred,
                              "score": float(r["scores"][k].max()),
                              "margin_top2": float(r["margin"][k]),
                              "decided": pred is not None, "arm_id": "R",
                              "binary_y_pred": ("neutral" if int(r["idx"][k]) == 1 else "emotional"),
                              "rule_id": "AB-R-SEED-v2", "fold": r["fold"],
                              "band": r["params"]["band"],
                              "use_asymmetry": r["params"]["use_asymmetry"],
                              "valence_sign": r["params"]["valence_sign"],
                              "global_weight": r["params"]["global_weight"],
                              "abstain_margin": r["params"]["abstain_margin"]})
    else:
        r = results[0]
        for k in r["mask"]:
            local = int(k) - len(v_tr)
            pred = labels_from(r["idx"], r["margin"], r["params"]["abstain_margin"], classes, tie=r["tie"])[k]
            preds.append({"trial_id": str(r["tid_te"][local]), "subject_id": str(r["subj_te"][local]),
                          "session": str(r["sess_te"][local]), "recording_id": rec(r["sess_te"][local]),
                          "y_true": str(r["y_te"][local]), "y_pred": pred,
                          "score": float(r["scores"][k].max()),
                          "margin_top2": float(r["margin"][k]),
                          "decided": pred is not None, "arm_id": "R",
                          "binary_y_pred": ("neutral" if int(r["idx"][k]) == 1 else "emotional"),
                          "rule_id": "AB-R-SEED-v2", "fold": 1,
                          "band": r["params"]["band"],
                          "use_asymmetry": r["params"]["use_asymmetry"],
                          "valence_sign": r["params"]["valence_sign"],
                          "global_weight": r["params"]["global_weight"],
                          "abstain_margin": r["params"]["abstain_margin"]})
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")

    yt = np.asarray([p["y_true"] for p in preds])
    yp = [p["y_pred"] for p in preds]
    dec = [p["y_pred"] for p in preds if p["decided"]]
    ytd = np.asarray([p["y_true"] for p in preds if p["decided"]])
    metrics = {
        "arm_id": "R", "rule_id": "AB-R-SEED-v2", "evaluator": "r_multiclass_v2",
        "n": len(preds), "n_decided": len(dec),
        "coverage": len(dec) / len(preds) if preds else 0.0,
        "balanced_accuracy_itt": ba_itt(yt, yp, classes),
        "balanced_accuracy_decided": ba_itt(ytd, dec, classes),
        "per_class_recall_itt": {c: float(np.mean([p == c for q, p in zip(yt, yp) if q == c])) for c in classes},
        "labels": classes, "sfreq": sfreq, "sfreq_source": sfreq_src,
        "labels_source": labels_src,
        "channel_mapping": {"status": str((ev.get("asymmetry") or {}).get("channel_mapping") or "curated_unverified"),
                            "note": "官方 62 导顺序 + 一致性检查（额区 delta / 同源相关），仍非独立确认",
                            "pairs": pairs},
        "fold_params": [{"fold": r["fold"], **r["params"]} for r in results],
        "calibration": {"scope": "training_folds_only", "criterion": "balanced_accuracy_itt",
                        "grid": {"asym_bands": asym_bands, "use_asymmetry": uas,
                                 "signs": signals, "global_weights": ws, "margins": margins}},
        "channel_agnostic_possible": True,
        "names_available": bool(names_ok),
        "evaluated_on_test": bool(test_manifest is not None),
        "calibration_used_test_labels": False,
        "binary_neutral_vs_emotional": binary_block(preds, classes),
        "calibration_used_test_labels": False,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    process = {"schema": "process/v1", "arm": "R", "evaluator": "r_multiclass_v2",
               "run_dir": str(out), "created_at": datetime.now(timezone.utc).isoformat(),
               "deterministic": True,
               "inputs": {"manifest": args.manifest, "split": args.split, "rules": args.rules,
                          "rules_sha256": sha256_file(Path(args.rules)),
                          "test_manifest": args.test_manifest},
               "records": {"predictions": "predictions.jsonl", "metrics": "metrics.json"},
               "per_trial_fields": ["rule_id", "band", "use_asymmetry", "valence_sign",
                                    "global_weight", "abstain_margin", "margin_top2", "score", "decided"],
               "notes": ["use_asymmetry=0 时完全不用电极名（只用全局频带差）",
                         "校准只在训练折内；E-test 不参与选择"]}
    process.setdefault("labels", {"used_source": True, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "R v2：参数校准用训练折标签；目标标签 0"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print(f"wrote {out}: n={len(preds)} coverage={metrics['coverage']:.4f} "
          f"BA(ITT)={metrics['balanced_accuracy_itt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
