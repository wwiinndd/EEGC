#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_r_multi_rules.py — 臂 R 的多分类规则求值器（AB-R-SEED 的 `r_multiclass_v1`）。

设计（对应 `AB-R-SEED` 的 evaluator 段）
----------------------------------------
特征：每 trial 每通道每频带 log variance（= log power；PR-006 的 DE 等价代理）。
规则打分（先验轴 + 有界校准）：
  v = 前额对称电极对的 (logp_left − logp_right) 均值        ← PR-001/002/003/007
  g = 全部通道的 logp 均值（唤醒/中性轴）                    ← PR-004/005
  z_v, z_g 用**训练折**统计量标准化（测试折不参与）
  s_pos = sign_v·z_v + w_a·a_pos·z_g
  s_neg = −sign_v·z_v + w_a·a_neg·z_g
  s_neu = −|z_v|     + w_a·a_neu·z_g        （neutral_abs_valence）
  argmax 为预测；top1−top2 < margin 时弃权（decided=false，ITT 记错）。

有界校准（只允许训练折内选，禁止测试统计量）：
  band ∈ rules.evaluator.features.band_ranges_hz 里的键（当前 alpha/beta2/gamma）；sign_v ∈ {−1,+1}；w_a ∈ {0,0.5,1,1.5,2}；
  margin ∈ {0,0.02,0.05,0.08,0.12,0.2,0.3}；criterion = balanced accuracy（ITT）。
  每个 outer fold：对训练被试做 inner LOSO，选使平均 BA 最高的组合（并列时取覆盖率高者、
  再取 margin 小者），然后在完整训练折上重算 z 统计量并预测测试折。

输出
----
predictions.jsonl / metrics.json / process.json（含规则 sha256、每折选择的参数、网格大小）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from primitives import bandpass_epochs  # noqa: E402
from subset_any import load_subset_any  # noqa: E402
from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def die(msg: str) -> None:
    raise SystemExit(f"E_R_MULTI: {msg}")


def load_channel_names(manifest_path: Path) -> list[str]:
    """从 dataset_task_map 读通道名（curated）；缺即报错，不回退猜名。"""
    import yaml as _yaml
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    did = m.get("dataset_id")
    doc = _yaml.safe_load((ROOT / "data" / "dataset_task_map.yaml").read_text(encoding="utf-8"))
    for ds in doc.get("datasets", []):
        if ds.get("id") == did:
            names = (ds.get("channels") or {}).get("names") or []
            if len(names) != int(m.get("source", {}).get("x", {}).get("shape", [0, 0])[1] or len(names)):
                # shape 可能未记录；只要求非空
                pass
            if not names:
                die(f"dataset_task_map 的 {did} 缺 channels.names（R 需要通道名）")
            return list(names)
    die(f"dataset_task_map 没有数据集 {did}")


def band_features(X: np.ndarray, sfreq: float, bands: list[tuple[float, float]]) -> np.ndarray:
    """(n,C,T) -> (n, n_bands, C): 每频带每通道 log variance。"""
    out = []
    for lo, hi in bands:
        out.append(np.log(np.var(bandpass_epochs(X, sfreq, (lo, hi)), axis=-1) + 1e-12))
    return np.stack(out, axis=1)


def ba_itt(y_true: np.ndarray, y_pred: list[str | None], classes: list[str]) -> float | None:
    vals = []
    for c in classes:
        mask = y_true == c
        if not mask.any():
            continue
        vals.append(float(np.mean([p == c for p, m in zip(y_pred, mask) if m])))
    return float(np.mean(vals)) if vals else None


def score_all(z_v: np.ndarray, z_g: np.ndarray, sign_v: float, w_a: float,
              classes: list[str], axis: dict, use_asym: int = 1,
              z_bal: np.ndarray | None = None, w_bal: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化打分：返回 (scores(n,3), 预测下标(n,), top1-top2 margin(n))。

    v1（无 global_features）：只用对称性轴 z_v 与唤醒轴 z_g。
    v2（有 global_features）：额外/可替代地使用**通道无关**的全通道谱型 z_bal；
        use_asym=0 表示完全不用通道名（只用全局谱型）。
    """
    s = np.zeros((len(z_v), 3))
    v_part = float(use_asym) * sign_v * z_v
    neu_v = -float(use_asym) * np.abs(z_v)
    bal = 0.0 if z_bal is None else w_bal * z_bal
    s[:, 0] = -v_part + w_a * float(axis["negative"]) * z_g + bal
    s[:, 1] = neu_v + w_a * float(axis["neutral"]) * z_g + bal
    s[:, 2] = v_part + w_a * float(axis["positive"]) * z_g + bal
    idx = np.argmax(s, axis=1)
    part = np.partition(s, -2, axis=1)
    margin = part[:, -1] - part[:, -2]
    return s, idx, margin


def labels_from(scores: np.ndarray, idx: np.ndarray, margin: np.ndarray, margin_threshold: float,
                classes: list[str]) -> list[str | None]:
    decided = margin >= margin_threshold
    return [classes[int(i)] if d else None for i, d in zip(idx, decided)]


def zstats(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = values[mask].mean(axis=0)
    sd = values[mask].std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="臂 R 多分类规则求值器（r_multiclass_v1）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--test-manifest", default=None, help="跨 manifest E-test（G-dev 训练 → E-test 评估）")
    ap.add_argument("--outer-fold", type=int, default=None,
                    help="只跑指定 outer fold（供每折独立进程驱动；默认跑 split 的全部折）")
    args = ap.parse_args(argv)

    rules_doc = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    if rules_doc.get("schema") != "prior_rules/v1":
        die("rules schema 必须是 prior_rules/v1")
    ev = rules_doc.get("evaluator") or {}
    if ev.get("kind") != "r_multiclass_v1":
        die(f"evaluator.kind 必须是 r_multiclass_v1，实际 {ev.get('kind')!r}")
    cal = ev["calibration"]
    _ranges = (ev.get("features") or {}).get("band_ranges_hz")
    if not _ranges:
        die("evaluator.features.band_ranges_hz 缺失（频带范围必须由规则库显式给出）")
    bands_named = {b: tuple(float(x) for x in rng) for b, rng in _ranges.items()}
    band_names = list(cal["band"]["allowed"])
    gf = ev.get("global_features") or None
    gf_bands = (gf or {}).get("bands") or []
    gf_balance_pairs = (gf or {}).get("spectral_balance") or []
    use_asym_allowed = [int(x) for x in (cal.get("use_asymmetry") or {}).get("allowed", [1])]
    gw_allowed = [float(x) for x in (cal.get("global_weight") or {}).get("allowed", was)]
    missing_bands = [b for b in band_names if b not in bands_named]
    if missing_bands:
        die(f"calibration.band.allowed 引用了未定义频带：{missing_bands}")
    bands = [bands_named[b] for b in band_names]
    signs = [float(x) for x in cal["valence_sign"]["allowed"]]
    was = [float(x) for x in cal["arousal_weight"]["allowed"]]
    margins = [float(x) for x in cal["abstain_margin"]["allowed"]]
    classes = list(ev["scoring"]["classes"])
    axis = ev["scoring"]["arousal_axis"]
    pairs = ev["asymmetry"]["pairs"]

    sfreq, sfreq_source = resolve_sfreq(args.manifest, args.sfreq)
    labels, labels_source = resolve_label_space(args.manifest, args.labels)
    if labels != classes:
        die(f"labels {labels} 与 rules 的 classes {classes} 不一致")
    ch_names = load_channel_names(Path(args.manifest))
    idx = {c: i for i, c in enumerate(ch_names)}
    missing = [c for pair in pairs for c in pair if c not in idx]
    if missing:
        die(f"通道名不在 dataset_task_map 的 names 里：{sorted(set(missing))}")
    pair_idx = [(idx[a], idx[b]) for a, b in pairs]

    m_tr, X_tr, y_tr, subj_tr, sess_tr, tid_tr, _ = load_subset_any(Path(args.manifest))
    X_tr = np.asarray(X_tr, dtype=np.float64)
    F_tr = band_features(X_tr, sfreq, bands)
    n_ch = X_tr.shape[1]
    v_tr = np.stack([F_tr[:, b][:, [a for a, _ in pair_idx]].mean(axis=1)
                     - F_tr[:, b][:, [b2 for _, b2 in pair_idx]].mean(axis=1)
                     for b in range(len(bands))], axis=1)
    g_tr = F_tr.mean(axis=2)  # (n, n_bands) 每频带的全通道平均 log power
    gf_band_idx = {b: band_names.index(b) for b in gf_bands if b in band_names}
    if gf_balance_pairs:
        missing_gf = [x for pair in gf_balance_pairs for x in pair if x not in band_names]
        if missing_gf:
            die(f"global_features.spectral_balance 引用了未在 calibration.band 中的频带：{sorted(set(missing_gf))}")

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    test_manifest = Path(args.test_manifest) if args.test_manifest else None

    def select_params(train_mask: np.ndarray, subjects: np.ndarray) -> dict:
        """inner LOSO over train subjects；返回最优 (band,sign,w_a,margin)。

        每个 inner fold 只算一次 z 统计量（只依赖 inner-train 掩码），再对组合做向量化打分；
        BA 只在 inner-val 被试上计算（ITT：未判定记错）。
        """
        subs = sorted(set(subjects[train_mask].tolist()))
        combos = [(bi, sg, wa, mg) for bi in range(len(band_names)) for sg in signs
                  for wa in was for mg in margins]
        acc: dict = {c: [] for c in combos}
        cov: dict = {c: [] for c in combos}
        yt_all = np.asarray(y_tr)
        for sub in subs:
            trm = train_mask & (subjects != sub)
            vam = train_mask & (subjects == sub)
            if not trm.any() or not vam.any():
                continue
            mu_v, sd_v = zstats(v_tr, trm)
            mu_g, sd_g = zstats(g_tr, trm)
            z_v = (v_tr - mu_v) / sd_v
            z_g = (g_tr - mu_g) / sd_g
            vidx = np.where(vam)[0]
            yv = yt_all[vidx]
            for c in combos:
                bi, sg, wa, mg = c
                _, idx, margin = score_all(z_v[:, bi], z_g[:, bi], sg, wa, classes, axis)
                preds = labels_from(None, idx, margin, mg, classes)
                pv = [preds[k] for k in vidx]
                ba = ba_itt(yv, pv, classes)
                if ba is None:
                    continue
                acc[c].append(ba)
                cov[c].append(float(np.mean([p is not None for p in pv])))
        best = None
        for c, vals in acc.items():
            if not vals:
                continue
            key = (float(np.mean(vals)), float(np.mean(cov[c])), -c[3])
            if best is None or key > best[0]:
                best = (key, {"band": band_names[c[0]], "valence_sign": c[1],
                              "arousal_weight": c[2], "abstain_margin": c[3],
                              "inner_ba": key[0], "inner_coverage": key[1]})
        if best is None:
            die("inner 校准没有可用组合")
        return best[1]

    def predict_block(tr_mask: np.ndarray, te_mask: np.ndarray, params: dict,
                      v: np.ndarray, g: np.ndarray) -> tuple[list[str | None], list[float], np.ndarray]:
        bi = band_names.index(params["band"])
        mu_v, sd_v = zstats(v, tr_mask)
        mu_g, sd_g = zstats(g, tr_mask)
        z_v = (v - mu_v) / sd_v
        z_g = (g - mu_g) / sd_g
        scores, idx, margin = score_all(z_v[:, bi], z_g[:, bi], params["valence_sign"],
                                        params["arousal_weight"], classes, axis)
        preds_all = labels_from(scores, idx, margin, params["abstain_margin"], classes)
        out_preds = [None] * len(v)
        out_margins = [0.0] * len(v)
        out_scores = np.zeros((len(v), 3))
        for k in np.where(te_mask)[0]:
            out_preds[k] = preds_all[k]
            out_margins[k] = float(margin[k])
            out_scores[k] = scores[k]
        return out_preds, out_margins, out_scores

    results = []  # per fold: params + predictions
    if test_manifest is None:
        folds = sorted({int(f["fold"]) for f in split["folds"]})
        if args.outer_fold is not None:
            if args.outer_fold not in folds:
                die(f"split 中没有 outer fold {args.outer_fold}")
            folds = [args.outer_fold]
        for fold in folds:
            fd = next(f for f in split["folds"] if int(f["fold"]) == fold)
            train_subs = set(fd["train_subjects"])
            test_subs = set(fd["test_subjects"])
            tr_mask = np.isin(subj_tr, sorted(train_subs))
            te_mask = np.isin(subj_tr, sorted(test_subs))
            params = select_params(tr_mask, subj_tr)
            preds, margins, scores = predict_block(tr_mask, te_mask, params, v_tr, g_tr)
            results.append({"fold": fold, "params": params, "preds": preds,
                            "margins": margins, "scores": scores, "te_mask": te_mask})
    else:
        m_te, X_te, y_te, subj_te, sess_te, tid_te, _ = load_subset_any(test_manifest)
        X_te = np.asarray(X_te, dtype=np.float64)
        test_sfreq, _ = resolve_sfreq(test_manifest, args.sfreq)
        if test_sfreq != sfreq:
            die(f"train/test sfreq 不一致：{sfreq} vs {test_sfreq}")
        F_te = band_features(X_te, sfreq, bands)
        v_te = np.stack([F_te[:, b][:, [a for a, _ in pair_idx]].mean(axis=1)
                         - F_te[:, b][:, [b2 for _, b2 in pair_idx]].mean(axis=1)
                         for b in range(len(bands))], axis=1)
        g_te = F_te.mean(axis=2)
        fd = split["folds"][0]
        train_subs = set(fd["train_subjects"])
        tr_mask = np.isin(subj_tr, sorted(train_subs))
        if set(map(str, subj_tr.tolist())) != train_subs:
            die("跨 manifest 模式下 train manifest 的被试必须恰好等于 split.train_subjects")
        if set(map(str, subj_te.tolist())) != set(fd["test_subjects"]):
            die("test manifest 的被试必须恰好等于 split.test_subjects")
        params = select_params(tr_mask, subj_tr)
        # 在拼接数组上做一次统一预测：先训练侧，再测试侧
        v_all = np.concatenate([v_tr, v_te], axis=0)
        g_all = np.concatenate([g_tr, g_te], axis=0)
        n_tr = len(v_tr)
        all_mask = np.ones(len(v_all), dtype=bool)
        tr_mask_all = np.concatenate([tr_mask, np.zeros(len(v_te), dtype=bool)])
        preds, margins, scores = predict_block(tr_mask_all, all_mask, params, v_all, g_all)
        results.append({"fold": 1, "params": params, "preds": preds, "margins": margins,
                        "scores": scores, "te_mask": np.arange(n_tr, len(v_all)),
                        "cross": True, "y_tr": y_tr, "y_te": y_te, "tid_tr": tid_tr,
                        "subj_te": subj_te, "sess_te": sess_te, "tid_te": tid_te})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def recording_id(session: str) -> str:
        s = str(session)
        return f"rec{int(s[0]) + 1:02d}" if s[:1].isdigit() else f"rec_{s}"

    predictions = []
    if test_manifest is None:
        for r in results:
            for k in np.where(r["te_mask"])[0]:
                pred = r["preds"][k]
                predictions.append({
                    "trial_id": str(tid_tr[k]), "subject_id": str(subj_tr[k]),
                    "session": str(sess_tr[k]), "recording_id": recording_id(sess_tr[k]),
                    "y_true": str(y_tr[k]), "y_pred": pred,
                    "score": float(r["scores"][k].max()), "margin_top2": float(r["margins"][k]),
                    "decided": pred is not None, "arm_id": "R",
                    "rule_id": "AB-R-SEED", "fold": r["fold"],
                    "band": r["params"]["band"], "valence_sign": r["params"]["valence_sign"],
                    "arousal_weight": r["params"]["arousal_weight"],
                    "abstain_margin": r["params"]["abstain_margin"],
                })
    else:
        r = results[0]
        for k in r["te_mask"]:
            pred = r["preds"][k]
            local = int(k) - (len(v_tr) if not r.get("cross") else len(v_tr))
            pred_local = local if local >= 0 else None
            predictions.append({
                "trial_id": str(r["tid_te"][pred_local]), "subject_id": str(r["subj_te"][pred_local]),
                "session": str(r["sess_te"][pred_local]),
                "recording_id": recording_id(r["sess_te"][pred_local]),
                "y_true": str(r["y_te"][pred_local]), "y_pred": pred,
                "score": float(r["scores"][k].max()), "margin_top2": float(r["margins"][k]),
                "decided": pred is not None, "arm_id": "R",
                "rule_id": "AB-R-SEED", "fold": 1,
                "band": r["params"]["band"], "valence_sign": r["params"]["valence_sign"],
                "arousal_weight": r["params"]["arousal_weight"],
                "abstain_margin": r["params"]["abstain_margin"],
            })

    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in predictions:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")

    yt = np.asarray([p["y_true"] for p in predictions])
    yp = [p["y_pred"] for p in predictions]
    decided = [p["y_pred"] for p in predictions if p["decided"]]
    yt_dec = np.asarray([p["y_true"] for p in predictions if p["decided"]])
    metrics = {
        "arm_id": "R",
        "rule_id": "AB-R-SEED",
        "n": len(predictions),
        "n_decided": len(decided),
        "coverage": len(decided) / len(predictions) if predictions else 0.0,
        "balanced_accuracy_itt": ba_itt(yt, yp, classes),
        "balanced_accuracy_decided": ba_itt(yt_dec, decided, classes),
        "per_class_recall_itt": {c: float(np.mean([p == c for q, p in zip(yt, yp) if q == c]))
                                  for c in classes},
        "labels": classes,
        "sfreq": sfreq, "sfreq_source": sfreq_source,
        "labels_source": labels_source,
        "channel_mapping": {"status": "curated_unverified",
                            "names_source": "dataset_task_map:ds-seed",
                            "pairs": pairs},
        "fold_params": [{"fold": r["fold"], **r["params"]} for r in results],
        "calibration": {"scope": "training_folds_only", "criterion": "balanced_accuracy_itt",
                        "grid": {"bands": band_names, "signs": signs, "weights": was, "margins": margins}},
        "test_used": False,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")

    process = {
        "schema": "process/v1",
        "arm": "R",
        "run_dir": str(out),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "deterministic": True,
        "evaluator": "r_multiclass_v1",
        "inputs": {
            "manifest": args.manifest, "split": args.split,
            "rules": args.rules, "rules_sha256": sha256_file(Path(args.rules)),
            "test_manifest": args.test_manifest,
            "sfreq": sfreq, "labels": classes, "channel_mapping": "curated_unverified",
        },
        "records": {"predictions": "predictions.jsonl", "metrics": "metrics.json"},
        "per_trial_fields": ["rule_id", "band", "valence_sign", "arousal_weight",
                             "abstain_margin", "margin_top2", "score", "decided"],
        "notes": ["R 不调用 LLM；逐 trial 的规则参数与 margin 在 predictions.jsonl",
                  "校准只在训练折内（inner LOSO）；E-test 不参与任何选择"],
    }
    process.setdefault("labels", {"used_source": True, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "R：规则来自文献；参数校准用训练折标签；目标标签 0"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print(f"wrote {out}: n={len(predictions)} coverage={metrics['coverage']:.4f} "
          f"BA(ITT)={metrics['balanced_accuracy_itt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
