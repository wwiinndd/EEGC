#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_final_numbers.py — 生成/校验 metrics/final_numbers.{yaml,md}。

用法：
  python3 tools/build_final_numbers.py            # 校验 + 生成 metrics/final_numbers.md
  python3 tools/build_final_numbers.py --check    # 只校验，不写文件
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "metrics" / "final_numbers.yaml"
OUT = ROOT / "metrics" / "final_numbers.md"

STATUSES = {"final", "dev", "retired_e4", "retired_invalid"}
NUM01 = {"balanced_accuracy", "balanced_accuracy_feature_mean", "accuracy", "accuracy_decided",
         "accuracy_itt", "coverage", "macro_f1", "weighted_f1", "auc", "auprc",
         "majority_prediction_fraction", "ece", "brier", "confidence_auroc",
         "overconfidence_gap", "confidently_wrong_rate"}


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def pct_map(d) -> str:
    if not d:
        return "—"
    return " / ".join(f"{k} {v:.3f}" for k, v in d.items())


def _source_path(src: str) -> Path:
    """`notes/x.md §2.7` → ROOT/notes/x.md。"""
    head = src.split("§")[0].strip()
    return (ROOT / head) if not Path(head).is_absolute() else Path(head)


def _floats(obj, out=None):
    out = out if out is not None else []
    if isinstance(obj, dict):
        for v in obj.values():
            _floats(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _floats(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(float(obj))
    return out


def _check_provenance(rid: str, row: dict, prov: dict) -> list[str]:
    """provenance 必须落地：source 文件存在；run 目录存在；登记数字出现在该 run 的 JSON 里。

    允许的弱化：run 里若没有 `*_test.json`（dev run），只查目录存在。
    """
    errs: list[str] = []
    src = prov.get("source")
    if src and not _source_path(str(src)).is_file():
        errs.append(f"{rid}: provenance.source 不存在：{src}")
    run = prov.get("run")
    if not run:
        return errs
    run_dir = ROOT / str(run)
    if not run_dir.is_dir():
        errs.append(f"{rid}: provenance.run 不存在：{run}")
        return errs
    ba = (row.get("metrics") or {}).get("balanced_accuracy")
    if ba is None:
        return errs
    vals: list[float] = []
    for j in sorted(run_dir.glob("*.json")):
        if j.name == "audit_replay.json":
            continue
        try:
            vals += _floats(json.loads(j.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            continue
    if vals and not any(abs(v - float(ba)) <= 5e-5 for v in vals):
        errs.append(f"{rid}: BA={ba} 在 {run} 的任何 JSON 里都找不到（漂移或来源写错）")
    return errs


def validate(doc: dict) -> list[str]:
    errs = []
    if doc.get("schema") != "metrics_registry/v1":
        return [f"schema 错误：{doc.get('schema')!r}"]
    keys = doc.get("metric_keys") or []
    if "balanced_accuracy" not in keys:
        errs.append("metric_keys 缺 balanced_accuracy")
    ids = set()
    rows = doc.get("rows") or []
    for r in rows:
        rid = r.get("id")
        if not rid:
            errs.append("row 缺 id")
            continue
        if rid in ids:
            errs.append(f"id 重复：{rid}")
        ids.add(rid)
        status = r.get("status")
        if status not in STATUSES:
            errs.append(f"{rid}: status={status!r} 不在 {sorted(STATUSES)}")
        if not r.get("dataset") or not r.get("method") or not r.get("layer"):
            errs.append(f"{rid}: 缺 dataset/method/layer")
        if r.get("e4_retired") and status != "retired_e4":
            errs.append(f"{rid}: e4_retired=true 但 status={status!r}（应为 retired_e4）")
        if status == "retired_e4" and not r.get("e4_retired"):
            errs.append(f"{rid}: status=retired_e4 但 e4_retired 不为 true")
        if status == "final" and r.get("e4_retired"):
            errs.append(f"{rid}: final 行不得是 E4")
        prov = r.get("provenance") or {}
        if status == "final" and not (prov.get("source") and (prov.get("run") or prov.get("experiment"))):
            errs.append(f"{rid}: final 行必须有 provenance.source 与 run/experiment")
        errs += _check_provenance(rid, r, prov)
        metrics = r.get("metrics") or {}
        for k, v in metrics.items():
            if k not in keys:
                errs.append(f"{rid}: metric {k!r} 不在 metric_keys")
            if k in NUM01 and v is not None and not (0 <= float(v) <= 1):
                errs.append(f"{rid}: {k}={v} 超出 [0,1]")
            if k == "cohen_kappa" and v is not None and not (-1 <= float(v) <= 1):
                errs.append(f"{rid}: cohen_kappa={v} 超出 [-1,1]")
            if k == "balanced_accuracy_ci95" and v is not None and len(v) != 2:
                errs.append(f"{rid}: balanced_accuracy_ci95 必须是 2 个值")
        if r.get("n_classes") and "balanced_accuracy" in metrics and "chance" in r:
            ch = 1.0 / float(r["n_classes"])
            if abs(float(r["chance"]) - ch) > 1e-9:
                errs.append(f"{rid}: chance={r['chance']} 与 n_classes={r['n_classes']} 不一致（应为 {ch:.4f}）")
    return errs


def build_md(doc: dict) -> str:
    rows = doc.get("rows") or []
    keys = doc.get("metric_keys") or []
    main = [r for r in rows if r.get("status") != "retired_e4"]
    retired = [r for r in rows if r.get("status") == "retired_e4"]

    def core_table(rs):
        out = ["| id | dataset | method | layer | unit | n | BA | BA 95% CI | BA(fm) | accuracy | acc(dec) | acc(ITT) | AUC | AUC 95% CI | AUPRC | Kappa | wF1 | macro-F1 | coverage |",
               "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
        for r in rs:
            m = r.get("metrics") or {}
            ci = m.get("balanced_accuracy_ci95")
            ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "—"
            aci = m.get("auc_ci95")
            aci_s = f"[{aci[0]:.3f}, {aci[1]:.3f}]" if aci else "—"
            out.append(f"| `{r['id']}` | {r['dataset']} | {r['method']} | {r['layer']} | {r.get('unit','—')} | "
                       f"{r.get('n') if r.get('n') is not None else '—'} | {fmt(m.get('balanced_accuracy'))} | {ci_s} | "
                       f"{fmt(m.get('balanced_accuracy_feature_mean'))} | {fmt(m.get('accuracy'))} | "
                       f"{fmt(m.get('accuracy_decided'))} | {fmt(m.get('accuracy_itt'))} | "
                       f"{fmt(m.get('auc'))} | {aci_s} | {fmt(m.get('auprc'))} | "
                       f"{fmt(m.get('cohen_kappa'))} | {fmt(m.get('weighted_f1'))} | "
                       f"{fmt(m.get('macro_f1'))} | {fmt(m.get('coverage'))} |")
        return "\n".join(out)

    def ci_note_block(rs):
        rows_ = [r for r in rs if r.get("ci_note") or r.get("ci_method")]
        if not rows_:
            return "（无）"
        out = ["| id | ci_method | ci95 | 说明 |", "|---|---|---|---|"]
        for r in rows_:
            m = r.get("metrics") or {}
            ci = m.get("balanced_accuracy_ci95")
            ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "—"
            out.append(f"| `{r['id']}` | {r.get('ci_method','—')} | {ci_s} | "
                       f"{r.get('ci_note','')} |")
        return "\n".join(out)

    def recall_table(rs):
        out = ["| id | per-class recall | per-class precision | per-class F1 | confusion matrix |",
               "|---|---|---|---|---|"]
        for r in rs:
            m = r.get("metrics") or {}
            cm = m.get("confusion_matrix")
            cm_s = f"`{cm}`" if cm else "—"
            out.append(f"| `{r['id']}` | {pct_map(m.get('per_class_recall'))} | {pct_map(m.get('per_class_precision'))} | "
                       f"{pct_map(m.get('per_class_f1'))} | {cm_s} |")
        return "\n".join(out)

    def cal_table(rs):
        out = ["| id | ECE | Brier | confidence AUROC | overconfidence gap | confidently wrong rate | majority pred fraction |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for r in rs:
            m = r.get("metrics") or {}
            out.append(f"| `{r['id']}` | {fmt(m.get('ece'))} | {fmt(m.get('brier'))} | "
                       f"{fmt(m.get('confidence_auroc'))} | {fmt(m.get('overconfidence_gap'))} | "
                       f"{fmt(m.get('confidently_wrong_rate'))} | {fmt(m.get('majority_prediction_fraction'))} |")
        return "\n".join(out)

    def cost_table(rs):
        out = ["| id | tokens | wallclock s | USD |", "|---|---:|---:|---:|"]
        for r in rs:
            m = r.get("metrics") or {}
            out.append(f"| `{r['id']}` | {fmt(m.get('tokens'))} | {fmt(m.get('wallclock_s'))} | {fmt(m.get('usd'))} |")
        return "\n".join(out)

    # coverage matrix: dataset x method/layer
    combos = sorted({(r["dataset"], f"{r['method']}-{r['layer']}") for r in main})
    datasets = sorted({r["dataset"] for r in main})
    colmap = {}
    for ds in datasets:
        colmap[ds] = {}
        for r in main:
            if r["dataset"] == ds:
                colmap[ds][f"{r['method']}-{r['layer']}"] = "✓"
    cols = sorted({c for _, c in combos})
    cov = ["| dataset | " + " | ".join(cols) + " |", "|---|" + "|".join(["---"] * len(cols)) + "|"]
    for ds in datasets:
        cov.append("| " + ds + " | " + " | ".join(colmap[ds].get(c, "—") for c in cols) + " |")

    missing = []
    for r in main:
        m = r.get("metrics") or {}
        miss = [k for k in keys if k not in m and k not in ("n", "balanced_accuracy_feature_mean")]
        if miss:
            missing.append((r["id"], miss))

    lines = [
        "# 最终数字登记（自动生成，勿手改）",
        "",
        f"> 数据源：[`metrics/final_numbers.yaml`](final_numbers.yaml)；生成器：`tools/build_final_numbers.py`。",
        f"> 最后更新：**{doc.get('updated_at','—')}**。",
        "",
        "> **口径**：每个数据集 × 方法 × 评测层的最终数字；只收已登记、可溯源的结果。",
        "> 未测/未记录的指标显示为 `—`，**不猜**。E4 / E3+E4 已退役（`INV-035`），只在 §5 保留历史行，不进主表。",
        "> 新增/修改一行必须带 `provenance`（run / experiment / source）；改数字必须同时改来源。",
        "",
        "## 0. 覆盖矩阵（主表）",
        "",
        "\n".join(cov),
        "",
        "## 1. 核心分类指标",
        "",
        core_table(main),
        "",
        "### 1b. CI 口径（聚类单位与被更正的区间）",
        "",
        ci_note_block(main),
        "",
        "## 2. 逐类指标与混淆矩阵",
        "",
        recall_table(main),
        "",
        "## 3. 校准 / 不确定性",
        "",
        cal_table(main),
        "",
        "## 4. 成本 / 过程",
        "",
        cost_table(main),
        "",
        "## 5. E4 retired（历史，不进主表）",
        "",
        core_table(retired) if retired else "（无）",
        "",
        "## 6. 缺失与待补",
        "",
        "> 这些字段在对应行未记录；补数时必须同时补 `provenance`，**禁止**从别处借数字。",
        "",
    ]
    if missing:
        lines += ["| id | 未记录字段 |", "|---|---|"]
        for rid, miss in missing:
            lines.append(f"| `{rid}` | {', '.join(miss)} |")
    else:
        lines.append("（无）")
    lines += [
        "",
        "## 7. 口径与 provenance",
        "",
        "| 字段 | 含义 |",
        "|---|---|",
        "| `method` | `F` / `R` / `L` / 基线（见 `docs/analagent/08a-arms.md`） |",
        "| `layer` | E0–E4（`27-eval-standard.md`）；E4 行必须是 `retired_e4` |",
        "| `status` | `final` / `dev` / `retired_e4` / `retired_invalid` |",
        "| `test_used` | `once` / `reused` / `dev_only` / `none` |",
        "| `transductive` | 是否用了目标被试无标签数据（E3） |",
        "| `e4_retired` | 该行是否 E4 / E3+E4（仅历史） |",
        "| `provenance.run` | run 目录；final 行必填 |",
        "| `provenance.source` | 笔记/文档；final 行必填 |",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验，不写 markdown")
    ap.add_argument("--reg", default=str(REG))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    doc = yaml.safe_load(Path(args.reg).read_text(encoding="utf-8"))
    errs = validate(doc)
    if errs:
        for e in errs:
            print("FAIL", e)
        return 1
    if not args.check:
        Path(args.out).write_text(build_md(doc), encoding="utf-8")
        print(f"已写 {args.out}（{len(doc.get('rows', []))} 行）")
    else:
        print(f"OK：{len(doc.get('rows', []))} 行，schema/字段/范围/provenance 通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
