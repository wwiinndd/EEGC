#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""metrics_ops.py — 三层指标算子 / 聚类统计 / MDE 生成器（**纯标准库**）

依据
----
- `docs/analagent/12-metrics.md`（公式唯一定义处）
- `docs/analagent/12a-metrics-impl-spec.md`（可执行规格：伪码 / 退化规则 / 种子化 / 测试向量）
- `docs/analagent/08-eval.md` §9.2（指标名与随机水平）、§9.3–§9.4（CI 与置换）
- `docs/analagent/03-trace.md` §5.1bis（单 run vs 跨 run 的归属判据）
- `docs/analagent/02-core-contract.md` §3.6（`metrics[]` 字段）

设计要点（为什么这样写）
------------------------
1. **只用标准库**。根项目只装 `jsonschema` / `pyyaml`；`numpy` / `scipy` 属未安装的
   science 组，本工具**不依赖**它们（`test_no_science_imports` 会断言这一点）。
2. **一切随机性显式种子化**：`derive_seed(master, "bootstrap"/"perm"/..., metric)` →
   sha256 → uint32 → `random.Random`。每个（用途, 指标）一条独立流：新增一个指标
   **不会**改变其它指标已有的 CI。
3. **聚类单位是组键**（`group_key`），不是 trial。bootstrap 抽**键**、整组带入、
   重复组重复计入；重抽样里类集合**冻结**（丢类即作废，不重新归一）。
4. **弃权口径**：主指标 `balanced_accuracy` 用 ITT（未判定记 0），`decided` 版只作诊断。
   天然需要预测的指标（`auc`/`auprc`/`kappa`/校准类）只在已判定项上定义。
5. **跨 run 指标不在本模块的 run 报告里**：`prediction_flip_rate` / `B0_band` /
   `tokens_per_correct_trial` / `dissent_rate` / `severity_drift` 按 `03 §5.1bis`
   归 `experiments/<exp>/analysis/analysis.json`；本模块提供纯函数，CLI 把它们放进
   `analysis_only` 段（并显式标注），**不**混进 `metrics.json` 口径。
6. **不静默丢样本**（`INV-015`）：输入不合法就抛 `InputError` 带错误码；分母为 0 记
   `null` + `reason`，绝不记 0。

用法
----
    # 单 run 指标（读 predictions.jsonl；--splits 可选，用于 coverage 的期望 trial 数）
    python3 tools/metrics_ops.py --predictions runs/x/predictions.jsonl --K 2 \
        --seed 20261016 --bootstrap 2000 --permutations 2000 --out /tmp/metrics.json

    # 库用法
    from tools.metrics_ops import Record, balanced_accuracy, cluster_bootstrap
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import itertools
import json
import math
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

SPEC_VERSION = "1.0.0"
#: 只依赖标准库；若将来需要科学计算栈，**必须**先在 pyproject 说明并实际装好（本工具不需要）
SCIENCE_DEPS: tuple[str, ...] = ()

#: 五角色（`04-orchestration.md`）；`prompt_tokens_by_role` 的键只允许这些
ROLES = ("Captain", "Carpenter", "Sailor0", "Sailor1", "Sailor2")

#: severity 序数映射（`12 §10`；等距性未定，见 `TODO-12-4`）
SEVERITY_VALUE = {"blocker": 3, "high": 2, "medium": 1, "low": 0}

#: 汇总判定（投票门聚合后的 verdict）
VERDICTS = ("pass", "needs_revision", "reject")

#: t 分布 0.975 分位数（df 1–60）。由 t 的 CDF 反解得到（4 位小数标准表之外取 6 位）。
#: `12a §A.11` 给出同一张表；`df > 60` 用 2.0。
T_975 = {
    1: 12.7062047362, 2: 4.3026527297, 3: 3.1824463053, 4: 2.7764451052, 5: 2.5705818356,
    6: 2.4469118511, 7: 2.3646242516, 8: 2.3060041352, 9: 2.2621571628, 10: 2.2281388520,
    11: 2.2009851601, 12: 2.1788128297, 13: 2.1603686565, 14: 2.1447866879, 15: 2.1314495456,
    16: 2.1199052992, 17: 2.1098155778, 18: 2.1009220402, 19: 2.0930240544, 20: 2.0859634473,
    21: 2.0796138447, 22: 2.0738730679, 23: 2.0686576104, 24: 2.0638985616, 25: 2.0595385528,
    26: 2.0555294386, 27: 2.0518305165, 28: 2.0484071418, 29: 2.0452296421, 30: 2.0422724563,
    31: 2.0395134464, 32: 2.0369333435, 33: 2.0345152974, 34: 2.0322445093, 35: 2.0301079283,
    36: 2.0280940010, 37: 2.0261924630, 38: 2.0243941639, 39: 2.0226909200, 40: 2.0210753903,
    41: 2.0195409704, 42: 2.0180817028, 43: 2.0166921992, 44: 2.0153675744, 45: 2.0141033889,
    46: 2.0128955989, 47: 2.0117405137, 48: 2.0106347576, 49: 2.0095752371, 50: 2.0085591121,
    51: 2.0075837703, 52: 2.0066468051, 53: 2.0057459953, 54: 2.0048792882, 55: 2.0040447833,
    56: 2.0032407188, 57: 2.0024654593, 58: 2.0017174841, 59: 2.0009953781, 60: 2.0002978220,
}


# ---------------------------------------------------------------------------
# 错误与输入
# ---------------------------------------------------------------------------

class InputError(ValueError):
    """输入不合法（`12a §1.2` 的错误码）。**不静默跳过**（`INV-015`）。"""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class Record:
    """一条逐 trial 预测（`predictions.jsonl` 的行；`03 §4.7`）。"""

    trial_id: str
    group_key: str
    y_true: int
    y_pred: int | None = None
    score: float | None = None
    confidence: float | None = None
    decided: bool = True
    split_digest: str = ""
    score_kind: str | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Record":
        if not isinstance(row, dict):
            raise InputError("E_INPUT_TYPE", f"record 必须是 dict，得到 {type(row).__name__}")
        try:
            trial_id = row["trial_id"]
            y_true = row["y_true"]
        except KeyError as exc:  # pragma: no cover - 明确报错路径
            raise InputError("E_MISSING_FIELD", f"缺字段 {exc.args[0]}") from exc
        group_key = row.get("group_key") or row.get("subject_id")
        if not group_key:
            raise InputError("E_MISSING_GROUP_KEY", f"{trial_id}: 缺 group_key/subject_id")
        return cls(
            trial_id=str(trial_id),
            group_key=str(group_key),
            y_true=y_true,
            y_pred=row.get("y_pred"),
            score=row.get("score"),
            confidence=row.get("confidence"),
            decided=bool(row.get("decided", True)),
            split_digest=str(row.get("split_digest", "")),
            score_kind=row.get("score_kind"),
        )


def records_from_dicts(rows: Iterable[dict[str, Any]]) -> list[Record]:
    return [Record.from_dict(row) for row in rows]


def load_jsonl(path: str) -> list[Record]:
    """读 `predictions.jsonl`。坏行直接抛错（不跳过）。"""
    out: list[Record] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputError("E_JSON_INVALID", f"{path}:{lineno}: {exc}") from exc
            try:
                out.append(Record.from_dict(row))
            except InputError as exc:
                raise InputError(exc.code, f"{path}:{lineno}: {exc.message}") from exc
    return out


def validate_records(records: Sequence[Record], *, K: int | None = None) -> None:
    """校验（`12a §1.2`）：错误码 + 明确报错，绝不静默修正。"""
    if K is not None and (not isinstance(K, int) or K < 2):
        raise InputError("E_K", f"K 必须是 ≥2 的整数，得到 {K!r}")
    seen: set[str] = set()
    for rec in records:
        if not isinstance(rec, Record):
            raise InputError("E_INPUT_TYPE", f"record 类型错：{type(rec).__name__}")
        if not rec.trial_id:
            raise InputError("E_TRIAL_ID", "trial_id 为空")
        if rec.trial_id in seen:
            raise InputError("E_DUP_TRIAL", f"trial_id 重复：{rec.trial_id}")
        seen.add(rec.trial_id)
        if not rec.group_key:
            raise InputError("E_MISSING_GROUP_KEY", f"{rec.trial_id}: group_key 为空")
        if not isinstance(rec.y_true, int) or isinstance(rec.y_true, bool):
            raise InputError("E_LABEL_TYPE", f"{rec.trial_id}: y_true 必须是 int")
        if rec.y_true < 0 or (K is not None and rec.y_true >= K):
            raise InputError("E_LABEL_RANGE", f"{rec.trial_id}: y_true={rec.y_true} 不在 [0,{K - 1}]")
        if rec.decided:
            if rec.y_pred is None:
                raise InputError("E_PRED_MISSING", f"{rec.trial_id}: decided=true 但 y_pred 为 null")
            if not isinstance(rec.y_pred, int) or isinstance(rec.y_pred, bool):
                raise InputError("E_PRED_TYPE", f"{rec.trial_id}: y_pred 必须是 int")
            if rec.y_pred < 0 or (K is not None and rec.y_pred >= K):
                raise InputError("E_PRED_RANGE", f"{rec.trial_id}: y_pred={rec.y_pred} 不在 [0,{K - 1}]")
        elif rec.y_pred is not None:
            raise InputError("E_UNDECIDED_HAS_PRED", f"{rec.trial_id}: decided=false 但 y_pred 非 null")
        if rec.score is not None and not (0.0 <= rec.score <= 1.0):
            raise InputError("E_SCORE_RANGE", f"{rec.trial_id}: score={rec.score} 不在 [0,1]")
        if rec.confidence is not None and not (0.0 <= rec.confidence <= 1.0):
            raise InputError("E_CONF_RANGE", f"{rec.trial_id}: confidence={rec.confidence} 不在 [0,1]")


def infer_K(records: Sequence[Record]) -> int:
    """声明类数：没有 registry 时取 max(y_true)+1（仅用于本地试跑）。"""
    if not records:
        raise InputError("E_EMPTY", "没有记录")
    return max(r.y_true for r in records) + 1


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def derive_seed(master_seed: int, *labels: str) -> int:
    """`12a §1.5`：sha256(master|label...) 前 4 字节 → uint32。确定性、跨平台。"""
    payload = "|".join([str(int(master_seed)), *labels])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def percentile7(sorted_values: Sequence[float], q: float) -> float | None:
    """Hyndman–Fan type 7（numpy 默认的 linear 插值；`12a §5.2`）。"""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    h = (n - 1) * q
    lo = math.floor(h)
    frac = h - lo
    if lo + 1 >= n:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + frac * (sorted_values[lo + 1] - sorted_values[lo]))


def _safe_div(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _groups(records: Sequence[Record]) -> list[str]:
    return sorted({r.group_key for r in records})


def _result(
    name: str,
    value: float | dict | None,
    *,
    scope: str = "trial",
    n: int | None = None,
    n_subjects: int | None = None,
    chance_level: float | None = None,
    ci95: Sequence[float] | None = None,
    ci_method: str = "not_computed",
    reason: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """统一的指标返回结构（`02 §3.6` 的字段 + 诊断）。"""
    out: dict[str, Any] = {
        "name": name,
        "value": value,
        "ci95": list(ci95) if ci95 is not None else None,
        "ci_method": ci_method,
        "scope": scope,
        "n": n,
        "n_subjects": n_subjects,
        "chance_level": chance_level,
    }
    if reason is not None:
        out["reason"] = reason
    out.update(extra)
    return out


def _counts(records: Sequence[Record]) -> tuple[Counter, Counter, Counter, Counter]:
    support: Counter = Counter(r.y_true for r in records)
    dec_support: Counter = Counter(r.y_true for r in records if r.decided)
    tp: Counter = Counter(r.y_true for r in records if r.decided and r.y_pred == r.y_true)
    pred: Counter = Counter(r.y_pred for r in records if r.decided)
    return support, dec_support, tp, pred


# ---------------------------------------------------------------------------
# 结果层
# ---------------------------------------------------------------------------

def balanced_accuracy(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """主指标（`08 §9.2`：**未判定记 0**，ITT 口径）。

    `balanced_accuracy_decided` 只作诊断，**禁止**进 `report.metrics[]`（未登记）。
    """
    records = list(records)
    support, dec_support, tp, _ = _counts(records)
    classes = sorted(k for k, v in support.items() if v > 0)
    n_groups = len(_groups(records))
    chance = (1.0 / K) if K else (1.0 / len(classes) if classes else None)
    if len(classes) <= 1:
        return _result(
            "balanced_accuracy", None, n=len(records), n_subjects=n_groups,
            chance_level=chance, reason="class_absent",
            classes_in_macro=len(classes), n_classes_declared=K,
        )
    recalls = {k: tp[k] / support[k] for k in classes}
    value = math.fsum(recalls.values()) / len(recalls)
    rec_dec = {k: tp[k] / dec_support[k] for k in classes if dec_support[k] > 0}
    ba_dec = (math.fsum(rec_dec.values()) / len(rec_dec)) if rec_dec else None
    min_support = min(support[k] for k in classes)
    return _result(
        "balanced_accuracy", value, n=len(records), n_subjects=n_groups,
        chance_level=chance,
        per_class_recall=recalls,
        per_class_recall_decided=rec_dec,
        balanced_accuracy_decided=ba_dec,
        coverage_observed=(dec_support.total() / len(records)) if records else None,
        classes_in_macro=len(classes),
        n_classes_declared=K,
        min_class_support=min_support,
        fragile=(min_support < 3) or (K is not None and len(classes) < K),
    )


def cohen_kappa(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """Kappa（只能在已判定项上定义；`p_e=1` → null，不记 0）。"""
    pairs = Counter((r.y_true, r.y_pred) for r in records if r.decided)
    n = sum(pairs.values())
    if n == 0:
        return _result("cohen_kappa", None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    p_o = sum(v for (a, b), v in pairs.items() if a == b) / n
    n_true: Counter = Counter()
    n_pred: Counter = Counter()
    for (a, b), v in pairs.items():
        n_true[a] += v
        n_pred[b] += v
    p_e = sum(n_true[k] * n_pred[k] for k in set(n_true) | set(n_pred)) / (n * n)
    if abs(1.0 - p_e) < 1e-12:
        return _result("cohen_kappa", None, n=n, n_subjects=len(_groups(records)),
                       reason="empty_denominator", p_o=p_o, p_e=p_e)
    return _result("cohen_kappa", (p_o - p_e) / (1.0 - p_e), n=n,
                   n_subjects=len(_groups(records)), chance_level=0.0,
                   p_o=p_o, p_e=p_e)


def macro_f1(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """`macro_f1`（**ITT**：弃权记为其真值类的 FN；`08 §9.2` 登记，禁止 micro 代替）。"""
    records = list(records)
    support, _, tp, pred = _counts(records)
    classes = sorted(k for k, v in support.items() if v > 0)
    if not classes:
        return _result("macro_f1", None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    per_class: dict[int, float | None] = {}
    for k in classes:
        fp = pred[k] - tp[k]
        fn = support[k] - tp[k]
        denom = 2 * tp[k] + fp + fn
        per_class[k] = (2 * tp[k] / denom) if denom else None
    present = [v for v in per_class.values() if v is not None]
    # micro：单标签多类下恒等于 accuracy，只作诊断
    all_classes = sorted(set(classes) | set(pred))
    tp_total = sum(tp[k] for k in classes)
    fp_total = sum(pred[k] - tp[k] for k in all_classes)
    fn_total = sum(support[k] - tp[k] for k in classes)
    micro_denom = 2 * tp_total + fp_total + fn_total
    micro = (2 * tp_total / micro_denom) if micro_denom else None
    chance = (1.0 / K) if K else (1.0 / len(classes))
    return _result(
        "macro_f1", (math.fsum(present) / len(present)) if present else None,
        n=len(records), n_subjects=len(_groups(records)), chance_level=chance,
        per_class_f1=per_class, micro_f1=micro,
        classes_in_macro=len(present), n_classes_declared=K,
    )


def micro_f1(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """只作诊断：单标签多类下等于 `accuracy`，**禁止**当多类主报告口径。"""
    records = list(records)
    support, _, tp, pred = _counts(records)
    classes = sorted(k for k, v in support.items() if v > 0)
    all_classes = sorted(set(classes) | set(pred))
    fp = sum(pred[k] - tp[k] for k in all_classes)
    fn = sum(support[k] - tp[k] for k in classes)
    denom = 2 * sum(tp[k] for k in classes) + fp + fn
    return _result(
        "micro_f1", (2 * sum(tp[k] for k in classes) / denom) if denom else None,
        n=len(records), n_subjects=len(_groups(records)),
        chance_level=(1.0 / K) if K else None, diagnostic_only=True,
    )


def accuracy(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """整体正确率（`decided` 口径）；**不平衡时禁止单独报告**（`12 §2`）。"""
    records = list(records)
    decided = [r for r in records if r.decided]
    if not decided:
        return _result("accuracy", None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    correct = sum(1 for r in decided if r.y_pred == r.y_true)
    return _result("accuracy", correct / len(decided), n=len(decided),
                   n_subjects=len(_groups(records)),
                   accuracy_itt=(correct / len(records)) if records else None)


def majority_baseline(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """恒判多数类的准确率（`12 §2`，`decided` 口径；`R-21` 的教训：必报）。"""
    records = list(records)
    support = Counter(r.y_true for r in records)
    n_dec = sum(1 for r in records if r.decided)
    if not support or n_dec == 0:
        return _result("majority_baseline", None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    best = max(support.values())
    return _result("majority_baseline", best / n_dec, n=n_dec,
                   n_subjects=len(_groups(records)))


def per_class_recall(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """逐类召回（`08 §9.2`；不平衡任务必报；检测类塌缩）。"""
    support, dec_support, tp, _ = _counts(records)
    recalls = {k: tp[k] / support[k] for k in sorted(support) if support[k] > 0}
    return _result("per_class_recall", recalls, n=len(records),
                   n_subjects=len(_groups(records)),
                   per_class_support={k: support[k] for k in sorted(support)})


def _auc_from_scores(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """秩和法 + 平均秩（tie 半分）；两侧任一为空 → None。"""
    if not pos or not neg:
        return None
    merged = sorted([*pos, *neg])

    def avg_rank(v: float) -> float:
        lo = bisect.bisect_left(merged, v)
        hi = bisect.bisect_right(merged, v)
        return (lo + 1 + hi) / 2.0

    r_pos = math.fsum(avg_rank(v) for v in pos)
    n_p, n_n = len(pos), len(neg)
    return (r_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def _scored(records: Sequence[Record]) -> list[Record]:
    return [r for r in records if r.decided and r.score is not None]


def auc(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """AUROC（二分类；`score` 必需；全同分恰好 0.5，不是 null）。"""
    records = list(records)
    scored = _scored(records)
    classes = {r.y_true for r in records if r.decided}
    if len(classes) > 2:
        return _result("auc", None, n=len(scored), n_subjects=len(_groups(records)),
                       chance_level=0.5, reason="multiclass_use_auc_macro")
    if any(r.decided and r.score is None for r in records):
        return _result("auc", None, n=len(scored), n_subjects=len(_groups(records)),
                       chance_level=0.5, reason="no_score")
    pos = [r.score for r in scored if r.y_true == 1]
    neg = [r.score for r in scored if r.y_true == 0]
    if not pos or not neg:
        return _result("auc", None, n=len(scored), n_subjects=len(_groups(records)),
                       chance_level=0.5, reason="no_positive_class" if not pos else "no_negative_class")
    return _result("auc", _auc_from_scores(pos, neg), n=len(scored),
                   n_subjects=len(_groups(records)), chance_level=0.5,
                   n_pos=len(pos), n_neg=len(neg))


def auc_macro(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """多类 one-vs-rest AUC 的算术平均（**macro**，不是 micro）。"""
    records = list(records)
    scored = _scored(records)
    if any(r.decided and r.score is None for r in records):
        return _result("auc_macro", None, n=len(scored), n_subjects=len(_groups(records)),
                       chance_level=0.5, reason="no_score")
    classes = sorted({r.y_true for r in records if r.decided})
    per_class: dict[int, float | None] = {}
    for k in classes:
        pos = [r.score for r in scored if r.y_true == k]
        neg = [r.score for r in scored if r.y_true != k]
        per_class[k] = _auc_from_scores(pos, neg)
    present = [v for v in per_class.values() if v is not None]
    return _result(
        "auc_macro", (math.fsum(present) / len(present)) if present else None,
        n=len(scored), n_subjects=len(_groups(records)), chance_level=0.5,
        per_class_auc=per_class, auc_macro_classes=len(present),
        n_classes_declared=K,
        fragile=(K is not None and len(present) < K) or len(present) < len(classes),
    )


def _step_ap(scored: Sequence[tuple[float, bool, str]]) -> tuple[float | None, float | None]:
    """step-AP（average precision）+ prevalence 基线。**禁止梯形法**。"""
    ordered = sorted(scored, key=lambda t: (-t[0], t[2]))
    n_pos = sum(1 for _, is_pos, _ in ordered if is_pos)
    if n_pos == 0:
        return None, None
    tp = fp = 0
    ap = 0.0
    for _, is_pos, _ in ordered:
        if is_pos:
            tp += 1
            ap += (1.0 / n_pos) * (tp / (tp + fp))
        else:
            fp += 1
    prevalence = n_pos / len(ordered)
    return ap, prevalence


def auprc(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """二分类 AUPRC（step-AP；chance_level = 正类患病率 `π` **不是 0.5**）。"""
    records = list(records)
    scored = _scored(records)
    classes = {r.y_true for r in records if r.decided}
    if len(classes) > 2:
        return _result("auprc", None, n=len(scored), n_subjects=len(_groups(records)),
                       reason="multiclass_use_auprc_macro")
    if any(r.decided and r.score is None for r in records):
        return _result("auprc", None, n=len(scored), n_subjects=len(_groups(records)),
                       reason="no_score")
    triples = [(r.score, r.y_true == 1, r.trial_id) for r in scored]
    ap, prevalence = _step_ap(triples)
    if ap is None:
        return _result("auprc", None, n=len(scored), n_subjects=len(_groups(records)),
                       reason="no_positive_class")
    return _result("auprc", ap, n=len(scored), n_subjects=len(_groups(records)),
                   chance_level=prevalence, auprc_baseline=prevalence,
                   n_pos=sum(1 for r in scored if r.y_true == 1),
                   n_neg=sum(1 for r in scored if r.y_true == 0))


def auprc_macro(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    """多类 one-vs-rest step-AP 的算术平均；chance = 平均患病率 = `1/K`。"""
    records = list(records)
    scored = _scored(records)
    if any(r.decided and r.score is None for r in records):
        return _result("auprc_macro", None, n=len(scored), n_subjects=len(_groups(records)),
                       reason="no_score")
    classes = sorted({r.y_true for r in records if r.decided})
    per_class: dict[int, float | None] = {}
    prevalence: dict[int, float | None] = {}
    for k in classes:
        triples = [(r.score, r.y_true == k, r.trial_id) for r in scored]
        ap, prev = _step_ap(triples)
        per_class[k] = ap
        prevalence[k] = prev
    present = [v for v in per_class.values() if v is not None]
    chance = (1.0 / K) if K else (1.0 / len(classes) if classes else None)
    return _result(
        "auprc_macro", (math.fsum(present) / len(present)) if present else None,
        n=len(scored), n_subjects=len(_groups(records)), chance_level=chance,
        per_class_auprc=per_class, per_class_prevalence=prevalence,
        auprc_macro_classes=len(present), n_classes_declared=K,
    )


def macro_instability(
    records: Sequence[Record],
    K: int | None = None,
    *,
    metric: str = "balanced_accuracy",
    delta_threshold: float = 0.10,
    min_support: int = 3,
) -> dict[str, Any]:
    """macro 被少数类主导的诊断（`12a §6.2`）：LOO 差值 + 支持度。"""
    records = list(records)
    support = Counter(r.y_true for r in records)
    classes = sorted(k for k, v in support.items() if v > 0)
    base = _value(records, K, metric)
    if len(classes) < 2:
        return {"macro_unstable": True, "macro_loo_delta": None, "rarest_class": None,
                "rarest_support": None, "base": base, "loo": None,
                "per_class_support": {k: support[k] for k in classes}}
    rarest = min(classes, key=lambda k: (support[k], k))
    loo = _value([r for r in records if r.y_true != rarest], K, metric)
    delta = (base - loo) if (base is not None and loo is not None) else None
    unstable = bool(
        min(support[k] for k in classes) < min_support
        or (delta is not None and abs(delta) > delta_threshold)
    )
    return {
        "macro_unstable": unstable,
        "macro_loo_delta": delta,
        "rarest_class": rarest,
        "rarest_support": support[rarest],
        "base": base,
        "loo": loo,
        "per_class_support": {k: support[k] for k in classes},
    }


# ---------------------------------------------------------------------------
# 行为层（单 run 可算的部分）
# ---------------------------------------------------------------------------

def _calibrated(records: Sequence[Record]) -> list[Record]:
    return [r for r in records if r.decided and r.confidence is not None]


def ece(records: Sequence[Record], *, bins: int = 10, mode: str = "equal_width") -> dict[str, Any]:
    """ECE（M=10；空箱贡献 0，**禁止**除以 `n_b`；`decided < 200` 不可报）。"""
    items = _calibrated(records)
    if not items:
        return _result("ece_" + mode, None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    if mode == "equal_width":
        def bin_of(idx: int, rec: Record) -> int:
            return min(int(rec.confidence * bins), bins - 1)
        keyed = [(bin_of(i, r), r) for i, r in enumerate(items)]
    elif mode == "equal_count":
        ordered = sorted(items, key=lambda r: (r.confidence, r.trial_id))
        n = len(ordered)
        keyed = [((rank * bins) // n, r) for rank, r in enumerate(ordered)]
    else:
        raise InputError("E_BIN_MODE", f"未知分箱模式 {mode!r}")
    buckets: dict[int, list[Record]] = {}
    for b, rec in keyed:
        buckets.setdefault(b, []).append(rec)
    n_total = len(items)
    ece_value = 0.0
    bin_stats: dict[int, dict[str, float]] = {}
    for b, recs in sorted(buckets.items()):
        acc = sum(1 for r in recs if r.y_pred == r.y_true) / len(recs)
        conf = math.fsum(r.confidence for r in recs) / len(recs)
        ece_value += (len(recs) / n_total) * abs(acc - conf)
        bin_stats[b] = {"n": len(recs), "acc": acc, "conf": conf}
    n_null = sum(1 for r in records if r.decided and r.confidence is None)
    n_empty = bins - len(buckets)
    name = "ece_equal_width" if mode == "equal_width" else "ece_equal_count"
    return _result(
        name, ece_value, n=n_total, n_subjects=len(_groups(records)),
        n_empty_bins=n_empty, bin_stats=bin_stats,
        n_null_confidence=n_null,
        reportable=(n_total >= 200),
        reason=None if n_total >= 200 else "insufficient_decided_for_ece",
    )


def brier_score(records: Sequence[Record]) -> dict[str, Any]:
    """标量置信度版 Brier（K>2 有偏；`brier_kind="top1_scalar"`）。"""
    items = _calibrated(records)
    if not items:
        return _result("brier_score", None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    value = math.fsum(
        (r.confidence - (1.0 if r.y_pred == r.y_true else 0.0)) ** 2 for r in items
    ) / len(items)
    return _result("brier_score", value, n=len(items), n_subjects=len(_groups(records)),
                   brier_kind="top1_scalar")


def overconfidence_gap(records: Sequence[Record]) -> dict[str, Any]:
    """`mean(confidence) − accuracy`（同一子集；正 = 过度自信）。"""
    items = _calibrated(records)
    if not items:
        return _result("overconfidence_gap", None, n=0, n_subjects=len(_groups(records)),
                       reason="empty_denominator")
    mean_conf = math.fsum(r.confidence for r in items) / len(items)
    acc = sum(1 for r in items if r.y_pred == r.y_true) / len(items)
    return _result("overconfidence_gap", mean_conf - acc, n=len(items),
                   n_subjects=len(_groups(records)), chance_level=0.0)


def confidence_auroc(records: Sequence[Record]) -> dict[str, Any]:
    """用 `confidence` 判别"对/错"（判别力 ≠ 校准；全对/全错 → null）。"""
    items = _calibrated(records)
    pos = [r.confidence for r in items if r.y_pred == r.y_true]
    neg = [r.confidence for r in items if r.y_pred != r.y_true]
    if not pos or not neg:
        return _result("confidence_auroc", None, n=len(items),
                       n_subjects=len(_groups(records)), chance_level=0.5,
                       reason="no_positive_class" if not pos else "no_negative_class")
    value = _auc_from_scores(pos, neg)
    constant = len({r.confidence for r in items}) == 1
    return _result("confidence_auroc", value, n=len(items),
                   n_subjects=len(_groups(records)), chance_level=0.5,
                   n_correct=len(pos), n_wrong=len(neg),
                   constant_scores=constant)


def confidently_wrong_rate(records: Sequence[Record], *, tau: float = 0.8) -> dict[str, Any]:
    """两个分母两个名字（`12a §3.5`）。

    主口径（`08 §9.2`）：`|c≥τ ∧ wrong| / |all wrong|`；
    诊断口径（`12 §5` 的语义）：`|c≥τ ∧ wrong| / |c≥τ|`，只进分析产物。
    """
    if not (0.0 <= tau <= 1.0):
        raise InputError("E_TAU", f"tau={tau} 不在 [0,1]")
    items = _calibrated(records)
    wrong = [r for r in items if r.y_pred != r.y_true]
    high = [r for r in items if r.confidence >= tau]
    high_wrong = [r for r in items if r.confidence >= tau and r.y_pred != r.y_true]
    primary = _safe_div(len(high_wrong), len(wrong))
    highconf_version = _safe_div(len(high_wrong), len(high))
    return _result(
        "confidently_wrong_rate", primary, n=len(items), n_subjects=len(_groups(records)),
        tau=tau, n_wrong=len(wrong), n_high_conf=len(high), n_high_conf_wrong=len(high_wrong),
        confidently_wrong_rate_of_highconf=highconf_version,
        reason=None if primary is not None else "empty_denominator",
    )


def coverage(records: Sequence[Record], *, n_expected: int | None = None) -> dict[str, Any]:
    """覆盖率（失败 ≠ 弃权；`INV-015`）。`n_expected` 来自 `splits.json`。"""
    records = list(records)
    n_recorded = len(records)
    n_decided = sum(1 for r in records if r.decided)
    expected = n_recorded if n_expected is None else n_expected
    failed = expected - n_recorded
    if failed < 0:
        raise InputError("E_EXPECTED_LT_RECORDED",
                         f"n_expected={expected} < 记录数 {n_recorded}")
    return _result(
        "coverage", (n_decided / expected) if expected else None,
        n=expected, n_subjects=len(_groups(records)),
        coverage_all=(n_decided / expected) if expected else None,
        coverage_attempted=(n_decided / n_recorded) if n_recorded else None,
        n_expected=expected, n_recorded=n_recorded, n_decided=n_decided,
        failed_trials=failed,
        reason=None if expected else "empty_denominator",
    )


def undecided_count(records: Sequence[Record]) -> dict[str, Any]:
    n = sum(1 for r in records if not r.decided)
    return _result("undecided_count", n, n=len(records),
                   n_subjects=len(_groups(records)))


def undecided_by_class(records: Sequence[Record], K: int | None = None) -> dict[str, Any]:
    counts = Counter(r.y_true for r in records if not r.decided)
    classes = sorted({r.y_true for r in records})
    return _result("undecided_by_class", {k: counts[k] for k in classes},
                   n=len(records), n_subjects=len(_groups(records)))


# ---------------------------------------------------------------------------
# 行为层（跨 run —— 落 `analysis.json`，`03 §5.1bis`）
# ---------------------------------------------------------------------------

def prediction_flip_rate(runs: Sequence[Sequence[Record]]) -> dict[str, Any]:
    """逐 trial **成对**翻转率（`12 §6ter`；跨重跑，N≥2）。"""
    runs = [list(run) for run in runs]
    if len(runs) < 2:
        return _result("prediction_flip_rate", None, scope="run",
                       reason="insufficient_repeats", n_repeats=len(runs))
    maps = [{r.trial_id: r for r in run} for run in runs]
    common = sorted(set.intersection(*[set(m) for m in maps]))
    pairs = len(runs) * (len(runs) - 1) // 2
    per_trial: dict[str, float] = {}
    decision_flips = 0
    per_group: dict[str, list[float]] = {}
    for tid in common:
        recs = [m[tid] for m in maps]
        if not all(r.decided for r in recs):
            continue
        diffs = sum(
            1 for i, j in itertools.combinations(range(len(recs)), 2)
            if recs[i].y_pred != recs[j].y_pred
        )
        per_trial[tid] = diffs / pairs
        per_group.setdefault(recs[0].group_key, []).append(per_trial[tid])
    for tid in common:
        recs = [m[tid] for m in maps]
        if len({r.decided for r in recs}) > 1:
            decision_flips += 1
    if not per_trial:
        return _result("prediction_flip_rate", None, scope="run",
                       reason="no_trials_decided_in_all_repeats", n_repeats=len(runs))
    group_means = {g: math.fsum(v) / len(v) for g, v in per_group.items()}
    return _result(
        "prediction_flip_rate",
        math.fsum(per_trial.values()) / len(per_trial), scope="run",
        n=len(per_trial), n_subjects=len(group_means), n_repeats=len(runs),
        subject_mean=(math.fsum(group_means.values()) / len(group_means)),
        per_group=group_means,
        decision_flip_rate=decision_flips / len(common),
        trials_common=len(common),
    )


def dissent_rate(verdicts: Sequence[str]) -> dict[str, Any]:
    """`needs_revision`/`reject` 占**轮次**的比例（不是 reviewer 条数）。"""
    verdicts = list(verdicts)
    bad = [v for v in verdicts if v not in VERDICTS]
    if bad:
        raise InputError("E_VERDICT", f"非法 verdict：{bad[:3]}")
    if not verdicts:
        return _result("dissent_rate", None, scope="run", n=0, reason="empty_denominator")
    n = sum(1 for v in verdicts if v != "pass")
    return _result("dissent_rate", n / len(verdicts), scope="run",
                   n=len(verdicts), n_dissent=n)


def severity_drift(rounds: Sequence[Sequence[str]]) -> dict[str, Any]:
    """轮次间严厉度漂移（空轮 → `null`，禁止记 0；序数等距性未定 → 描述性）。"""
    per_round: list[float | None] = []
    for i, findings in enumerate(rounds):
        values = []
        for sev in findings:
            key = str(sev).lower()
            if key not in SEVERITY_VALUE:
                raise InputError("E_SEVERITY", f"第 {i} 轮非法 severity：{sev!r}")
            values.append(SEVERITY_VALUE[key])
        per_round.append((math.fsum(values) / len(values)) if values else None)
    seen = [v for v in per_round if v is not None]
    adjacent = [
        per_round[i + 1] - per_round[i]
        for i in range(len(per_round) - 1)
        if per_round[i] is not None and per_round[i + 1] is not None
    ]
    total = (seen[-1] - seen[0]) if len(seen) >= 2 else None
    return _result(
        "severity_drift", (math.fsum(adjacent) / len(adjacent)) if adjacent else None,
        scope="run", n=len(rounds),
        severity_drift_adjacent=((math.fsum(adjacent) / len(adjacent)) if adjacent else None),
        severity_drift_total=total,
        per_round=per_round,
        n_findings_per_round=[len(f) for f in rounds],
        reason=None if adjacent else "empty_denominator",
    )


def b0_band(theta: Sequence[float]) -> dict[str, Any]:
    """`B0_band` / `B0-reflect_band`：95% **预测区间**（`12a §3.8`）。

    `value` = 半宽（用于"|效应| > 半宽"的门槛）；`band` = `[mean−half, mean+half]`。
    """
    values = [float(v) for v in theta]
    n = len(values)
    if n < 2:
        return _result("B0_band", None, scope="run", n=n, reason="insufficient_repeats")
    mean = math.fsum(values) / n
    sd = statistics.stdev(values)
    df = n - 1
    t_crit = T_975.get(df, 2.0)
    half = t_crit * sd * math.sqrt(1.0 + 1.0 / n)
    ordered = sorted(values)
    pct = [percentile7(ordered, 0.025), percentile7(ordered, 0.975)]
    return _result(
        "B0_band", half, scope="run", n=n,
        half_width=half,
        mean=mean, sd=sd, t_crit=t_crit, band=[mean - half, mean + half],
        percentile_band=pct,
        meets_min_repeats=(n >= 10),
        degenerate=(sd == 0.0),
        usable_as_threshold=(n >= 10 and sd > 0.0),
        sd_relative_se=(1.0 / math.sqrt(2.0 * (n - 1))),
        band_source="measured",
    )


# ---------------------------------------------------------------------------
# 成本层
# ---------------------------------------------------------------------------

def tokens_per_run(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """总 token（prompt+completion；**失败调用也计入**；来源必须同源）。"""
    calls = list(calls)
    sources = {c.get("token_source") for c in calls if c.get("token_source") is not None}
    if len(sources) > 1:
        raise InputError("E_TOKEN_SOURCE_MIXED", f"token_source 混用：{sorted(sources)}")
    prompt = completion = 0
    failed = 0
    for i, call in enumerate(calls):
        for key in ("prompt_tokens", "completion_tokens"):
            value = call.get(key, 0)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise InputError("E_TOKEN_TYPE", f"call[{i}].{key}={value!r} 非非负整数")
        prompt += call.get("prompt_tokens", 0)
        completion += call.get("completion_tokens", 0)
        if call.get("failed"):
            failed += 1
    return _result(
        "tokens_per_run", prompt + completion, scope="run", n=len(calls),
        prompt_tokens=prompt, completion_tokens=completion,
        n_calls=len(calls), failed_calls=failed,
        token_source=(sources.pop() if len(sources) == 1 else None),
    )


def prompt_tokens_by_role(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """按角色分解 prompt token（五角色；**求和必须等于总数**，否则报错）。"""
    calls = list(calls)
    by_role: dict[str, int] = {role: 0 for role in ROLES}
    total = 0
    for i, call in enumerate(calls):
        role = call.get("role")
        if role not in by_role:
            raise InputError("E_ROLE_UNKNOWN", f"call[{i}].role={role!r} 不在五角色内")
        value = call.get("prompt_tokens", 0)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise InputError("E_TOKEN_TYPE", f"call[{i}].prompt_tokens={value!r} 非非负整数")
        by_role[role] += value
        total += value
    if sum(by_role.values()) != total:
        raise InputError("E_ROLE_SUM_MISMATCH",
                         f"角色求和 {sum(by_role.values())} != 总计 {total}")
    return _result("prompt_tokens_by_role", by_role, scope="run", n=len(calls),
                   prompt_total=total, roles=ROLES)


def tokens_per_correct_trial(tokens_per_run_value: int, n_correct_itt: int) -> dict[str, Any]:
    """成本-精度唯一标量（**跨 run**，`03 §5.1bis`）；零正确 → null + 排序末位。"""
    if n_correct_itt < 0:
        raise InputError("E_N_CORRECT", f"n_correct_itt={n_correct_itt} 为负")
    if n_correct_itt == 0:
        return _result("tokens_per_correct_trial", None, scope="run",
                       reason="zero_correct", rank_last=True,
                       tokens_per_run=tokens_per_run_value, n_correct_itt=0)
    return _result("tokens_per_correct_trial",
                   tokens_per_run_value / n_correct_itt, scope="run",
                   tokens_per_run=tokens_per_run_value, n_correct_itt=n_correct_itt,
                   rank_last=False)


# ---------------------------------------------------------------------------
# 内部：单值 metric（供 bootstrap / permutation 复用；可冻结类集合）
# ---------------------------------------------------------------------------

def _classes(records: Sequence[Record]) -> tuple[int, ...]:
    return tuple(sorted({r.y_true for r in records}))


def _value(
    records: Sequence[Record],
    K: int | None,
    metric: str,
    frozen: tuple[int, ...] | None = None,
) -> float | None:
    """返回标量；定义不成立 → None（调用方决定如何记 reason）。"""
    records = list(records)
    support, dec_support, tp, pred = _counts(records)
    classes = frozen if frozen is not None else _classes(records)
    if not classes:
        return None

    if metric in ("balanced_accuracy", "macro_f1", "auc_macro", "auprc_macro"):
        # 类集合冻结：任一冻结类在样本中消失 → 作废（改变 estimand）
        for k in classes:
            if support.get(k, 0) == 0:
                return None

    if metric == "balanced_accuracy":
        if len(classes) <= 1:
            return None
        recalls = [tp[k] / support[k] for k in classes if support[k] > 0]
        return (math.fsum(recalls) / len(recalls)) if recalls else None

    if metric == "balanced_accuracy_decided":
        present = [k for k in classes if dec_support.get(k, 0) > 0]
        if not present:
            return None
        return math.fsum(tp[k] / dec_support[k] for k in present) / len(present)

    if metric == "macro_f1":
        per_class = []
        for k in classes:
            fp = pred.get(k, 0) - tp[k]
            fn = support[k] - tp[k]
            denom = 2 * tp[k] + fp + fn
            if denom == 0:
                return None
            per_class.append(2 * tp[k] / denom)
        return (math.fsum(per_class) / len(per_class)) if per_class else None

    if metric == "micro_f1":
        all_classes = sorted(set(classes) | set(pred))
        fp = sum(pred.get(k, 0) - tp[k] for k in all_classes)
        fn = sum(support[k] - tp[k] for k in classes)
        tp_total = sum(tp.get(k, 0) for k in classes)
        denom = 2 * tp_total + fp + fn
        return (2 * tp_total / denom) if denom else None

    if metric == "cohen_kappa":
        pairs = Counter((r.y_true, r.y_pred) for r in records if r.decided)
        n = sum(pairs.values())
        if n == 0:
            return None
        p_o = sum(v for (a, b), v in pairs.items() if a == b) / n
        n_true: Counter = Counter()
        n_pred: Counter = Counter()
        for (a, b), v in pairs.items():
            n_true[a] += v
            n_pred[b] += v
        p_e = sum(n_true[k] * n_pred[k] for k in set(n_true) | set(n_pred)) / (n * n)
        if abs(1.0 - p_e) < 1e-12:
            return None
        return (p_o - p_e) / (1.0 - p_e)

    if metric == "accuracy":
        decided = [r for r in records if r.decided]
        if not decided:
            return None
        return sum(1 for r in decided if r.y_pred == r.y_true) / len(decided)

    if metric == "majority_baseline":
        n_dec = sum(1 for r in records if r.decided)
        if n_dec == 0:
            return None
        return max(support.values()) / n_dec

    if metric == "auc":
        scored = _scored(records)
        if len({r.y_true for r in records if r.decided}) > 2:
            return None
        if any(r.decided and r.score is None for r in records):
            return None
        pos = [r.score for r in scored if r.y_true == 1]
        neg = [r.score for r in scored if r.y_true == 0]
        return _auc_from_scores(pos, neg)

    if metric == "auc_macro":
        scored = _scored(records)
        if any(r.decided and r.score is None for r in records):
            return None
        per_class = []
        for k in classes:
            pos = [r.score for r in scored if r.y_true == k]
            neg = [r.score for r in scored if r.y_true != k]
            value = _auc_from_scores(pos, neg)
            if value is None:
                return None
            per_class.append(value)
        return (math.fsum(per_class) / len(per_class)) if per_class else None

    if metric == "auprc":
        scored = _scored(records)
        if len({r.y_true for r in records if r.decided}) > 2:
            return None
        if any(r.decided and r.score is None for r in records):
            return None
        ap, _ = _step_ap([(r.score, r.y_true == 1, r.trial_id) for r in scored])
        return ap

    if metric == "auprc_macro":
        scored = _scored(records)
        if any(r.decided and r.score is None for r in records):
            return None
        per_class = []
        for k in classes:
            ap, _ = _step_ap([(r.score, r.y_true == k, r.trial_id) for r in scored])
            if ap is None:
                return None
            per_class.append(ap)
        return (math.fsum(per_class) / len(per_class)) if per_class else None

    raise InputError("E_METRIC", f"未知指标 {metric!r}")


# ---------------------------------------------------------------------------
# 聚类统计
# ---------------------------------------------------------------------------

def cluster_bootstrap(
    records: Sequence[Record],
    *,
    K: int | None = None,
    metric: str = "balanced_accuracy",
    B: int = 10_000,
    master_seed: int,
    min_groups: int = 5,
    max_undefined: float = 0.01,
) -> dict[str, Any]:
    """按**组键**整组重抽的聚类 bootstrap（`12a §5.2`）。

    - 抽键不抽 trial；重复组重复计入；
    - 类集合冻结：重抽样丢类 → 该次作废；未定义比例 > `max_undefined` → CI = null；
    - `G < 5` → CI = null + `ci_method="not_computed"`（`08 §9.3` 第 4 条）。
    """
    records = list(records)
    keys = _groups(records)
    G = len(keys)
    frozen = _classes(records)
    observed = _value(records, K, metric, frozen)
    base = {
        "name": metric,
        "value": observed,
        "scope": "trial",
        "n": len(records),
        "n_subjects": G,
        "ci95": None,
        "ci_method": "not_computed",
        "b_eff": 0,
        "n_undefined": 0,
        "mean_unique_groups": None,
        "ci_anti_conservative": G < 20,
    }
    if B <= 0:
        return {**base, "reason": "bootstrap_disabled"}
    if G < 2:
        return {**base, "reason": "single_group"}
    if G < min_groups:
        return {**base, "reason": "insufficient_groups"}
    by_key = {k: [r for r in records if r.group_key == k] for k in keys}
    rng = random.Random(derive_seed(master_seed, "bootstrap", metric))
    stats: list[float] = []
    n_undefined = 0
    unique_counts: list[int] = []
    for _ in range(B):
        drawn = [keys[rng.randrange(G)] for _ in range(G)]
        sample = [r for k in drawn for r in by_key[k]]
        theta = _value(sample, K, metric, frozen)
        if theta is None:
            n_undefined += 1
            continue
        stats.append(theta)
        unique_counts.append(len(set(drawn)))
    if n_undefined / B > max_undefined:
        return {**base, "n_undefined": n_undefined,
                "reason": "bootstrap_degenerate"}
    stats.sort()
    ci = [percentile7(stats, 0.025), percentile7(stats, 0.975)]
    degenerate = (ci[1] - ci[0]) == 0.0
    return {
        **base,
        "ci95": ci,
        "ci_method": "subject_bootstrap",
        "b_eff": len(stats),
        "n_undefined": n_undefined,
        "mean_unique_groups": (math.fsum(unique_counts) / len(unique_counts)) if unique_counts else None,
        "ci_degenerate": degenerate,
    }


def _multinomial(counts: Sequence[int]) -> int:
    total = sum(counts)
    out = 1
    remaining = total
    for c in sorted(counts)[:-1]:
        out *= math.comb(remaining, c)
        remaining -= c
    return out


def _group_arrangements(labels: Sequence[int]) -> list[tuple[int, ...]]:
    """一组标签的全部**不同**排列（多重大小 = multinomial）。"""
    counts = sorted(Counter(labels).items())
    n = len(labels)
    results: list[tuple[int, ...]] = []

    def rec(slots: list[int | None], idx: int) -> None:
        if idx == len(counts):
            results.append(tuple(slots))  # type: ignore[arg-type]
            return
        label, count = counts[idx]
        free = [i for i, v in enumerate(slots) if v is None]
        for combo in itertools.combinations(free, count):
            for pos in combo:
                slots[pos] = label
            rec(slots, idx + 1)
            for pos in combo:
                slots[pos] = None

    rec([None] * n, 0)
    return results


def within_group_permutation(
    records: Sequence[Record],
    *,
    K: int | None = None,
    metric: str = "balanced_accuracy",
    T: int = 10_000,
    master_seed: int,
    two_sided: bool = False,
) -> dict[str, Any]:
    """**组内**置换检验（`12a §5.3`）：组内类计数是不变量；`E ≤ T` 时精确枚举。"""
    records = list(records)
    groups = _groups(records)
    frozen = _classes(records)
    observed = _value(records, K, metric, frozen)
    base = {
        "name": metric,
        "value": observed,
        "scope": "trial",
        "n": len(records),
        "n_subjects": len(groups),
        "p": None,
        "method": "not_run",
        "n_permutations": 0,
        "two_sided": two_sided,
    }
    if observed is None:
        return {**base, "reason": "metric_undefined"}
    if T <= 0:
        return {**base, "reason": "permutation_disabled"}
    by_group = {g: [r for r in records if r.group_key == g] for g in groups}
    total = 1
    for g in groups:
        total *= _multinomial(list(Counter(r.y_true for r in by_group[g]).values()))
    if total <= T:
        arrangements = {g: _group_arrangements([r.y_true for r in by_group[g]]) for g in groups}
        count_ge = 0
        enumerations = 0
        for combo in itertools.product(*[arrangements[g] for g in groups]):
            permuted: list[Record] = []
            for g, labels in zip(groups, combo):
                permuted.extend(replace(r, y_true=lab) for r, lab in zip(by_group[g], labels))
            theta = _value(permuted, K, metric, frozen)
            if theta is None:
                continue
            enumerations += 1
            if (abs(theta) >= abs(observed)) if two_sided else (theta >= observed):
                count_ge += 1
        p = count_ge / total if total else None
        return {**base, "p": p, "method": "exact_enumeration",
                "n_permutations": total, "count_ge": count_ge,
                "n_defined": enumerations}
    rng = random.Random(derive_seed(master_seed, "perm", metric))
    nulls: list[float] = []
    count_ge = 0
    for _ in range(T):
        permuted = []
        for g in groups:
            labels = [r.y_true for r in by_group[g]]
            rng.shuffle(labels)
            permuted.extend(replace(r, y_true=lab) for r, lab in zip(by_group[g], labels))
        theta = _value(permuted, K, metric, frozen)
        if theta is None:  # 组内置换保持类计数，理论不会发生
            raise InputError("E_PERM_UNDEFINED", "组内置换后指标未定义（不应发生）")
        nulls.append(theta)
        if (abs(theta) >= abs(observed)) if two_sided else (theta >= observed):
            count_ge += 1
    nulls.sort()
    null_mean = math.fsum(nulls) / len(nulls)
    null_sd = statistics.stdev(nulls) if len(nulls) > 1 else 0.0
    p = (1 + count_ge) / (1 + T)
    return {
        **base,
        "p": p,
        "method": "conditional_label_permutation",
        "n_permutations": T,
        "count_ge": count_ge,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "null_p95": percentile7(nulls, 0.95),
        "null_min": nulls[0],
        "null_max": nulls[-1],
    }


def paired_bootstrap(
    diffs: Sequence[float], *, B: int = 10_000, master_seed: int,
    metric_name: str = "paired_effect",
) -> dict[str, Any]:
    """被试级配对差的整组 bootstrap（`12a §5.4`）。"""
    values = [float(d) for d in diffs]
    n = len(values)
    if n < 2:
        return {"name": metric_name, "value": _mean(values), "n_subjects": n,
                "ci95": None, "ci_method": "not_computed", "reason": "insufficient_groups"}
    if B <= 0:
        return {"name": metric_name, "value": _mean(values), "n_subjects": n,
                "ci95": None, "ci_method": "not_computed", "reason": "bootstrap_disabled"}
    rng = random.Random(derive_seed(master_seed, "bootstrap_pair", metric_name))
    stats = []
    for _ in range(B):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(math.fsum(sample) / n)
    stats.sort()
    return {"name": metric_name, "value": _mean(values), "n_subjects": n,
            "ci95": [percentile7(stats, 0.025), percentile7(stats, 0.975)],
            "ci_method": "subject_bootstrap", "b_eff": len(stats)}


def paired_signflip(
    diffs: Sequence[float], *, T: int = 10_000, master_seed: int,
    metric_name: str = "paired_effect", two_sided: bool = True,
) -> dict[str, Any]:
    """符号翻转置换（H0：Δ 关于 0 对称；`12a §5.4`）。"""
    values = [float(d) for d in diffs]
    n = len(values)
    observed = _mean(values)
    if n == 0:
        return {"name": metric_name, "value": None, "p": None, "reason": "empty"}
    if T <= 0:
        return {"name": metric_name, "value": observed, "p": None,
                "reason": "permutation_disabled"}
    rng = random.Random(derive_seed(master_seed, "signflip", metric_name))
    count = 0
    for _ in range(T):
        stat = math.fsum(d if rng.random() < 0.5 else -d for d in values) / n
        if (abs(stat) >= abs(observed)) if two_sided else (stat >= observed):
            count += 1
    return {"name": metric_name, "value": observed, "p": (1 + count) / (1 + T),
            "method": "sign_flip", "n_permutations": T, "n_subjects": n,
            "two_sided": two_sided}


def cohen_d_paired(diffs: Sequence[float]) -> dict[str, Any]:
    values = [float(d) for d in diffs]
    if len(values) < 2:
        return {"name": "cohen_d_paired", "value": None, "reason": "insufficient_groups"}
    sd = statistics.stdev(values)
    if sd == 0.0:
        return {"name": "cohen_d_paired", "value": None, "reason": "zero_variance"}
    return {"name": "cohen_d_paired", "value": _mean(values) / sd}


def rank_biserial(diffs: Sequence[float]) -> dict[str, Any]:
    """非参数配对效应量：`(R₊ − R₋)/(R₊ + R₋)`，零差值丢弃。"""
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return {"name": "rank_biserial", "value": None, "reason": "zero_variance"}
    order = sorted(range(len(nonzero)), key=lambda i: abs(nonzero[i]))
    ranks = [0.0] * len(nonzero)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(nonzero[order[j + 1]]) == abs(nonzero[order[i]]):
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    r_plus = math.fsum(ranks[i] for i, d in enumerate(nonzero) if d > 0)
    r_minus = math.fsum(ranks[i] for i, d in enumerate(nonzero) if d < 0)
    total = r_plus + r_minus
    return {"name": "rank_biserial", "value": ((r_plus - r_minus) / total) if total else None,
            "r_plus": r_plus, "r_minus": r_minus}


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Holm–Bonferroni（FWER，确认性；`12 §6quinquies.2`）。"""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    rejected = [False] * m
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, p_values[idx] * (m - rank))
        running = max(running, adj)
        adjusted[idx] = running
        rejected[idx] = running <= alpha
    return [{"p_raw": p_values[i], "p_adjusted": adjusted[i], "rejected": rejected[i]}
            for i in range(m)]


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Benjamini–Hochberg（FDR，探索性；`12 §6quinquies.2`）。"""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    rejected = [False] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        adj = min(1.0, p_values[idx] * m / (rank + 1))
        running = min(running, adj)
        adjusted[idx] = running
        rejected[idx] = running <= alpha
    return [{"p_raw": p_values[i], "p_adjusted": adjusted[i], "rejected": rejected[i]}
            for i in range(m)]


# ---------------------------------------------------------------------------
# MDE（最小可检出差异）
# ---------------------------------------------------------------------------

def sigma_d_from(sigma_ba_pp: float, rho: float) -> float:
    """配对差 SD：`σ_d = σ_BA·sqrt(2(1−ρ))`（`12a §7.2`）。"""
    if not (0.0 <= rho < 1.0):
        raise InputError("E_RHO", f"rho={rho} 不在 [0,1)")
    if sigma_ba_pp < 0:
        raise InputError("E_SIGMA", f"sigma_ba_pp={sigma_ba_pp} 为负")
    return sigma_ba_pp * math.sqrt(2.0 * (1.0 - rho))


def mde_paired(
    n_subjects: int, sigma_d_pp: float, *, alpha: float = 0.05,
    power: float = 0.80, n_comparisons: int = 1,
) -> float:
    """配对双侧 MDE（pp）：`(z_{1−α/(2n_cmp)} + z_power)·σ_d/√G`。"""
    if not isinstance(n_subjects, int) or n_subjects < 1:
        raise InputError("E_N_SUBJECTS", f"n_subjects={n_subjects!r} 必须是正整数")
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        raise InputError("E_ALPHA_POWER", "alpha/power 必须在 (0,1)")
    if not isinstance(n_comparisons, int) or n_comparisons < 1:
        raise InputError("E_N_COMPARISONS", "n_comparisons 必须是正整数")
    z_alpha = statistics.NormalDist().inv_cdf(1.0 - alpha / (2.0 * n_comparisons))
    z_power = statistics.NormalDist().inv_cdf(power)
    return (z_alpha + z_power) * sigma_d_pp / math.sqrt(n_subjects)


def mde_vs_chance(
    n_subjects: int, sigma_ba_pp: float, *, alpha: float = 0.05, power: float = 0.80,
) -> float:
    """单臂 vs chance（单侧）：`(z_{1−α} + z_power)·σ_BA/√G`。"""
    if not isinstance(n_subjects, int) or n_subjects < 1:
        raise InputError("E_N_SUBJECTS", f"n_subjects={n_subjects!r} 必须是正整数")
    z_alpha = statistics.NormalDist().inv_cdf(1.0 - alpha)
    z_power = statistics.NormalDist().inv_cdf(power)
    return (z_alpha + z_power) * sigma_ba_pp / math.sqrt(n_subjects)


def mde_table(
    n_subjects: Iterable[int],
    K: int,
    *,
    sigma_d_pp: float | None = None,
    sigma_ba_pp: float = 15.0,
    rho: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.80,
    n_comparisons: int = 1,
    n_shot: int = 0,
    preregistered: bool = True,
    n_per_class: int | None = None,
    min_trials_per_class: int | None = None,
    sigma_source: str | None = None,
) -> list[dict[str, Any]]:
    """MDE 表（输入被试数与 K；`12a §7.1–§7.5`）。

    **σ_d 是假设，不是客观量**：每行都带 `sigma_d_pp` / `sigma_ba_pp` / `rho` /
    `sigma_source`；报告 MDE 时**必须**一起给出，否则读者会误以为 MDE 客观。
    """
    if not isinstance(K, int) or K < 2:
        raise InputError("E_K", f"K={K!r} 必须是 ≥2 的整数")
    if sigma_d_pp is not None and sigma_d_pp < 0:
        raise InputError("E_SIGMA", f"sigma_d_pp={sigma_d_pp} 为负")
    if n_shot < 0:
        raise InputError("E_N_SHOT", f"n_shot={n_shot} 为负")
    if sigma_d_pp is None:
        sd = sigma_d_from(sigma_ba_pp, rho)
        source = sigma_source or "derived"
    else:
        sd = sigma_d_pp
        source = sigma_source or "assumed"
    if source not in ("assumed", "derived", "pilot_measured"):
        raise InputError("E_SIGMA_SOURCE", f"未知 sigma_source={source!r}")
    rows: list[dict[str, Any]] = []
    for G in n_subjects:
        if not isinstance(G, int) or G < 1:
            raise InputError("E_N_SUBJECTS", f"n_subjects 内出现 {G!r}")
        mde = mde_paired(G, sd, alpha=alpha, power=power, n_comparisons=n_comparisons)
        mde_fwer3 = mde_paired(G, sd, alpha=alpha, power=power, n_comparisons=3)
        if G < 5:
            claim_level = "none"
        elif G < 20:
            claim_level = "directional"
        else:
            claim_level = "confirmatory" if (n_shot == 0 and preregistered) else "directional"
        feasible = None
        if n_per_class is not None and min_trials_per_class is not None:
            feasible = n_per_class >= min_trials_per_class
        rows.append({
            "n_subjects": G,
            "K": K,
            "chance_level": 1.0 / K,
            "mde_pp": mde,
            "mde_pp_fwer3": mde_fwer3,
            "mde_chance_relative": mde / (100.0 * (1.0 - 1.0 / K)),
            "sigma_d_pp": sd,
            "sigma_ba_pp": sigma_ba_pp,
            "rho": rho,
            "sigma_source": source,
            "alpha": alpha,
            "power": power,
            "n_comparisons": n_comparisons,
            "n_shot": n_shot,
            "claim_level": claim_level,
            "three_arm_claims_allowed": G >= 20,
            "feasible_main_analysis": feasible,
            "n_per_class": n_per_class,
            "min_trials_per_class": min_trials_per_class,
        })
    return rows


def format_mde_table(rows: Sequence[dict[str, Any]]) -> str:
    """人读表格；**表头必须带 σ 假设**（`rho` 与 `sigma_source`）。"""
    if not rows:
        return "(空表)"
    first = rows[0]
    lines = [
        f"MDE 表 · K={first['K']} · σ_d={first['sigma_d_pp']:.2f}pp "
        f"(σ_BA={first['sigma_ba_pp']:.1f}pp, ρ={first['rho']:.2f}, "
        f"source={first['sigma_source']}) · α={first['alpha']} · power={first['power']}",
        "",
        f"{'G':>4} {'mde_pp':>8} {'fwer3':>8} {'rel_chance':>11} "
        f"{'claim_level':>12} {'3arm_ok':>8}",
        "-" * 60,
    ]
    for row in rows:
        lines.append(
            f"{row['n_subjects']:>4} {row['mde_pp']:>8.2f} {row['mde_pp_fwer3']:>8.2f} "
            f"{row['mde_chance_relative']:>11.4f} {row['claim_level']:>12} "
            f"{str(row['three_arm_claims_allowed']):>8}"
        )
    lines += [
        "",
        "⚠️ MDE 对 σ_d 假设高度敏感：报告时必须同时给出 σ_d / ρ / sigma_source；",
        "   G < 20 时不得做三臂显著性主张（只能报效应量 + CI + 明确「功效不足」）；",
        "   观测效应 < MDE 时只能写「在现有样本量下不可判定」，不得写「无差异」。",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 汇总（单 run）
# ---------------------------------------------------------------------------

def evaluate_run(
    records: Sequence[Record],
    *,
    K: int | None = None,
    master_seed: int | None = None,
    bootstrap: int = 0,
    permutations: int = 0,
    n_expected: int | None = None,
    tau: float = 0.8,
) -> dict[str, Any]:
    """单 run 的三层指标汇总（跨 run 指标见 `analysis_only` 段）。"""
    records = list(records)
    K = K if K is not None else infer_K(records)
    validate_records(records, K=K)
    n_subjects = len(_groups(records))
    classes = sorted({r.y_true for r in records})
    binary = len(classes) == 2
    metrics: list[dict[str, Any]] = [
        balanced_accuracy(records, K),
        cohen_kappa(records, K),
        macro_f1(records, K),
        micro_f1(records, K),
        accuracy(records, K),
        majority_baseline(records, K),
        per_class_recall(records, K),
        coverage(records, n_expected=n_expected),
        undecided_count(records),
        undecided_by_class(records, K),
        ece(records, mode="equal_width"),
        ece(records, mode="equal_count"),
        brier_score(records),
        overconfidence_gap(records),
        confidence_auroc(records),
        confidently_wrong_rate(records, tau=tau),
    ]
    if binary:
        metrics += [auc(records, K), auprc(records, K)]
    else:
        metrics += [auc_macro(records, K), auprc_macro(records, K)]
    diagnostics = {
        "macro_instability": macro_instability(records, K),
        "estimand_note": ("水平指标用 pooled 估计量 + 聚类 bootstrap；"
                          "臂间效应必须改用被试级配对（12a §0.2）"),
    }

    chance_test = None
    if permutations and master_seed is not None:
        chance_test = within_group_permutation(
            records, K=K, metric="balanced_accuracy", T=permutations,
            master_seed=master_seed,
        )
        n_subjects = chance_test.get("n_subjects", n_subjects)

    if bootstrap and master_seed is not None:
        boot_metrics = (["balanced_accuracy", "macro_f1"]
                        + (["auc"] if binary else ["auc_macro"])
                        + ["auprc" if binary else "auprc_macro"])
        for metric in boot_metrics:
            boot = cluster_bootstrap(records, K=K, metric=metric, B=bootstrap,
                                     master_seed=master_seed)
            for entry in metrics:
                if entry.get("name") == metric:
                    entry["ci95"] = boot["ci95"]
                    entry["ci_method"] = boot["ci_method"]
                    entry["b_eff"] = boot.get("b_eff")
                    entry["mean_unique_groups"] = boot.get("mean_unique_groups")
                    entry["ci_anti_conservative"] = boot.get("ci_anti_conservative")
                    if boot.get("reason"):
                        entry["reason"] = boot["reason"]

    return {
        "spec_version": SPEC_VERSION,
        "K": K,
        "n_records": len(records),
        "n_subjects": n_subjects,
        "master_seed": master_seed,
        "scope": "single_run",
        "metrics": metrics,
        "diagnostics": diagnostics,
        "chance_test": chance_test,
        "analysis_only": {
            "_note": ("跨 run 指标按 03 §5.1bis 归 experiments/<exp>/analysis/analysis.json；"
                      "本段仅为函数输出形态示例，不得写入 runs/<id>/metrics.json 或 report.metrics[]"),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metrics_ops.py",
        description="三层指标算子（单 run）。依赖：仅标准库（jsonschema/pyyaml 未使用）。",
    )
    parser.add_argument("--predictions", required=True, help="predictions.jsonl 路径")
    parser.add_argument("--splits", help="splits.json（取期望 trial 数用于 coverage）")
    parser.add_argument("--K", type=int, help="声明类数（缺省 = max(y_true)+1）")
    parser.add_argument("--seed", type=int, help="master seed（meta.json.seed）；做 CI/置换时必填")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="聚类 bootstrap 次数（0=不算；计入结果的 run 应 ≥10000）")
    parser.add_argument("--permutations", type=int, default=0,
                        help="组内置换次数（0=不算；计入结果的 run 应 ≥10000）")
    parser.add_argument("--tau", type=float, default=0.8, help="confidently_wrong_rate 阈值")
    parser.add_argument("--calls", help="LLM 调用清单 JSON（成本层：tokens_per_run / by_role）")
    parser.add_argument("--repeat-predictions", nargs="*", default=[],
                        help="重复 run 的 predictions.jsonl（跨 run：prediction_flip_rate）")
    parser.add_argument("--review", help="评审轮次 JSON：{verdicts:[], rounds:[[]]}（跨 run）")
    parser.add_argument("--out", help="输出 JSON 路径（缺省打印到 stdout）")
    return parser


def _n_expected_from_splits(path: str, split_digest: str | None = None) -> int | None:
    with open(path, encoding="utf-8") as fh:
        splits = json.load(fh)
    if not isinstance(splits, dict):
        raise InputError("E_SPLITS", "splits.json 顶层必须是对象")
    folds = splits.get("folds") or splits.get("assignments")
    if isinstance(folds, dict):
        total = 0
        for entries in folds.values():
            if isinstance(entries, list):
                total += len(entries)
        return total or None
    if isinstance(folds, list):
        return len(folds) or None
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        records = load_jsonl(args.predictions)
        n_expected = _n_expected_from_splits(args.splits) if args.splits else None
        report = evaluate_run(
            records, K=args.K, master_seed=args.seed,
            bootstrap=args.bootstrap, permutations=args.permutations,
            n_expected=n_expected, tau=args.tau,
        )
        if args.calls:
            with open(args.calls, encoding="utf-8") as fh:
                calls = json.load(fh)
            if not isinstance(calls, list):
                raise InputError("E_CALLS", "--calls 必须是 JSON 数组")
            report["cost"] = {
                "tokens_per_run": tokens_per_run(calls),
                "prompt_tokens_by_role": prompt_tokens_by_role(calls),
            }
        if args.repeat_predictions:
            runs = [records] + [load_jsonl(p) for p in args.repeat_predictions]
            report["analysis_only"]["prediction_flip_rate"] = prediction_flip_rate(runs)
        if args.review:
            with open(args.review, encoding="utf-8") as fh:
                review = json.load(fh)
            report["analysis_only"]["dissent_rate"] = dissent_rate(review.get("verdicts", []))
            report["analysis_only"]["severity_drift"] = severity_drift(review.get("rounds", []))
        text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
            n_metrics = len(report["metrics"])
            print(f"wrote {args.out} ({n_metrics} metrics, K={report['K']}, "
                  f"n_subjects={report['n_subjects']})")
        else:
            print(text)
        return 0
    except InputError as exc:
        print(f"[metrics_ops] {exc.code}: {exc.message}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
