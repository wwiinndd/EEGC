#!/usr/bin/env python3
"""token 三道闸检查器：A1 / A2 / A3（+ 使其不可绕过的 A3′）+ A4 / A5 / A6。

规格：docs/analagent/15a-protocol-spec.md
  §5.2 前置 P1–P4   §5.3 A1   §5.4 A2   §5.5 A3（A3.a + A3′.1–.4 + 容差上界）
  §6.3 A4（few-shot）  §3.3 A5（predictions 永不为 prompt 的四道锁）  §3.4 A6（抽样可重算）
  §7   接口 / 输出 / 退出码 / 测试矩阵

退出码：0 = 全部 PASS（NA 附 reason 不阻断）；1 = 任一 FAIL；2 = 输入不合法 / 契约未登记。

⚠️ 登记状态：`knowledge_supply/v2`、`call_class`、`prompt_manifest`、`meta.condition.*` 四键、
`budget.{max_llm_tokens_total,max_prompt_tokens_per_call,review_prompt_cap}` 均为 **15a F7 的提案**，
待 03 / 02 登记（团队任务 t11）。在登记完成前，本工具的 PASS **只代表实现自检通过，不构成合规判定**；
对仍停在 `knowledge_supply/v1` 的 run，一律退出码 2 且**禁止**判 PASS（15a §9 迁移规则）。

用法：
  uv run python tools/check_token_gates.py --run-dir runs/<R> --run-dir runs/<F> --run-dir runs/<L>
  uv run python tools/check_token_gates.py --batch-dir runs/batch-001 --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:  # 声明在 pyproject 的 dependencies 里
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - 环境缺失时给出可读错误
    print("check_token_gates: FATAL 缺少依赖 jsonschema（pyproject dependencies 已声明）", file=sys.stderr)
    raise SystemExit(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_DIR = REPO_ROOT / "schemas"

# ---- 协议常量（15a §3.4 / §5.5.3；改动 = 新协议版本）---------------------------
SAMPLE_K_CAP = 20
SAMPLE_K_FLOOR = 6
SAMPLE_RATE = 0.01
DEFAULT_N_BINS = 5
TAU_CLOSURE_ABS_MAX = 32
TAU_CLOSURE_REL = 0.002
TAU_A3_ABS_MAX = 64
TAU_A3_REL = 0.005
POINTER_MAX_SPAN = 5
POINTER_MAX_TOKENS = 200
SUMMARY_TOKEN_CAP = 1200

CALL_CLASSES = ("planning", "plan_selection", "decision", "review", "aggregate", "rework", "other")
SCOPES = ("three_arm_main", "fewshot_RF", "fewshot_L_sensitivity", "smoke")
ARMS = ("R", "F", "L")
NON_LLM_DECISION_SOURCES = {"rule_library", "frozen_primitives"}

REGISTRATION_NOTE = (
    "协议契约已登记（03 §3.4 condition 五键 / §3.5 knowledge_supply v2 / §3.6 budget 三键 / "
    "§4.9 llm_call / §4.10 replay.json；trace_version=4）；"
    "本结果仍只作实现自检——INV-034 的 kind 复核状态见 INV034 行，不构成合规判定"
)


# ---- 基础工具 -----------------------------------------------------------------
class InputError(Exception):
    """输入不合法（退出码 2）。"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def canonical_ids(ids: Iterable[str]) -> str:
    """A1 的规范化（15a §5.3）：NFC → strip → 去重 → 码位升序 → canonical_json → sha256。"""
    return sha256_bytes(canonical_json(sorted({nfc(x) for x in ids})).encode("utf-8"))


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputError(f"文件不存在: {path}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"JSON 解析失败: {path}: {exc}") from exc


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return rows
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise InputError(f"JSONL 解析失败: {path}:{i}: {exc}") from exc
    return rows


def ceil_rel(value: float) -> int:
    return int(math.ceil(value))


# ---- 断言与报告 ---------------------------------------------------------------
@dataclass
class Result:
    id: str
    status: str  # "pass" | "fail" | "na"
    code: str = ""
    message: str = ""
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {"id": self.id, "status": self.status}
        if self.code:
            out["code"] = self.code
        if self.message:
            out["detail"] = self.message
        if self.detail:
            out["data"] = self.detail
        return out


@dataclass
class Report:
    scope: str
    arms: list[str]
    results: list[Result]
    registration: str = REGISTRATION_NOTE
    inv034: dict = field(default_factory=dict)

    @property
    def failures(self) -> list[Result]:
        return [r for r in self.results if r.status == "fail"]

    @property
    def verdict(self) -> str:
        if any(r.status == "fail" for r in self.results):
            return "fail"
        if any(r.code == "not_registered" for r in self.results):
            return "invalid"
        return "pass"

    @property
    def exit_code(self) -> int:
        v = self.verdict
        return 0 if v == "pass" else (1 if v == "fail" else 2)


# ---- INV-034（提案）：断言注册表一致性 ---------------------------------------
ASSERTION_KINDS = {"declaration", "content", "unreachability", "meter", "replay",
                   "external_credential", "structural"}
# 能"关上"申报型断言共谋面的类别（15a §5.7.3 / §5.7.7）：
#   content / unreachability = 判据对象是内容或不可达性；
#   replay = 用冻结输入**重算并比对产物**（执行级），不复用被质疑的那条申报。
# 注意：`meter` 与 `external_credential` **不算**配对——它们是外部量，但不检查争议对象本身。
PAIRING_KINDS = {"content", "unreachability", "replay"}
DEFAULT_ASSERTION_REGISTRY = REPO_ROOT / "tools" / "assertion_registry.json"


OWNERSHIP_STATUSES = {"pending_independent_review", "reviewed", "reviewed_with_known_gap"}


def _check_ownership_status(ownership: dict, spec_text: str | None) -> list[str]:
    """复核状态机（15a §5.7.7 / §12-R13）。

    三态是**故意的**（captain 2026-10-17 裁决）：二值 pending→reviewed 会掩盖
    "注册表结构合规 ≠ 每格都闭合"。规则：
      - 状态必须属于三值集合；
      - `reviewed` / `reviewed_with_known_gap` ⇒ `kind_reviewed_by` 非空（不能"无人复核"）；
      - `reviewed` ⇒ `known_gaps` **必须为空**（否则就是在声称全面满足）；
      - `reviewed_with_known_gap` ⇒ `known_gaps` **必须非空**（否则应填 `reviewed`）；
      - 每个 gap 的 id 必须能在规范文本里找到（给了 spec_text 时）。
    """
    errors: list[str] = []
    status = ownership.get("status")
    if status not in OWNERSHIP_STATUSES:
        errors.append(f"ownership.status 非法: {status!r}（允许 {sorted(OWNERSHIP_STATUSES)}）")
    gaps = ownership.get("known_gaps") or []
    if not isinstance(gaps, list):
        errors.append("ownership.known_gaps 必须是数组")
        gaps = []
    for gap in gaps:
        if not isinstance(gap, dict) or not str(gap.get("id") or "").strip() or not str(gap.get("note") or "").strip():
            errors.append(f"ownership.known_gaps 条目需 {{id, note}} 且非空: {gap!r}")
            continue
        if spec_text is not None and str(gap.get("id")) not in spec_text:
            errors.append(f"known_gaps 的 id {gap.get('id')!r} 未在规范文本中出现（不得虚构缺口编号）")
    if status in ("reviewed", "reviewed_with_known_gap") and not str(ownership.get("kind_reviewed_by") or "").strip():
        errors.append(f"status={status} 但 kind_reviewed_by 为空（不能由『无人复核』声明已复核）")
    if status == "reviewed" and gaps:
        errors.append("status=reviewed 却仍有 known_gaps：不得声称全面满足（应填 reviewed_with_known_gap）")
    if status == "reviewed_with_known_gap" and not gaps:
        errors.append("status=reviewed_with_known_gap 但 known_gaps 为空（应填 reviewed）")
    return errors


def validate_assertion_registry(registry: Any, source_text: str,
                                spec_text: str | None = None) -> list[str]:
    """校验断言注册表是否满足 INV-034。

    返回错误列表；空列表 = 合规。规则：
      1. schema == "assertion_registry/v1"，id 唯一；
      2. kind ∈ ASSERTION_KINDS；
      3. **kind == "declaration" ⇒ paired_with 里必须至少有一条 content / unreachability 断言**；
      4. paired_with 指向的 id 必须存在；
      5. 每条断言至少 1 个失败码，且该码必须真实出现在实现源码里（防止注册表与实现脱节）；
      6. **必须有 ownership.rule**，且 `ownership.status` 必须过状态机（见 `_check_ownership_status`）：
         `pending_independent_review` / `reviewed` / `reviewed_with_known_gap` 三态；
         `reviewed` **不得**带 known_gaps（否则就是声称全面满足），
         `reviewed_with_known_gap` **必须**带 known_gaps（否则应填 `reviewed`）。
         `pending_independent_review` 时 `--check-assertion-registry` 会打印"配对表尚属自证状态"的 NOTE。
    """
    errors: list[str] = []
    if not isinstance(registry, dict) or registry.get("schema") != "assertion_registry/v1":
        return ["registry 不是 assertion_registry/v1"]
    ownership = registry.get("ownership")
    if not isinstance(ownership, dict) or not str(ownership.get("rule") or "").strip():
        errors.append("缺 ownership.rule：kind 标注的责任分离规则未声明（15a §5.7.7）")
    if isinstance(ownership, dict):
        errors += _check_ownership_status(ownership, spec_text)
    items = registry.get("assertions")
    if not isinstance(items, list) or not items:
        return ["registry.assertions 必须是非空数组"]
    ids = [str(i.get("id")) for i in items if isinstance(i, dict)]
    if len(ids) != len(set(ids)):
        errors.append(f"id 重复: {sorted({x for x in ids if ids.count(x) > 1})}")
    by_id = {str(i.get("id")): i for i in items if isinstance(i, dict)}
    for item in items:
        if not isinstance(item, dict):
            errors.append("assertions 含非对象条目")
            continue
        aid = str(item.get("id"))
        kind = item.get("kind")
        if kind not in ASSERTION_KINDS:
            errors.append(f"{aid}: kind 非法 {kind!r}")
        obj = str(item.get("object") or "").strip()
        if not obj:
            errors.append(f"{aid}: 缺 object（判据对象未声明，配对相关性无法检查）")
        pairs = [str(x) for x in item.get("paired_with") or []]
        if kind == "declaration":
            ok = [x for x in pairs if by_id.get(x, {}).get("kind") in PAIRING_KINDS]
            waiver = str(item.get("pairing_waiver") or "").strip()
            gap_ref = str(item.get("pairing_gap") or "").strip()
            if waiver and gap_ref:
                errors.append(f"{aid}: 不能同时声明 pairing_waiver 与 pairing_gap（原理性 vs 暂缺，必须二选一）")
            if gap_ref:
                gap_ids = {str(g.get("id")) for g in (ownership or {}).get("known_gaps") or [] if isinstance(g, dict)}
                if gap_ref not in gap_ids:
                    errors.append(f"{aid}: pairing_gap 指向的 {gap_ref!r} 不在 ownership.known_gaps（暂缺必须登记为缺口）")
            same_object = [x for x in ok if str(by_id.get(x, {}).get("object") or "") == obj]
            if ok and same_object:
                pass  # 同对象配对：应有形态
            elif waiver:
                pass  # 原理上不可能：显式 waiver（计入"未完全满足"，另有计数）
            elif gap_ref:
                pass  # 可行但未实现：显式 gap（计入"暂缺"，另有计数）
            elif ok:
                errors.append(
                    f"{aid}: 配对项与本体**对象不同**（{obj!r} vs "
                    f"{[by_id.get(x, {}).get('object') for x in ok]}）且无 pairing_waiver / pairing_gap（t12 B12）")
            else:
                errors.append(f"{aid}: 申报型断言缺同对象配对，且无 pairing_waiver / pairing_gap（INV-034）")
        for x in pairs:
            if x not in by_id:
                errors.append(f"{aid}: 配对指向不存在的断言 {x!r}")
        codes = [str(c) for c in item.get("codes") or []]
        if not codes:
            errors.append(f"{aid}: 缺失败码（无法与实现对齐）")
        for code in codes:
            if code not in source_text:
                errors.append(f"{aid}: 失败码 {code!r} 未在实现源码中出现")
    return errors


def _load_ownership(path: Path | None = None) -> dict:
    """读 ownership 块（失败时给可读状态，绝不让报告缺这一行）。"""
    try:
        return dict(load_assertion_registry(path).get("ownership") or {})
    except InputError:
        return {"status": "registry_unavailable"}


def _load_pairing_status(path: Path | None = None) -> dict:
    """把 declaration 断言的三条出路分开计数（captain 2026-10-17 裁决）：

    - `waivers`：**原理上不可能**（不存在可构造的同对象内容/不可达/重放断言）→ 计入"原理性 waiver"；
    - `pending`：**可行但未实现**（有同对象断言可做，只是还没做）→ 计入"暂缺"，且必须指向一条 `known_gap`；
    - `paired`：已有同对象配对（正常形态）。

    ⚠️ 两者**必须分开计数**：混在一起会让"还没做"伪装成"不可能"——这正是 INV-034 要防的申报病。
    """
    try:
        registry = load_assertion_registry(path)
    except InputError:
        return {"waivers": [], "pending": [], "paired": []}
    waivers: list[str] = []
    pending: list[str] = []
    paired: list[str] = []
    by = {str(i.get("id")): i for i in registry.get("assertions") or [] if isinstance(i, dict)}
    for item in registry.get("assertions") or []:
        if not isinstance(item, dict) or item.get("kind") != "declaration":
            continue
        aid = str(item.get("id"))
        if str(item.get("pairing_waiver") or "").strip():
            waivers.append(aid)
            continue
        if str(item.get("pairing_gap") or "").strip():
            pending.append(aid)
            continue
        obj = str(item.get("object") or "")
        same = [x for x in (item.get("paired_with") or [])
                if by.get(str(x), {}).get("kind") in PAIRING_KINDS
                and str(by.get(str(x), {}).get("object") or "") == obj]
        if same:
            paired.append(aid)
    return {"waivers": sorted(waivers), "pending": sorted(pending), "paired": sorted(paired)}


def _load_waivers(path: Path | None = None) -> list[str]:
    """兼容旧调用：只返回原理性 waiver。"""
    return _load_pairing_status(path)["waivers"]


def _ownership_line(ownership: dict, pairing: dict | list | None = None) -> str:
    """一行说清"复核到什么程度、还差什么"。

    ⚠️ **缺口与 waiver 必须合成一个总数**（captain 2026-10-17）：两条独立列表会让人少读一条，
    从而把"结构合规"误读成"全面满足"。headline 恒带 `未完全满足：X 项缺口 + Y 条 waiver（合计 Z）`。
    """
    status = ownership.get("status")
    who = str(ownership.get("kind_reviewed_by") or "").strip()
    gaps = [str(g.get("id")) for g in (ownership.get("known_gaps") or []) if isinstance(g, dict)]
    if isinstance(pairing, list):  # 兼容旧调用：只给 waiver 列表
        pairing = {"waivers": pairing, "pending": [], "paired": []}
    pairing = pairing or {}
    waivers = sorted(str(x) for x in pairing.get("waivers") or [])
    pending = sorted(str(x) for x in pairing.get("pending") or [])
    total = len(gaps) + len(waivers) + len(pending)
    verdict_part = ("已全面满足" if total == 0 else
                    f"未完全满足：{len(gaps)} 项已知缺口 + {len(waivers)} 条 waiver（原理性）"
                    f" + {len(pending)} 条暂缺（有可行但未实现的同对象断言）"
                    f"（合计 {total} 项不构成『全面满足』）")
    if status == "pending_independent_review":
        prefix = ("PENDING / kind 归类尚未经独立复核（配对表属『自证』状态；责任分离为流程控制，"
                  "机械检查不能替代）")
    elif status == "reviewed":
        prefix = f"REVIEWED by {who}"
    elif status == "reviewed_with_known_gap":
        prefix = f"REVIEWED_WITH_KNOWN_GAP by {who}"
    else:
        prefix = f"UNKNOWN ownership.status={status!r}"
    line = f"{prefix} / {verdict_part}"
    details = []
    if gaps:
        details.append(f"缺口: {', '.join(gaps)}")
    if waivers:
        details.append(f"原理性 waiver: {', '.join(waivers)}")
    if pending:
        details.append(f"暂缺: {', '.join(pending)}")
    if details:
        line += "｜" + "；".join(details)
    return line


def load_assertion_registry(path: Path | None = None) -> dict:
    path = path or DEFAULT_ASSERTION_REGISTRY
    if not path.exists():
        raise InputError(f"断言注册表不存在: {path}（INV-034 不可验证 ⇒ 不得判 PASS）")
    return load_json(path)


# ---- schema 校验 --------------------------------------------------------------
class SchemaStore:
    def __init__(self, schema_dir: Path = SCHEMA_DIR):
        self.schemas: dict[str, dict] = {}
        for path in sorted(schema_dir.glob("*.schema.json")):
            self.schemas[path.name] = load_json(path)
        if not self.schemas:
            raise InputError(f"未找到任何 schema：{schema_dir}")

    def validate(self, instance: Any, name: str) -> list[str]:
        schema = self.schemas.get(name)
        if schema is None:
            raise InputError(f"schema 不存在: {name}")
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path))
        out = []
        for err in errors[:8]:
            where = "/".join(str(p) for p in err.absolute_path) or "<root>"
            out.append(f"{where}: {err.message}")
        return out


# ---- run 目录 ----------------------------------------------------------------
@dataclass
class Call:
    seq: int
    role: str
    call_class: str
    blocks: list[dict]
    prompt_tokens: int
    completion_tokens: int
    raw: dict = field(default_factory=dict)

    @property
    def supply_tokens(self) -> int:
        return sum(int(b.get("tokens", 0)) for b in self.blocks if b.get("kind") == "supply")

    @property
    def manifest_tokens(self) -> int:
        return sum(int(b.get("tokens", 0)) for b in self.blocks)

    def sources(self) -> list[str]:
        return [str(b.get("source", "")) for b in self.blocks if b.get("kind") == "supply"]


class Run:
    def __init__(self, run_dir: Path):
        self.dir = run_dir.resolve()
        self.meta_path = self.dir / "meta.json"
        self.meta = load_json(self.meta_path)
        if not isinstance(self.meta, dict):
            raise InputError(f"meta.json 不是对象: {self.meta_path}")
        self.run_id = self.meta.get("run_id")
        if not self.run_id:
            raise InputError(f"meta.json 缺 run_id: {self.meta_path}")
        self.arm = self.meta.get("arm") or {}
        self.arm_id = self.arm.get("id")
        self.decision_rule_source = self.arm.get("decision_rule_source")
        if self.arm_id not in ARMS:
            raise InputError(f"meta.arm.id 非法（期望 {ARMS}）: {self.arm_id!r} @ {self.dir}")
        if not self.decision_rule_source:
            raise InputError(f"meta.arm.decision_rule_source 缺失 @ {self.dir}")
        self.condition = self.meta.get("condition") or {}
        self.scope = self.condition.get("comparison_scope")
        self.n_shot = self.condition.get("n_shot", 0)
        if not isinstance(self.n_shot, int) or self.n_shot < 0:
            raise InputError(f"meta.condition.n_shot 必须是非负整数 @ {self.dir}")
        self.demo_pack_ref = self.condition.get("demo_pack")
        self.sensitivity_only = bool(self.condition.get("sensitivity_only", False))
        self.budget = self.meta.get("budget") or {}
        self.ks = self.meta.get("knowledge_supply")
        if not isinstance(self.ks, dict):
            raise InputError(f"meta.knowledge_supply 缺失或非对象（三臂比较的 run 强制）@ {self.dir}")
        self.prompt_template_version = self.meta.get("prompt_template_version")
        self.evaluation = self.meta.get("evaluation") or {}
        self._calls: list[Call] | None = None
        self._ledger: dict | None = None
        self._ledger_loaded = False
        self._predictions: list[dict] | None = None
        self._summary: dict | None = None
        self._summary_loaded = False
        self._review_views: list[tuple[Path, dict]] | None = None
        self.transcript_path = self.dir / "transcript.jsonl"
        if not self.transcript_path.exists():
            raise InputError(
                f"缺 transcript.jsonl（03 §2 强制）: {self.transcript_path}；"
                "无 trace 时本工具无法执行 A2/A3′（禁止静默放行）"
            )

    # -- 路径解析 --------------------------------------------------------------
    def resolve(self, raw: str | None, repo_root: Path | None = None) -> Path | None:
        if not raw:
            return None
        p = Path(raw)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates += [self.dir / p, (repo_root or REPO_ROOT) / p]
            # runs/<run_id>/x 形式：从 run 目录上溯两级
            candidates.append(self.dir.parent.parent / p)
        for cand in candidates:
            if cand.exists():
                return cand.resolve()
        return None

    # -- transcript -----------------------------------------------------------
    @property
    def calls(self) -> list[Call]:
        if self._calls is None:
            calls: list[Call] = []
            for row in load_jsonl(self.transcript_path):
                if row.get("kind") != "llm_call":
                    continue
                manifest = row.get("prompt_manifest") or {}
                blocks = manifest.get("blocks") or []
                if not isinstance(blocks, list):
                    raise InputError(f"prompt_manifest.blocks 必须是数组 @ {self.transcript_path}")
                usage = row.get("usage") or {}
                calls.append(
                    Call(
                        seq=int(row.get("seq", len(calls))),
                        role=str(row.get("role", "?")),
                        call_class=str(row.get("call_class", "other")),
                        blocks=[b for b in blocks if isinstance(b, dict)],
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                        raw=row,
                    )
                )
            self._calls = calls
        return self._calls

    def calls_of(self, call_class: str) -> list[Call]:
        return [c for c in self.calls if c.call_class == call_class]

    # -- supply ledger --------------------------------------------------------
    @property
    def ledger(self) -> dict | None:
        if not self._ledger_loaded:
            self._ledger_loaded = True
            ref = (self.ks or {}).get("supply_ledger") or {}
            path = self.resolve(ref.get("path"))
            if path and path.exists():
                self._ledger = load_json(path)
        return self._ledger

    def ledger_items(self) -> list[dict]:
        ledger = self.ledger or {}
        items = ledger.get("items") or []
        return [i for i in items if isinstance(i, dict)]

    def refs(self) -> list[dict]:
        return [r for r in (self.ks or {}).get("externalized_refs") or [] if isinstance(r, dict)]

    # -- review view / predictions / summary ---------------------------------
    def review_views(self) -> list[tuple[Path, dict]]:
        if self._review_views is None:
            views: list[tuple[Path, dict]] = []
            vdir = self.dir / "review_view"
            if vdir.is_dir():
                for path in sorted(vdir.glob("*.json")):
                    try:
                        views.append((path, json.loads(path.read_text(encoding="utf-8"))))
                    except json.JSONDecodeError as exc:
                        raise InputError(f"review_view JSON 解析失败: {path}: {exc}") from exc
            self._review_views = views
        return self._review_views

    def predictions(self) -> list[dict] | None:
        if self._predictions is None:
            path = self.dir / "predictions.jsonl"
            if not path.exists():
                return None
            self._predictions = load_jsonl(path)
        return self._predictions

    def summary(self) -> dict | None:
        if not self._summary_loaded:
            self._summary_loaded = True
            path = self.dir / "artifacts" / "predictions_summary.json"
            if path.exists():
                self._summary = load_json(path)
        return self._summary

    def role_cwd_files(self) -> list[Path]:
        base = self.dir / "roles"
        if not base.is_dir():
            return []
        return [p for p in base.rglob("*") if p.is_file()]


# ---- 采样算法（15a §3.4；A6 的重放依据）--------------------------------------
def sample_seed(run_id: str, arm_id: str) -> int:
    digest = hashlib.sha256(f"{run_id}|{arm_id}|pred_sample/v1".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def confidence_bin(conf: float, edges: list[float]) -> int:
    """左闭右开；最后一箱闭。"""
    for i in range(len(edges) - 1):
        if edges[i] <= conf < edges[i + 1]:
            return i
    return len(edges) - 2


def deterministic_sample(rng, items: list, k: int) -> list:
    """部分 Fisher–Yates：只依赖 rng.random()，跨实现可复现（不用 random.sample 的私有算法）。"""
    arr = list(items)
    n = len(arr)
    k = min(k, n)
    for i in range(k):
        j = i + int(rng.random() * (n - i))
        arr[i], arr[j] = arr[j], arr[i]
    return arr[:k]


def allocate_quotas(sizes: dict[str, int], k_total: int) -> dict[str, int]:
    """最大余数配额 + 每层至少 1（sizes[s]>0），超配时按 (q-1)/n 降序回收。"""
    total = sum(sizes.values())
    quotas = {s: int(math.floor(k_total * n / total)) for s, n in sizes.items()}
    for s, n in sizes.items():
        if n > 0 and quotas[s] == 0:
            quotas[s] = 1
    # 超配：按 (q-1)/n 降序回收（同值按 stratum_id 降序）
    while sum(quotas.values()) > k_total:
        candidates = [s for s, q in quotas.items() if q > 1]
        if not candidates:
            break
        victim = sorted(candidates, key=lambda s: ((quotas[s] - 1) / sizes[s], s), reverse=True)[0]
        quotas[victim] -= 1
    # 欠配：按余数降序补足（同值按 stratum_id 升序）
    remainders = {
        s: (k_total * sizes[s] / total) - math.floor(k_total * sizes[s] / total) for s in sizes
    }
    while sum(quotas.values()) < k_total:
        candidates = [s for s in sizes if quotas[s] < sizes[s]]
        if not candidates:
            break
        pick = sorted(candidates, key=lambda s: (-remainders[s], s))[0]
        quotas[pick] += 1
        remainders[pick] -= 1
    return quotas


def select_sample(rows: list[dict], run_id: str, arm_id: str, n_bins: int) -> dict:
    """重放 stratified_deterministic/v1；返回 {picked:[{line_no,trial_uid,...}], strata, seed, k_target}。"""
    import random

    seed = sample_seed(run_id, arm_id)
    edges = [i / n_bins for i in range(n_bins + 1)]
    strata: dict[str, list[tuple[str, int, dict]]] = {}
    for idx, row in enumerate(rows):
        decided = bool(row.get("decided", True))
        y_pred = row.get("y_pred") if decided else None
        label = "undecided" if y_pred is None else str(y_pred)
        conf = row.get("confidence", 0.0)
        try:
            conf_f = float(conf)
        except (TypeError, ValueError):
            conf_f = 0.0
        sid = f"{label}|bin{confidence_bin(conf_f, edges)}"
        strata.setdefault(sid, []).append((str(row.get("trial_uid") or row.get("trial_id")), idx + 1, row))

    n_total = len(rows)
    k_total = min(SAMPLE_K_CAP, max(SAMPLE_K_FLOOR, int(math.ceil(SAMPLE_RATE * n_total))))
    sizes = {s: len(v) for s, v in strata.items()}
    quotas = allocate_quotas(sizes, k_total) if sizes else {}

    picked: list[dict] = []
    strata_detail = []
    for sid in sorted(strata):
        items = sorted(strata[sid], key=lambda t: (t[0], t[1]))
        q = quotas.get(sid, 0)
        chosen = deterministic_sample(random.Random(seed ^ (zlib.crc32(sid.encode()) & 0xFFFFFFFF)), items, q)
        strata_detail.append({"stratum_id": sid, "n_stratum": sizes[sid], "k": len(chosen)})
        for trial_uid, line_no, row in chosen:
            picked.append({"line_no": line_no, "trial_uid": trial_uid,
                           "y_pred": None if not bool(row.get("decided", True)) else row.get("y_pred"),
                           "confidence": float(row.get("confidence", 0.0) or 0.0)})
    picked.sort(key=lambda p: p["line_no"])
    sample_sha = sha256_bytes(
        canonical_json([[p["trial_uid"], p["line_no"]] for p in picked]).encode("utf-8")
    )
    return {
        "picked": picked,
        "strata": strata_detail,
        "seed": seed,
        "k_target": k_total,
        "edges": edges,
        "sample_sha256": sample_sha,
    }


# ---- 读通道审计（A3′.3 / A5 共用；t12 B2 的修法）--------------------------------
#
# 设计定位（15a §5.5.2 / §5.7.8）：
#   真正的锁 = **读路径白名单** + **tool_read 的 path/hash 绑定**；
#   内容级（A3′.3(c)）**只作兜底**，定位是"防误传/复制粘贴"，**不抗蓄意改写**（同义改写/base64 抓不到）。
#
# 白名单 = run 内的非知识源投影：roles/**（角色 cwd）、artifacts/**、review_view/**。
# 规则库 / 原语库 / registry 在 run 之外，按 04 §3.1 只能由编排器的 Python 消费，**agent 不得直读**。
READ_ALLOWLIST_PREFIXES = ("roles", "artifacts", "review_view")
TEXT_READ_LIMIT = 8 * 1024 * 1024  # 8 MiB；超过即判"无法检视"（不静默跳过）
NGRAM_LEN = 32
NGRAM_COVERAGE = 0.10  # ref 的 32-gram 被命中 ≥10%（且至少 1 条）即判泄漏


def normalize_text(text: str) -> str:
    """NFC + 空白归一：换行/制表/多空格全部压成单空格（t12 W1/W2 的修法）。"""
    import re as _re

    return _re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def ngram_set(text: str, n: int = NGRAM_LEN) -> set[str]:
    norm = normalize_text(text)
    if len(norm) < n:
        return set()
    return {norm[i:i + n] for i in range(len(norm) - n + 1)}


def read_text_checked(path: Path) -> tuple[str | None, str | None]:
    """读文本；返回 (text, error)。超大/不可读 → error（调用方须 FAIL，不得跳过）。"""
    try:
        size = path.stat().st_size
    except OSError as exc:
        return None, f"不可读: {exc}"
    if size > TEXT_READ_LIMIT:
        return None, f"文件 {size}B 超过检视上限 {TEXT_READ_LIMIT}B（不可验证）"
    try:
        return path.read_text(encoding="utf-8", errors="ignore"), None
    except OSError as exc:  # pragma: no cover
        return None, f"不可读: {exc}"


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def run_allowlist_roots(run: "Run") -> list[Path]:
    return [run.dir / prefix for prefix in READ_ALLOWLIST_PREFIXES]


def parse_tool_read_source(source: str) -> tuple[str, str] | None:
    """`tool_read:<path>#<sha256>` → (path, sha)。格式不符返回 None（由 schema/断言判失败）。"""
    if not source.startswith("tool_read:"):
        return None
    rest = source[len("tool_read:"):]
    path, sep, sha = rest.rpartition("#")
    if not sep or not path or len(sha) != 64:
        return None
    return path, sha


def audit_tool_reads(run: "Run") -> list[str]:
    """审计该 run 的每个 `tool_read` 块：可解析 / 哈希一致 / 在白名单内 / 不命中非注入 ref。"""
    problems: list[str] = []
    noninjected = {
        nfc(str(ref.get("ref_id"))): str(ref.get("sha256") or "")
        for ref in run.refs()
        if ref.get("injected") is False
    }
    roots = run_allowlist_roots(run)
    for call in run.calls:
        for block in call.blocks:
            if block.get("kind") != "tool_read":
                continue
            src = str(block.get("source", ""))
            parsed = parse_tool_read_source(src)
            if parsed is None:
                problems.append(f"{run.arm_id}#{call.seq}: tool_read 源格式非法: {src!r}")
                continue
            raw_path, declared_sha = parsed
            target = run.resolve(raw_path)
            if target is None:
                problems.append(f"{run.arm_id}#{call.seq}: tool_read 路径不可解析: {raw_path}")
                continue
            try:
                actual_sha = sha256_file(target)
            except OSError:
                problems.append(f"{run.arm_id}#{call.seq}: tool_read 目标不可读: {raw_path}")
                continue
            if actual_sha != declared_sha:
                problems.append(
                    f"{run.arm_id}#{call.seq}: tool_read 哈希不符（声明 {declared_sha[:12]}… 实际 {actual_sha[:12]}…）: {raw_path}")
            if not any(is_within(target, root) for root in roots):
                problems.append(f"{run.arm_id}#{call.seq}: tool_read 越出读白名单（只允许 roles/artifacts/review_view）: {raw_path}")
            for rid, ref_sha in noninjected.items():
                if ref_sha and actual_sha == ref_sha:
                    problems.append(
                        f"{run.arm_id}#{call.seq}: tool_read 命中 injected=false 的 ref {rid}（内容以工具读取注入）: {raw_path}")
            # 申报 token 的**下界**估计：文本 1 token 几乎不可能超过 8 字节（bytes/8 是保守下界）。
            # 用途：抓"24KB 文件只申报 120 tok"这类**低估**（A2.1/A3′.1 共用同一自报 meter，抓不到）。
            size = target.stat().st_size
            floor_tokens = size // 8
            declared_tokens = int(block.get("tokens", 0))
            if declared_tokens < floor_tokens:
                problems.append(
                    f"{run.arm_id}#{call.seq}: tool_read 申报 {declared_tokens} tok < 下界 {floor_tokens}"
                    f"（{size}B / 8；低估读取内容 ⇒ 不可信）: {raw_path}")
    return problems


# ---- 各闸 --------------------------------------------------------------------
def gate_p1(runs: list[Run]) -> Result:
    keys = set()
    for r in runs:
        tok = (r.ks or {}).get("tokenizer") or {}
        keys.add((tok.get("id"), tok.get("version"), tok.get("count_method")))
    if len(keys) == 1 and all(all(k) for k in next(iter(keys))):
        return Result("P1", "pass", message=f"tokenizer={next(iter(keys))[0]} v{next(iter(keys))[1]}")
    return Result("P1", "fail", code="tokenizer_mismatch", message=f"逐字相同要求不满足: {sorted(map(str, keys))}")


def gate_p2(runs: list[Run]) -> Result:
    versions = {(r.prompt_template_version) for r in runs}
    if len(versions) != 1 or None in versions:
        return Result("P2", "fail", code="template_mismatch",
                      message=f"prompt_template_version 不一致或缺失: {sorted(map(str, versions))}")
    # 共同层/模板块的 (source, tokens) 多重集，按 class 比较
    mismatches = []
    classes = {c.call_class for r in runs for c in r.calls}
    for cls in sorted(classes):
        per_arm = {}
        for r in runs:
            sig = []
            for c in r.calls_of(cls):
                for b in c.blocks:
                    if b.get("kind") in ("template",) or str(b.get("source", "")).startswith("common:"):
                        sig.append((b.get("source"), int(b.get("tokens", 0))))
            per_arm[r.arm_id] = sorted(sig)
        present = {a: s for a, s in per_arm.items() if s}
        if len(present) >= 2 and len({canonical_json(v) for v in present.values()}) != 1:
            mismatches.append(cls)
    if mismatches:
        return Result("P2", "fail", code="template_mismatch",
                      message=f"共同层/模板块 token 数不一致的调用类: {mismatches}")
    return Result("P2", "pass", message=f"version={versions.pop()}；共享调用类的共同块逐字相同")


def gate_p2_repr(runs: list[Run]) -> Result:
    """P2.repr：`representation` 块在**共享调用类**上的多重集必须跨臂相同（t12 B7）。

    为什么单列：`A3.a` 明确排除 `representation`（表示成本不是知识供给），于是它成了
    "把知识伪装成输入表示"的合法出口。本断言只做跨臂比较，不改 A3.a 的口径。
    """
    classes = sorted({c.call_class for r in runs for c in r.calls})
    compared: list[str] = []
    mismatched: list[str] = []
    for cls in classes:
        per_arm: dict[str, list] = {}
        for r in runs:
            sig = []
            for c in r.calls_of(cls):
                for b in c.blocks:
                    if b.get("kind") == "representation":
                        sig.append((str(b.get("source", "")), int(b.get("tokens", 0)),
                                    str(b.get("block_sha256", ""))))
            per_arm[r.arm_id] = sorted(sig)
        # 只要 ≥2 臂在该类有调用，就必须比较（**空也算一种取值**）——否则"只给一臂塞 representation"永远跳过
        arms_with_calls = [r.arm_id for r in runs if r.calls_of(cls)]
        if len(arms_with_calls) < 2:
            continue
        compared.append(cls)
        sigs = {arm: per_arm.get(arm, []) for arm in arms_with_calls}
        if len({canonical_json(sig) for sig in sigs.values()}) != 1:
            mismatched.append(f"{cls}: " + "; ".join(f"{a}={s}" for a, s in sorted(sigs.items())))
    if mismatched:
        return Result("P2.repr", "fail", code="representation_asymmetry",
                      message="representation 块跨臂不一致: " + "; ".join(mismatched[:3]))
    if not compared:
        return Result("P2.repr", "na", code="no_shared_representation_class",
                      message="没有『≥2 臂都有 representation 块』的共享调用类，跨臂比较不适用")
    return Result("P2.repr", "pass",
                  message=f"representation 块在共享调用类上跨臂一致（classes={compared}）")


def gate_p3(runs: list[Run], registry_path: Path | None) -> Result:
    """数据集能力声明：signals_in_prompt_allowed 必须为 false（15 §1.3）。"""
    if registry_path is None:
        return Result("P3", "na", code="registry_unavailable",
                      message="未提供 --registry 且默认 data/registry.yaml 不存在；无法确认 signals_in_prompt_allowed")
    try:
        import yaml  # pyyaml 已在 dependencies
    except ImportError:
        return Result("P3", "na", code="registry_unavailable", message="pyyaml 未安装")
    try:
        registry = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001 - 输入问题统一降级
        return Result("P3", "na", code="registry_unavailable", message=f"registry 解析失败: {exc}")
    datasets = registry.get("datasets") or registry.get("data") or {}
    if isinstance(datasets, list):
        datasets = {d.get("dataset_id") or d.get("id"): d for d in datasets if isinstance(d, dict)}
    checked = []
    for r in runs:
        ds_id = (
            (r.condition or {}).get("registry_dataset_id")
            or ((r.meta.get("data_fingerprint") or {}).get("dataset_id"))
        )
        if not ds_id:
            return Result("P3", "na", code="registry_unavailable",
                          message=f"{r.arm_id}: meta 未给 registry_dataset_id，无法解析数据集")
        entry = datasets.get(ds_id)
        if entry is None:
            return Result("P3", "na", code="registry_unavailable", message=f"registry 缺数据集 {ds_id}")
        allowed = entry.get("signals_in_prompt_allowed")
        if allowed is True:
            return Result("P3", "fail", code="raw_signals_in_prompt",
                          message=f"{ds_id}: signals_in_prompt_allowed=true，不得进三臂主比较",
                          detail={"dataset_id": ds_id})
        if allowed is None:
            return Result("P3", "na", code="registry_unavailable",
                          message=f"{ds_id}: registry 未声明 signals_in_prompt_allowed")
        checked.append(ds_id)
    return Result("P3", "pass", message=f"datasets={sorted(set(checked))} 均声明 signals_in_prompt_allowed=false")


def gate_p4(runs: list[Run]) -> Result:
    missing = []
    for r in runs:
        if not (r.ks or {}).get("token_budget"):
            missing.append(f"{r.arm_id}:knowledge_supply.token_budget")
        for key in ("max_llm_tokens_total", "max_prompt_tokens_per_call"):
            if not (r.budget or {}).get(key):
                missing.append(f"{r.arm_id}:budget.{key}")
    if missing:
        return Result("P4", "fail", code="budget_missing", message=f"未预注册: {missing}")
    return Result("P4", "pass", message="token_budget / max_llm_tokens_total / max_prompt_tokens_per_call 均已预注册")


def _scope_arms(runs: list[Run], scope: str) -> list[Run]:
    if scope == "fewshot_RF":
        return [r for r in runs if r.arm_id in ("R", "F")]
    return list(runs)


def gate_a1(runs: list[Run], scope_arms: list[Run], all_arm_ids: set[str]) -> list[Result]:
    """A1：三臂 visible_entry_ids 逐字相同 + 每份 ledger 的共同层派生一致性。"""
    hashes = {r.arm_id: canonical_ids((r.ks or {}).get("visible_entry_ids") or []) for r in scope_arms}
    results: list[Result] = []
    if len(set(hashes.values())) != 1:
        results.append(Result("A1", "fail", code="common_supply_mismatch",
                              message=f"visible_entry_ids 不一致: {hashes}",
                              detail={"hashes": hashes}))
    else:
        expected = sorted({nfc(x) for x in (scope_arms[0].ks or {}).get("visible_entry_ids") or []})
        results.append(Result("A1", "pass",
                              message=(f"common_supply_hash={next(iter(hashes.values()))[:12]} "
                                       f"arms={[r.arm_id for r in scope_arms]} n_entries={len(expected)}"),
                              detail={"hash": next(iter(hashes.values())), "entries": expected}))

    # 派生一致性：每份 ledger 的 common 集合必须等于该 run 自己的 visible_entry_ids
    for r in scope_arms:
        ledger = r.ledger
        own = sorted({nfc(x) for x in (r.ks or {}).get("visible_entry_ids") or []})
        if ledger is None:
            results.append(Result("A1.ledger", "na", code="ledger_unavailable",
                                  message=f"{r.arm_id}: supply_ledger 不可读，派生一致性无法校验"))
            continue
        common = {
            nfc(str(item.get("id")))
            for item in r.ledger_items()
            if item.get("layer") == "common" and all_arm_ids.issubset(set(item.get("visible_to_arms") or []))
        }
        if common != set(own):
            results.append(Result("A1.ledger", "fail", code="supply_ledger_mismatch",
                                  message=f"{r.arm_id}: ledger common 集合与 visible_entry_ids 不一致",
                                  detail={"ledger_common": sorted(common), "visible": own}))
        else:
            results.append(Result("A1.ledger", "pass",
                                  message=f"{r.arm_id}: ledger 共同层派生一致（{len(common)} 项）"))
    return results


def gate_a1_content(scope_arms: list[Run]) -> list[Result]:
    """A1 的内容级配对（15a §5.3 配套约束 4 / §12-R12 / INV-034）。

    判据：同一 `common:<id>` 源在三臂的 `block_sha256` 必须逐块相同。
    这堵的是"同 id 集合、同 token 数、但字节被改"——此前只有 token 数可看。
    """
    missing: list[str] = []
    inconsistent: list[str] = []
    cross_mismatch: list[str] = []
    undeclared: list[str] = []
    declared = {nfc(x) for x in (scope_arms[0].ks or {}).get("visible_entry_ids") or []}
    per_arm: dict[str, dict[str, set[str]]] = {}

    for r in scope_arms:
        hashes: dict[str, set[str]] = {}
        for c in r.calls:
            for b in c.blocks:
                src = str(b.get("source", ""))
                if not src.startswith("common:"):
                    continue
                h = b.get("block_sha256")
                if not isinstance(h, str) or len(h) != 64:
                    missing.append(f"{r.arm_id}#{c.seq}:{src}")
                    continue
                hashes.setdefault(src, set()).add(h)
                cid = nfc(src.split(":", 1)[1])
                if cid not in declared:
                    undeclared.append(f"{r.arm_id}:{src}")
        per_arm[r.arm_id] = hashes
        for src, hs in hashes.items():
            if len(hs) > 1:
                inconsistent.append(f"{r.arm_id}:{src}（{len(hs)} 种内容哈希）")

    # 与 ledger 的 common item sha256 对账：两个**独立声明**必须一致（提高共谋成本）
    ledger_mismatch: list[str] = []
    for r in scope_arms:
        ledger_by_id = {
            nfc(str(item.get("id"))): item for item in r.ledger_items() if item.get("layer") == "common"
        }
        for src, hashes in per_arm.get(r.arm_id, {}).items():
            cid = nfc(src.split(":", 1)[1])
            item = ledger_by_id.get(cid)
            if item is None:
                ledger_mismatch.append(f"{r.arm_id}:{src} 在 ledger 中无对应 common 项")
                continue
            ledger_sha = item.get("sha256")
            if ledger_sha and len(hashes) == 1 and ledger_sha != next(iter(hashes)):
                ledger_mismatch.append(
                    f"{r.arm_id}:{src} manifest 哈希 {next(iter(hashes))[:12]}… ≠ ledger 哈希 {str(ledger_sha)[:12]}…")

    all_sources = sorted({s for m in per_arm.values() for s in m})
    for src in all_sources:
        vals = {arm: next(iter(m[src])) for arm, m in per_arm.items() if m.get(src)}
        if len(set(vals.values())) > 1:
            cross_mismatch.append(f"{src}: {vals}")

    results: list[Result] = []
    problems = missing + inconsistent + cross_mismatch + undeclared + ledger_mismatch
    if not problems:
        n = len(all_sources)
        hash_sample = (next(iter(next(iter(per_arm.values()))[all_sources[0]]))[:12] if n else "-")
        results.append(Result("A1.content", "pass",
                              message=(f"common 块内容哈希跨臂逐块相同（sources={n}，e.g. {hash_sample}…）"),
                              detail={"sources": all_sources}))
        return results
    code = ("common_block_hash_missing" if missing else
            "common_block_hash_inconsistent" if inconsistent else
            "common_supply_content_mismatch" if cross_mismatch else
            "undeclared_common_block" if undeclared else
            "common_block_ledger_mismatch")
    detail = {"missing": missing, "inconsistent": inconsistent,
              "cross_mismatch": cross_mismatch, "undeclared": undeclared,
              "ledger_mismatch": ledger_mismatch}
    results.append(Result("A1.content", "fail", code=code,
                          message="; ".join(problems[:5]), detail=detail))
    return results


def gate_a2(runs: list[Run]) -> list[Result]:
    results: list[Result] = []
    τ_closure_declared = None
    try:
        τ_closure_declared = int(((runs[0].ks or {}).get("tolerance") or {}).get("closure_tokens", 0))
    except (TypeError, ValueError):
        τ_closure_declared = 0

    # A2.1 预算 + 与 meter 的自洽
    budget_fail = []
    ratio_max = 0.0
    for r in runs:
        declared = (r.ks or {}).get("measured_prompt_tokens")
        budget = (r.ks or {}).get("token_budget") or 0
        if isinstance(declared, dict):
            value = int(declared.get(r.arm_id, 0))
            declared_map = {k: int(v) for k, v in declared.items()}
        else:
            value = int(declared or 0)
            declared_map = {r.arm_id: value}
        recomputed = sum(c.prompt_tokens for c in r.calls)
        ratio = value / budget if budget else float("inf")
        ratio_max = max(ratio_max, ratio)
        if budget and value > budget:
            budget_fail.append(f"{r.arm_id}:{value}>{budget}")
        if abs(value - recomputed) > τ_closure_declared:
            budget_fail.append(f"{r.arm_id}: declared={value} != meter={recomputed}")
        # per-arm 映射时，键集必须与本批次的臂一致（防止漏记某臂的实测值）
        extra = sorted(set(declared_map) - {r.arm_id} - set(ARMS))
        if extra:
            budget_fail.append(f"{r.arm_id}: measured_prompt_tokens 含未知臂 {extra}")
        if len(declared_map) > 1 and r.arm_id not in declared_map:
            budget_fail.append(f"{r.arm_id}: measured_prompt_tokens 缺本臂键")
    if budget_fail:
        results.append(Result("A2.1", "fail", code="budget_prompt_exceeded", message="; ".join(budget_fail)))
    else:
        results.append(Result("A2.1", "pass",
                              message=f"prompt_ratio_max={ratio_max:.2f} (token_budget 内；declared==meter)"))

    # A2.2 单次上限
    over_calls = []
    worst = 0
    worst_budget = None
    for r in runs:
        cap = int((r.budget or {}).get("max_prompt_tokens_per_call") or 0)
        worst_budget = cap if worst_budget is None else min(worst_budget, cap)
        for c in r.calls:
            worst = max(worst, c.prompt_tokens)
            if cap and c.prompt_tokens > cap:
                over_calls.append(f"{r.arm_id}#{c.seq}:{c.prompt_tokens}>{cap}")
    if over_calls:
        results.append(Result("A2.2", "fail", code="budget_per_call_exceeded", message="; ".join(over_calls)))
    else:
        ratio = worst / worst_budget if worst_budget else 0.0
        results.append(Result("A2.2", "pass", message=f"max_call_prompt={worst} per_call_max_ratio={ratio:.2f}"))

    # A2.3 run 总 token
    over_total = []
    total_all = 0
    for r in runs:
        total = sum(c.prompt_tokens + c.completion_tokens for c in r.calls)
        total_all += total
        cap = int((r.budget or {}).get("max_llm_tokens_total") or 0)
        if cap and total > cap:
            over_total.append(f"{r.arm_id}:{total}>{cap}")
    if over_total:
        results.append(Result("A2.3", "fail", code="budget_total_exceeded", message="; ".join(over_total)))
    else:
        results.append(Result("A2.3", "pass", message=f"total_tokens={total_all}"))
    return results


def gate_a3(runs: list[Run], scope_arms: list[Run]) -> list[Result]:
    """A3.a：共享调用类上 |ΔP − ΔX| ≤ τ_A3；τ 必须声明且有硬上界。"""
    results: list[Result] = []
    declared = int(((scope_arms[0].ks or {}).get("tolerance") or {}).get("a3_tokens", 0))
    classes = sorted({c.call_class for r in scope_arms for c in r.calls})
    evaluated = 0
    na_reasons: list[str] = []

    for cls in classes:
        arms_with = [r for r in scope_arms if r.calls_of(cls)]
        if len(arms_with) < 2:
            na_reasons.append(f"class={cls}: no_shared_call_class")
            continue
        for i in range(len(arms_with)):
            for j in range(i + 1, len(arms_with)):
                a, b = arms_with[i], arms_with[j]
                ca, cb = a.calls_of(cls), b.calls_of(cls)
                if len(ca) != len(cb):
                    na_reasons.append(f"class={cls} {a.arm_id}/{b.arm_id}: call_count_mismatch {len(ca)}!={len(cb)}")
                    continue
                P_a = sum(c.supply_tokens for c in ca) / len(ca)
                P_b = sum(c.supply_tokens for c in cb) / len(cb)
                X_a = sum(int(ref.get("tokens", 0)) for ref in a.refs()
                          if a.arm_id in (ref.get("visible_to_arms") or []) and ref.get("injected_in") == cls)
                X_b = sum(int(ref.get("tokens", 0)) for ref in b.refs()
                          if b.arm_id in (ref.get("visible_to_arms") or []) and ref.get("injected_in") == cls)
                residual = (P_a - P_b) - (X_a - X_b)
                cap = min(TAU_A3_ABS_MAX, ceil_rel(TAU_A3_REL * min(P_a, P_b)))
                if declared > cap:
                    results.append(Result(
                        "A3", "fail", code="tolerance_above_cap",
                        message=f"class={cls} {a.arm_id}/{b.arm_id}: declared τ_A3={declared} > cap={cap}",
                        detail={"class": cls, "pair": [a.arm_id, b.arm_id], "declared": declared, "cap": cap}))
                    evaluated += 1
                    continue
                ok = abs(residual) <= declared
                evaluated += 1
                results.append(Result(
                    "A3", "pass" if ok else "fail",
                    code="" if ok else "a3_inexplicable_delta",
                    message=(f"class={cls} {a.arm_id}/{b.arm_id}: ΔP={P_a - P_b:.1f} ΔX={X_a - X_b:.1f} "
                             f"observed_residual={residual:.1f} τ_used={declared} cap={cap}"),
                    detail={"class": cls, "pair": [a.arm_id, b.arm_id], "P": [P_a, P_b], "X": [X_a, X_b],
                            "residual": residual, "tau_used": declared, "tau_cap": cap}))
    if not evaluated:
        results.insert(0, Result("A3", "na", code="no_shared_call_class",
                                 message="无可求值的共享调用类: " + "; ".join(na_reasons[:6]),
                                 detail={"reasons": na_reasons}))
    elif na_reasons:
        results.append(Result("A3.na", "na", code="no_shared_call_class",
                              message="部分对不可求值: " + "; ".join(na_reasons[:6]),
                              detail={"reasons": na_reasons}))
    return results


def gate_a3_prime(runs: list[Run], store: "SchemaStore | None" = None) -> list[Result]:
    results: list[Result] = []
    declared_closure = int(((runs[0].ks or {}).get("tolerance") or {}).get("closure_tokens", 0))

    # A3′.1 manifest 闭合 vs meter
    worst_residual = 0
    worst_call = ""
    over_cap: list[str] = []
    breaches: list[str] = []
    for r in runs:
        for c in r.calls:
            residual = abs(c.prompt_tokens - c.manifest_tokens)
            cap = min(TAU_CLOSURE_ABS_MAX, max(8, ceil_rel(TAU_CLOSURE_REL * c.prompt_tokens)))
            if declared_closure > cap:
                over_cap.append(f"{r.arm_id}#{c.seq}: declared={declared_closure} > cap={cap}")
            if residual > worst_residual:
                worst_residual, worst_call = residual, f"{r.arm_id}#{c.seq}"
            if residual > declared_closure:
                breaches.append(f"{r.arm_id}#{c.seq}: residual={residual} > τ={declared_closure}")
    if over_cap:
        results.append(Result("A3′.1", "fail", code="tolerance_above_cap", message="; ".join(over_cap[:4]),
                              detail={"declared": declared_closure}))
    elif breaches:
        results.append(Result("A3′.1", "fail", code="manifest_not_closed", message="; ".join(breaches[:4]),
                              detail={"worst_residual": worst_residual, "worst_call": worst_call}))
    else:
        results.append(Result("A3′.1", "pass",
                              message=f"closure_residual_max={worst_residual} τ_used={declared_closure} (worst {worst_call or '-'})",
                              detail={"worst_residual": worst_residual, "tau_used": declared_closure}))

    # A3′.2 ledger ↔ manifest 双向
    unresolved: list[str] = []
    never_injected: list[str] = []
    for r in runs:
        ids = {nfc(str(i.get("id"))) for i in r.ledger_items()}
        if r.ledger is None:
            never_injected.append(f"{r.arm_id}: ledger_unavailable")
            continue
        # tool_read 的 hash → 命中的 ledger 项也算"已注入"（工具读取也是注入通道，t12 §2）
        sha_to_id = {
            str(item.get("sha256") or ""): nfc(str(item.get("id")))
            for item in r.ledger_items() if item.get("sha256")
        }
        seen: set[str] = set()
        for c in r.calls:
            for src in c.sources():
                prefix, _, target = src.partition(":")
                if prefix not in ("ledger", "common"):
                    unresolved.append(f"{r.arm_id}#{c.seq}:{src}")
                    continue
                if nfc(target) not in ids:
                    unresolved.append(f"{r.arm_id}#{c.seq}:{src}")
                seen.add(nfc(target))
            for block in c.blocks:
                if block.get("kind") != "tool_read":
                    continue
                parsed = parse_tool_read_source(str(block.get("source", "")))
                if parsed and parsed[1] in sha_to_id:
                    seen.add(sha_to_id[parsed[1]])
        for item in r.ledger_items():
            visible = set(item.get("visible_to_arms") or [])
            if item.get("injected") is True and r.arm_id in visible and nfc(str(item.get("id"))) not in seen:
                never_injected.append(f"{r.arm_id}:{item.get('id')}")
    if unresolved:
        results.append(Result("A3′.2", "fail", code="manifest_source_unresolved",
                              message="manifest 供给块无法解析到 ledger: " + "; ".join(unresolved[:5]),
                              detail={"unresolved": unresolved}))
    elif never_injected:
        results.append(Result("A3′.2", "fail", code="declared_but_never_injected",
                              message="ledger 声明 injected=true 但从未注入: " + "; ".join(never_injected[:5]),
                              detail={"never_injected": never_injected}))
    else:
        n_inj = sum(1 for r in runs for i in r.ledger_items() if i.get("injected") is True)
        results.append(Result("A3′.2", "pass", message=f"ledger↔manifest 双向一致（injected items={n_inj}）"))

    # A3′.3 未注入 ref 必须声明且不可达
    #
    # 2026-10-17 重写（t12 B1/B2/B5/B6）。三层判定的**定位被纠正**：
    #   (a) **读白名单**（真正的锁）：agent 的 `tool_read` 只允许落在 run 内的 roles/ artifacts/ review_view/；
    #       越界、路径不可解析、哈希不符、命中 injected=false 的 ref → FAIL（见 audit_tool_reads）
    #   (b) **整文件哈希**：ref.sha256 不得等于任何角色 cwd 文件的哈希（副本检测）
    #   (c) **内容级 n-gram 兜底**：两侧规范化后 32-gram 覆盖率 ≥10% → FAIL。
    #       ⚠️ **明确不抗同义改写 / base64**——那是语义问题，不是字符串问题；本条定位是"防误传/复制粘贴"。
    # 另加输入完整性：ref↔ledger 双向对账、ref.path 必须可解析、roles/ 必须存在且扫描非空。
    problems: list[str] = []
    scanned = 0
    refs_checked = 0

    for r in runs:
        roles_dir = r.dir / "roles"
        cwd_files = r.role_cwd_files()
        if not roles_dir.is_dir():
            problems.append(f"{r.arm_id}: 缺 roles/ 目录（角色 cwd 不存在 ⇒ 副本检测与 A5 都会退化为空断言）")
        elif not cwd_files:
            problems.append(f"{r.arm_id}: roles/ 下没有任何文件（扫描 0 文件 ⇒ 不可验证，按 FAIL 处理）")
        needed_roles = sorted({c.role for c in r.calls if c.role and c.role != "ANALAgent"})
        missing_roles = [role for role in needed_roles if not (roles_dir / role).is_dir()]
        if missing_roles:
            problems.append(f"{r.arm_id}: 角色 cwd 缺失 {missing_roles}（04 §3.1：每角色一个可写根）")

        ref_ids = {nfc(str(ref.get("ref_id"))) for ref in r.refs()}
        # 臂的决策来源声明必须能在 externalized_refs 里找到对应物（删 ref 不得让断言变空）
        classes = {str(ref.get("content_class")) for ref in r.refs()}
        if r.decision_rule_source == "rule_library" and "rules" not in classes:
            problems.append(f"{r.arm_id}: 臂 R 声明 rule_library，但 externalized_refs 无 content_class='rules' 的 ref")
        if r.decision_rule_source == "frozen_primitives" and "primitives" not in classes:
            problems.append(f"{r.arm_id}: 臂 F 声明 frozen_primitives，但 externalized_refs 无 content_class='primitives' 的 ref")
        # supply_report 不得引用不存在的 ref（防"删 ref 留 report"或反之）
        report_ids = {nfc(str(x.get("ref_id"))) for x in (r.ks or {}).get("supply_report") or []}
        ghost = sorted(report_ids - ref_ids)
        if ghost:
            problems.append(f"{r.arm_id}: supply_report 引用了不存在的 ref: {ghost[:3]}")
        ledger_arm_specific = {
            nfc(str(item.get("id"))) for item in r.ledger_items()
            if item.get("layer") == "arm_specific"
        }
        only_ref = sorted(ref_ids - ledger_arm_specific)
        only_ledger = sorted(ledger_arm_specific - ref_ids)
        if only_ref or only_ledger:
            problems.append(
                f"{r.arm_id}: externalized_refs ↔ ledger(arm_specific) 不一致"
                f"（仅 ref: {only_ref[:3]}；仅 ledger: {only_ledger[:3]}）")
        elif not ref_ids:
            problems.append(f"{r.arm_id}: externalized_refs 为空且 ledger 无 arm_specific 项（空断言不可当通过）")

        report = {nfc(str(x.get("ref_id"))) for x in (r.ks or {}).get("supply_report") or []}
        cwd_hashes: dict[str, str] = {}
        cwd_texts: dict[Path, str] = {}
        for path in cwd_files:
            scanned += 1
            try:
                cwd_hashes[sha256_file(path)] = str(path)
            except OSError:  # pragma: no cover
                continue
            text, _err = read_text_checked(path)
            if text is not None:
                cwd_texts[path] = text
        roles_root = roles_dir.resolve()

        for ref in r.refs():
            if ref.get("injected") is not False:
                continue
            refs_checked += 1
            rid = nfc(str(ref.get("ref_id")))
            if rid not in report:
                problems.append(f"{r.arm_id}:{rid} 未出现在 supply_report（A3′.3a）")
            consumer = ref.get("consumer")
            if consumer not in ("rule_engine", "primitives_code", "none"):
                problems.append(f"{r.arm_id}:{rid} consumer 非法: {consumer!r}")
            if ref.get("kind") == "prompt_block":
                problems.append(f"{r.arm_id}:{rid} kind=prompt_block 却标记 injected=false（自相矛盾）")
            sha = ref.get("sha256")
            if not sha:
                problems.append(f"{r.arm_id}:{rid} 缺 sha256，无法做不可达校验（必须预注册可哈希）")
                continue
            ref_path = r.resolve(ref.get("path"))
            if ref.get("kind") in ("file", "tool") and ref_path is None:
                problems.append(
                    f"{r.arm_id}:{rid} ref.path 不可解析（{ref.get('path')!r}）——删路径不得让校验跳过")
                continue
            if ref_path is not None and is_within(ref_path, roles_root):
                problems.append(f"{r.arm_id}:{rid} 的 path 位于角色 cwd 子树: {ref_path}（A3′.3a）")
            if sha in cwd_hashes:
                problems.append(f"{r.arm_id}:{rid} 整文件出现在角色 cwd: {cwd_hashes[sha]}（A3′.3b）")
            if ref_path is None:
                continue
            text, err = read_text_checked(ref_path)
            if err is not None:
                problems.append(f"{r.arm_id}:{rid} {err}（A3′.3c 无法检视 ⇒ FAIL）")
                continue
            ref_grams = ngram_set(text or "")
            if not ref_grams:
                problems.append(
                    f"{r.arm_id}:{rid} 文本过短（< {NGRAM_LEN} 字符），n-gram 兜底不可用（不得当作通过）")
                continue
            for cwd_path, cwd_text in cwd_texts.items():
                hits = ref_grams & ngram_set(cwd_text)
                if not hits:
                    continue
                coverage = len(hits) / len(ref_grams)
                if coverage >= NGRAM_COVERAGE:
                    problems.append(
                        f"{r.arm_id}:{rid} 的内容片段出现在角色 cwd 文件 {cwd_path}"
                        f"（A3′.3c：{len(hits)}/{len(ref_grams)} 个 32-gram，覆盖率 {coverage:.0%}）")

    # ---- 读通道审计（t12 B2：cwd 外直读 / 已申报 tool_read 直读）----
    for r in runs:
        problems.extend(audit_tool_reads(r))

    if problems:
        results.append(Result("A3′.3", "fail", code="noninjected_ref_reachable",
                              message="; ".join(problems[:6]), detail={"problems": problems}))
    else:
        results.append(Result("A3′.3", "pass",
                              message=(f"noninjected_refs 已声明且不可达（refs={refs_checked}；扫描 {scanned} 个 cwd 文件；"
                                       f"读白名单 + 整文件哈希 + 32-gram 兜底；**不抗同义改写/base64**）"),
                              detail={"refs": refs_checked, "cwd_files": scanned}))

    # A3′.4 决策臂零决策调用（双向）
    violations: list[str] = []
    counts = {}
    for r in runs:
        n = len(r.calls_of("decision"))
        counts[r.arm_id] = n
        if r.decision_rule_source in NON_LLM_DECISION_SOURCES and n != 0:
            violations.append(f"{r.arm_id}({r.decision_rule_source}) 有 {n} 次 decision 调用（应为 0）")
        if r.decision_rule_source == "llm_direct" and n == 0:
            violations.append(f"{r.arm_id}(llm_direct) 无 decision 调用（零样本臂必须逐 trial 调用）")
    if violations:
        results.append(Result("A3′.4", "fail", code="arm_collapsed_into_llm", message="; ".join(violations),
                              detail={"decision_calls": counts}))
    else:
        results.append(Result("A3′.4", "pass",
                              message=("decision_calls（**按申报的 call_class 计**）: "
                                       + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
                                       + "；判定来源的强证据见 A3′.5")))
    results += gate_a3_prime5(runs, store)
    return results


def gate_a3_prime5(runs: list[Run], store: SchemaStore | None = None) -> list[Result]:
    """A3′.5 判定重放：臂 R / F 的 predictions 必须能由**纯代码重放**复现。

    - 臂 F（frozen_primitives）：`method=primitives_replay/v1`，来源 = `decode_plan` + 冻结原语库，
      对账 `meta.primitives_commit` 与 `decode_plan_sha256`；
    - 臂 R（rule_library）：`method=rules_replay/v1`，来源 = 规则库，对账 `arm.rule_library_commit`
      （2026-10-17 依 t12 B11 扩展：此前只覆盖 F，R 侧仍只有"数申报的 call_class"）。

    强度（必须保持）：重放证明的是"标签可由冻结输入 + 纯代码导出"，**不是**"已证明未调用 LLM"
    （确定性 LLM 也可能一致）；重放产物的产地仍属编排器申报（`TODO-15a-8` 家族）。
    """
    expected = {
        "frozen_primitives": ("primitives_replay/v1", "primitives_commit"),
        "rule_library": ("rules_replay/v1", "rule_library_commit"),
    }
    targets = [r for r in runs if r.decision_rule_source in expected]
    if not targets:
        return [Result("A3′.5", "na", code="no_replayable_arm",
                       message="本批次无 frozen_primitives / rule_library 臂，判定重放不适用")]

    results: list[Result] = []
    for r in targets:
        method_expected, commit_key = expected[r.decision_rule_source]
        replay_path = r.dir / "replay.json"
        if not replay_path.exists():
            results.append(Result("A3′.5", "fail", code="replay_missing",
                                  message=f"{r.arm_id}: 缺 replay.json（{r.decision_rule_source} 臂必须提供判定重放产物）"))
            continue
        replay = load_json(replay_path)
        if store is not None:
            errors = store.validate(replay, "replay.v1.schema.json")
            if errors:
                results.append(Result("A3′.5", "fail", code="replay_schema_violation",
                                      message=f"{r.arm_id}: {errors[:3]}"))
                continue

        problems: list[str] = []
        if replay.get("method") != method_expected:
            problems.append(f"method={replay.get('method')!r} 应为 {method_expected!r}")
        expected_commit = (r.meta.get("primitives_commit") if commit_key == "primitives_commit"
                           else (r.arm or {}).get("rule_library_commit"))
        if expected_commit and replay.get("decision_source_commit") != expected_commit:
            problems.append("decision_source_commit 不一致: "
                            f"replay={replay.get('decision_source_commit')} meta={expected_commit}")
        if r.decision_rule_source == "frozen_primitives":
            plan_path = r.dir / "decode_plan.json"
            if not plan_path.exists():
                problems.append("缺 decode_plan.json，无法校验重放来源")
            elif replay.get("decode_plan_sha256") != sha256_file(plan_path):
                problems.append("decode_plan_sha256 与落盘 decode_plan.json 不符")
        split_hash = ((r.evaluation or {}).get("split_manifest_hash"))
        if split_hash and replay.get("splits_manifest_hash") != split_hash:
            problems.append("splits_manifest_hash 与 meta.evaluation 不符")
        if problems:
            results.append(Result("A3′.5", "fail", code="replay_provenance_mismatch",
                                  message=f"{r.arm_id}: " + "; ".join(problems)))
            continue

        trials = replay.get("trials") or []
        if sha256_bytes(canonical_json(trials).encode("utf-8")) != replay.get("replay_sha256"):
            results.append(Result("A3′.5", "fail", code="replay_self_inconsistent",
                                  message=f"{r.arm_id}: replay_sha256 与 trials 内容不符"))
            continue
        preds = r.predictions()
        if preds is None:
            results.append(Result("A3′.5", "na", code="no_predictions",
                                  message=f"{r.arm_id}: 无 predictions.jsonl，重放无法比对"))
            continue

        def proj(rows: list[dict]) -> list[tuple]:
            out = []
            for row in rows:
                out.append((str(row.get("trial_id") or row.get("trial_uid")), row.get("y_pred"),
                            bool(row.get("decided", True)),
                            round(float(row.get("confidence") or 0.0), 6)))
            return sorted(out)

        mismatch: list[str] = []
        if len(preds) != int(replay.get("n_trials") or 0):
            mismatch.append(f"n_trials 不一致: replay={replay.get('n_trials')} predictions={len(preds)}")
        if proj(trials) != proj(preds):
            got = {p[0]: p for p in proj(preds)}
            exp = {p[0]: p for p in proj(trials)}
            diff = [k for k in set(got) | set(exp) if got.get(k) != exp.get(k)]
            mismatch.append(f"{len(diff)} 个 trial 重放不一致（e.g. {diff[:3]}）")
        if mismatch:
            results.append(Result("A3′.5", "fail", code="replay_mismatch",
                                  message=f"{r.arm_id}: " + "; ".join(mismatch)))
        else:
            results.append(Result("A3′.5", "pass",
                                  message=(f"{r.arm_id}: predictions 可由 {method_expected} 复现"
                                           f"（{len(trials)} trial；强度=『可按纯代码导出』，产地仍属申报）")))
    return results


def gate_a4(runs: list[Run], scope: str, store: "SchemaStore") -> list[Result]:
    results: list[Result] = []
    n_shots = {r.arm_id: r.n_shot for r in runs}
    demo_present = {r.arm_id for r in runs if r.demo_pack_ref or r.n_shot > 0}

    # A4.1 三臂主比较必须 n_shot=0
    if scope == "three_arm_main":
        bad = {a: n for a, n in n_shots.items() if n != 0}
        if bad:
            results.append(Result("A4.1", "fail", code="fewshot_in_three_arm",
                                  message=f"three_arm_main 要求 n_shot=0，实际 {bad}", detail={"n_shot": bad}))
        else:
            results.append(Result("A4.1", "pass", message="n_shot=0（三臂主比较合法）"))
    else:
        results.append(Result("A4.1", "pass", message=f"scope={scope}（不要求 n_shot=0）"))

    # A4.2 n_shot>=1 ⇒ 臂 L 零样本
    violations = []
    for r in runs:
        if r.arm_id != "L":
            continue
        if r.n_shot != 0:
            violations.append(f"L.n_shot={r.n_shot}")
        if r.demo_pack_ref:
            violations.append("L 声明了 demo_pack")
        demo_blocks = [c.seq for c in r.calls for b in c.blocks if b.get("kind") == "demo"]
        if demo_blocks:
            violations.append(f"L 的 manifest 含 demo 块: {demo_blocks[:3]}")
    if violations:
        results.append(Result("A4.2", "fail", code="arm_L_not_zero_shot", message="; ".join(violations)))
    else:
        results.append(Result("A4.2", "pass", message="臂 L 零样本（n_shot=0、无 demo 块）"))

    # A4.3–A4.5 示范包（仅 n_shot>0 时）
    if not demo_present:
        results += [
            Result("A4.3", "pass", message="无示范包（n_shot=0）"),
            Result("A4.4", "pass", message="无示范包（n_shot=0）"),
            Result("A4.5", "pass", message="无示范包（n_shot=0）"),
            Result("A4.7", "pass", message="无示范包（n_shot=0）"),
        ]
        return results

    header = None
    header_path = None
    for r in runs:
        ref = r.demo_pack_ref or {}
        path = r.resolve(ref.get("path") or "supply/demo_pack.jsonl")
        if path and path.exists():
            rows = load_jsonl(path)
            if rows:
                header, header_path = rows[0], path
            break
    if header is None:
        results.append(Result("A4.3", "fail", code="demo_pack_missing",
                              message="有 n_shot>0 但找不到 demo_pack 头行"))
        return results
    header_errors = store.validate(header, "demo_pack.v1.schema.json")
    if header_errors:
        results.append(Result("A4.3", "fail", code="demo_pack_schema_violation",
                              message=f"{header_path}: {header_errors[:3]}"))
        return results

    excluded = set(header.get("excluded_folds") or [])
    splits_path = None
    for r in runs:
        splits_path = r.resolve("splits.json")
        if splits_path:
            break
    trials = {}
    if splits_path:
        splits = load_json(splits_path)
        trials = {str(t.get("trial_id")): t for t in splits.get("trials") or [] if isinstance(t, dict)}
    leaks = []
    unknown = []
    for tid in header.get("source_trial_ids") or []:
        t = trials.get(str(tid))
        if t is None:
            unknown.append(str(tid))
        elif int(t.get("fold", -1)) in excluded:
            leaks.append(f"{tid}:fold={t.get('fold')}")
    # 行级校验（t12 B10）：头行说训练折、数据行塞测试折内容 —— 必须看数据行
    row_problems: list[str] = []
    data_rows = [row for row in (load_jsonl(header_path) if header_path else [])[1:] if row]
    declared_ids = [str(x) for x in header.get("source_trial_ids") or []]
    picked_ids = sorted({str(t) for g in header.get("groups") or [] for t in g.get("picked") or []})
    if not data_rows:
        row_problems.append("demo_pack 无数据行（只有头行 ⇒ 示范内容未申报，不可验证）")
    else:
        for idx, row in enumerate(data_rows, start=2):
            src = row.get("source_trial_id") or row.get("trial_id")
            if not src:
                row_problems.append(f"第 {idx} 行缺 source_trial_id")
                continue
            src = str(src)
            if src not in declared_ids:
                row_problems.append(f"第 {idx} 行的 trial {src} 未在头行 source_trial_ids 中声明")
            if picked_ids and src not in picked_ids:
                row_problems.append(f"第 {idx} 行的 trial {src} 不在 groups[].picked 中（行级未绑定到抽样结果）")
            t_row = trials.get(src)
            if t_row is None:
                row_problems.append(f"第 {idx} 行的 trial {src} 不在 splits.json")
                continue
            if int(t_row.get("fold", -1)) in excluded:
                row_problems.append(f"第 {idx} 行以训练折 id 声明但 fold={t_row.get('fold')} 属被排除折")
            digest = row.get("features_digest")
            if not digest:
                row_problems.append(f"第 {idx} 行缺 features_digest（内容无法绑定到 trial）")
            elif t_row.get("input_digest") and digest != t_row.get("input_digest"):
                row_problems.append(
                    f"第 {idx} 行 features_digest 与 splits[{src}].input_digest 不符（内容 ≠ 声明的 trial）")
        row_ids = sorted({str(row.get("source_trial_id") or row.get("trial_id")) for row in data_rows})
        if picked_ids and row_ids != picked_ids:
            row_problems.append(f"数据行 trial 集合与 groups.picked 不一致（行={row_ids[:3]}… picked={picked_ids[:3]}…）")
        if len(data_rows) != len(declared_ids) and not picked_ids:
            row_problems.append(f"数据行数 {len(data_rows)} ≠ 头行 source_trial_ids 数 {len(declared_ids)}")
        expected_rows = sum(len(g.get("picked") or []) for g in header.get("groups") or [])
        if picked_ids and len(data_rows) != expected_rows:
            row_problems.append(
                f"数据行数 {len(data_rows)} ≠ Σ len(groups.picked)={expected_rows}（行级绑定不完整或重复）")

    if leaks:
        results.append(Result("A4.3", "fail", code="demo_leak", message="示范来自被排除折: " + "; ".join(leaks[:5])))
    elif unknown:
        results.append(Result("A4.3", "fail", code="demo_leak_unknown_trial",
                              message=f"示范 trial 不在 splits.json: {unknown[:5]}"))
    elif row_problems:
        results.append(Result("A4.3", "fail", code="demo_row_content_mismatch",
                              message="; ".join(row_problems[:4]), detail={"problems": row_problems}))
    else:
        results.append(Result("A4.3", "pass",
                              message=(f"示范 {len(declared_ids)} 个 trial 均在训练折且**数据行逐行绑定**"
                                       f"（excluded={sorted(excluded)}；rows={len(data_rows)}）")))

    # A4.4 抽样可重算
    import random

    groups = header.get("groups") or []
    if not groups:
        results.append(Result("A4.4", "na", code="demo_groups_absent",
                              message="demo_pack 无 groups[]，无法重放抽样（需候选清单）"))
    else:
        n_shot = int(header.get("n_shot") or 0)
        seed = int(header.get("seed") or 0)
        bad = []
        for g in groups:
            sid = f"{g.get('subject_id')}|{g.get('class')}"
            cands = sorted(str(x) for x in g.get("candidates") or [])
            expect = sorted(deterministic_sample(random.Random(seed ^ (zlib.crc32(sid.encode()) & 0xFFFFFFFF)), cands, n_shot))
            got = sorted(str(x) for x in g.get("picked") or [])
            if expect != got:
                bad.append(f"{sid}: expect={expect[:3]} got={got[:3]}")
        if bad:
            results.append(Result("A4.4", "fail", code="demo_sampling_unreproducible",
                                  message="; ".join(bad[:3])))
        else:
            results.append(Result("A4.4", "pass", message=f"{len(groups)} 组示范选择可重放（seed={seed}）"))

    # A4.5 可行性门
    over = []
    for g in groups:
        cands = g.get("candidates") or []
        if int(header.get("n_shot") or 0) > len(cands):
            over.append(f"{g.get('subject_id')}|{g.get('class')}: n_shot>{len(cands)}")
    if over:
        results.append(Result("A4.5", "fail", code="fewshot_infeasible", message="; ".join(over[:5])))
    else:
        results.append(Result("A4.5", "pass", message="n_shot ≤ 每类可用训练 trial 数"))

    # A4.7 示范不得进臂 R
    arms_in_demo = set(header.get("visible_to_arms") or [])
    r_demo_blocks = [c.seq for r in runs if r.arm_id == "R" for c in r.calls
                     if any(b.get("kind") == "demo" for b in c.blocks)]
    if "R" in arms_in_demo or r_demo_blocks:
        results.append(Result("A4.7", "fail", code="demo_leaked_into_arm_R",
                              message=f"visible_to_arms={sorted(arms_in_demo)}；R 的 demo 块={r_demo_blocks[:3]}"))
    else:
        results.append(Result("A4.7", "pass", message=f"示范仅对 {sorted(arms_in_demo)} 可见；臂 R 无 demo 块"))

    # A4.6 敏感性分析不得混入主比较
    if scope == "fewshot_L_sensitivity":
        bad = [r.arm_id for r in runs if not r.sensitivity_only]
        if bad:
            results.append(Result("A4.6", "fail", code="sensitivity_mixed_into_main",
                                  message=f"scope=fewshot_L_sensitivity 但 {bad} 未标 condition.sensitivity_only=true"))
        else:
            results.append(Result("A4.6", "pass", message="敏感性 run 已全部标注，禁止混入主比较"))
    return results


def gate_a5(runs: list[Run], store: SchemaStore) -> list[Result]:
    """A5：predictions 永不为 prompt 的四道锁（15a §3.3 L-a…L-d）+ 指针可解析。

    注意：角色 cwd 与 transcript 的扫描**与是否存在 review_view 无关**——
    否则"删掉 review_view 目录"就成了绕过口。
    """
    results: list[Result] = []
    problems: list[str] = []
    any_view = False

    for r in runs:
        pred_path = r.dir / "predictions.jsonl"
        pred_sha = sha256_file(pred_path) if pred_path.exists() else None

        # L-c' 清单锁（t12 B3）：prompt_manifest 的任何块 source 都不得含 predictions/splits
        for call in r.calls:
            for block in call.blocks:
                src = str(block.get("source", ""))
                lowered = src.lower()
                if "predictions.jsonl" in lowered or "splits.json" in lowered:
                    problems.append(
                        f"{r.arm_id}#{call.seq}: prompt_manifest 的块 source 含 predictions/splits: {src!r}")
        # L-c'' 读通道锁：tool_read 必须可解析、哈希一致、在白名单内、不命中非注入 ref
        problems.extend(f"{r.arm_id}: {msg}" for msg in audit_tool_reads(r)
                        if not msg.startswith(f"{r.arm_id}"))

        # L-b 物理锁 / L-c 审计锁：与视图无关，永远扫
        for cwd_path in r.role_cwd_files():
            if cwd_path.name == "predictions.jsonl" or cwd_path.name == "splits.json":
                problems.append(f"{r.arm_id}: 角色 cwd 含 {cwd_path.name}: {cwd_path}")
            elif pred_sha and sha256_file(cwd_path) == pred_sha:
                problems.append(f"{r.arm_id}: 角色 cwd 含 predictions 副本: {cwd_path}")
        for row in load_jsonl(r.transcript_path):
            if row.get("kind") != "tool_call":
                continue
            blob = canonical_json(row.get("args") or {})
            if "predictions.jsonl" in blob or "splits.json" in blob:
                problems.append(f"{r.arm_id}:seq{row.get('seq')}: tool_call 读了 predictions/splits")

        views = r.review_views()
        if not views:
            continue
        any_view = True
        for path, view in views:
            # L-a 结构锁
            if isinstance(view, dict) and "predictions" in view:
                problems.append(f"{path.name}: 含 predictions 键（L-a 结构锁）")
                continue
            errors = store.validate(view, "review_view.v1.schema.json")
            if errors:
                problems.append(f"{path.name}: schema 违规 {errors[:2]}")
                continue
            # L-d 计量锁
            budget = view.get("budget") or {}
            cap = int(budget.get("cap_tokens") or 0)
            att = sum(int(a.get("tokens") or 0) for a in view.get("attachments") or [] if a.get("included"))
            sysr = int(budget.get("system_and_rubric_tokens") or 0)
            if att != int(budget.get("attachments_tokens") or -1):
                problems.append(f"{path.name}: attachments_tokens={budget.get('attachments_tokens')} != 求和 {att}")
            if cap and att + sysr > cap:
                problems.append(f"{path.name}: 附件 {att}+system {sysr} > cap {cap}")
            for a in view.get("attachments") or []:
                if str(a.get("path", "")).endswith("predictions.jsonl"):
                    problems.append(f"{path.name}: 附件含 predictions.jsonl")
            # 指针：可解析 + 跨度 + token 上界 + 内容绑定
            for ptr in view.get("pointer_table") or []:
                target = r.resolve(ptr.get("path"))
                if target is None:
                    problems.append(f"{path.name}: 指针 {ptr.get('ptr_id')} 悬空 {ptr.get('path')}")
                    continue
                span = int(ptr.get("line_end", 0)) - int(ptr.get("line_start", 0)) + 1
                if span <= 0 or span > POINTER_MAX_SPAN:
                    problems.append(f"{path.name}: 指针 {ptr.get('ptr_id')} 跨度 {span} 越界（≤{POINTER_MAX_SPAN}）")
                if int(ptr.get("tokens", 0)) > POINTER_MAX_TOKENS:
                    problems.append(f"{path.name}: 指针 {ptr.get('ptr_id')} tokens 越界（≤{POINTER_MAX_TOKENS}）")
                if ptr.get("sha256") and sha256_file(target) != ptr["sha256"]:
                    problems.append(f"{path.name}: 指针 {ptr.get('ptr_id')} sha256 与文件不符")

    if problems:
        results.append(Result("A5", "fail", code="predictions_reachable",
                              message="; ".join(problems[:6]), detail={"problems": problems}))
    elif not any_view:
        results.append(Result("A5", "na", code="no_review_view",
                              message="无 review_view/（冒烟或未到评审阶段）；角色 cwd 与 transcript 扫描已通过"))
    else:
        results.append(Result("A5", "pass",
                              message="评审视图合法、附件在 cap 内、指针可解析、predictions 不可达（cwd+transcript 已扫）"))
    return results


def gate_a6(runs: list[Run], store: SchemaStore) -> list[Result]:
    results: list[Result] = []
    for r in runs:
        rows = r.predictions()
        summary = r.summary()
        if rows is None:
            results.append(Result(f"A6.{r.arm_id}", "na", code="no_predictions",
                                  message=f"{r.arm_id}: 无 predictions.jsonl"))
            continue
        if summary is None:
            results.append(Result(f"A6.{r.arm_id}", "fail", code="summary_missing",
                                  message=f"{r.arm_id}: 存在 predictions.jsonl 但缺 artifacts/predictions_summary.json"))
            continue
        errors = store.validate(summary, "predictions_summary.v1.schema.json")
        if errors:
            results.append(Result(f"A6.{r.arm_id}", "fail", code="summary_schema_violation",
                                  message=f"{r.arm_id}: {errors[:3]}"))
            continue
        problems = []
        # 计数重算
        n_total = len(rows)
        n_decided = sum(1 for x in rows if bool(x.get("decided", True)))
        n_undecided = n_total - n_decided
        counts = summary.get("counts") or {}
        if counts.get("n_total") != n_total or counts.get("n_decided") != n_decided \
                or counts.get("n_undecided") != n_undecided:
            problems.append(f"counts 不一致: 声明 {counts.get('n_total')}/{counts.get('n_decided')}/"
                            f"{counts.get('n_undecided')} vs 实测 {n_total}/{n_decided}/{n_undecided}")
        dist: dict[str, int] = {}
        for x in rows:
            key = str(x.get("y_pred")) if bool(x.get("decided", True)) else "undecided"
            dist[key] = dist.get(key, 0) + 1
        declared_dist = {k: int(v) for k, v in (summary.get("pred_distribution") or {}).items() if int(v) != 0}
        if declared_dist != {k: v for k, v in dist.items() if v != 0}:
            problems.append(f"pred_distribution 不一致: {summary.get('pred_distribution')} vs {dist}")
        # source 哈希
        pred_path = r.dir / "predictions.jsonl"
        src = summary.get("source") or {}
        if src.get("sha256") != sha256_file(pred_path):
            problems.append("source.sha256 与 predictions.jsonl 不符")
        if src.get("n_lines") != n_total:
            problems.append(f"source.n_lines={src.get('n_lines')} != {n_total}")
        # 抽样重算
        n_bins = int(((r.evaluation or {}).get("calibration") or {}).get("n_bins") or DEFAULT_N_BINS)
        replay = select_sample(rows, r.run_id, r.arm_id, n_bins)
        sampling = summary.get("sampling") or {}
        if int(sampling.get("seed", -1)) != replay["seed"]:
            problems.append(f"sampling.seed={sampling.get('seed')} != 派生值 {replay['seed']}（种子必须由 run_id|arm|规则名派生）")
        if sampling.get("sample_sha256") != replay["sample_sha256"]:
            problems.append("sample_sha256 与重算不符")
        declared = [{k: s.get(k) for k in ("line_no", "trial_uid", "y_pred")} for s in summary.get("sample") or []]
        actual = [{k: p.get(k) for k in ("line_no", "trial_uid", "y_pred")} for p in replay["picked"]]
        if declared != actual:
            problems.append(f"sample 行与重算不符（声明 {len(declared)} 行 vs 重算 {len(actual)} 行）")
        if int(sampling.get("k_target", -1)) != replay["k_target"]:
            problems.append(f"k_target={sampling.get('k_target')} != {replay['k_target']}")
        # 置信度分箱边界
        edges = (summary.get("confidence") or {}).get("edges")
        if edges is not None and [round(float(x), 6) for x in edges] != [round(x, 6) for x in replay["edges"]]:
            problems.append("confidence.edges 与 n_bins 推出的固定边界不符")
        if problems:
            results.append(Result(f"A6.{r.arm_id}", "fail", code="summary_mismatch",
                                  message=f"{r.arm_id}: " + "; ".join(problems[:4]),
                                  detail={"problems": problems}))
        else:
            results.append(Result(f"A6.{r.arm_id}", "pass",
                                  message=f"{r.arm_id}: counts/distribution/sample 均可重算（k={replay['k_target']}）"))
    return results


# ---- 编排 --------------------------------------------------------------------
def expand_run_dirs(paths: list[str], batch_dir: str | None) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        out.append(Path(p))
    if batch_dir:
        base = Path(batch_dir)
        if not base.is_dir():
            raise InputError(f"--batch-dir 不存在: {base}")
        out += [d for d in sorted(base.iterdir()) if d.is_dir() and (d / "meta.json").exists()]
    if not out:
        raise InputError("未给出任何 run（--run-dir / --batch-dir）")
    return out


def determine_scope(runs: list[Run], explicit: str) -> str:
    scopes = {r.scope for r in runs}
    if explicit != "auto":
        return explicit
    if len(scopes) != 1:
        raise InputError(f"scope_conflict: 各 run 的 meta.condition.comparison_scope 不一致: {sorted(map(str, scopes))}")
    scope = scopes.pop()
    if scope is None:
        raise InputError("scope_missing: meta.condition.comparison_scope 未设置（15a §6.2）")
    if scope not in SCOPES:
        raise InputError(f"scope 非法: {scope!r}（允许 {SCOPES}）")
    return scope


def run_checks(run_dirs: list[Path], scope_arg: str, registry: Path | None) -> Report:
    store = SchemaStore()
    runs = [Run(p) for p in run_dirs]
    arm_ids = [r.arm_id for r in runs]
    if len(set(arm_ids)) != len(arm_ids):
        raise InputError(f"同一批次里臂重复: {arm_ids}")
    scope = determine_scope(runs, scope_arg)
    if scope == "three_arm_main" and set(arm_ids) != {"R", "F", "L"}:
        raise InputError(f"three_arm_main 需要 R/F/L 三臂齐全，实际 {sorted(arm_ids)}")
    if scope == "fewshot_RF" and not {"R", "F"}.issubset(set(arm_ids)):
        raise InputError(f"fewshot_RF 需要 R 与 F，实际 {sorted(arm_ids)}")
    scope_arms = _scope_arms(runs, scope)
    all_arm_ids = {r.arm_id for r in scope_arms}

    # 契约未登记 → 降级（15a §9 迁移规则）
    versions = {(r.ks or {}).get("schema_version") for r in runs}
    if versions != {"knowledge_supply/v2"}:
        results = [
            Result("A1", "na", code="not_registered",
                   message=f"knowledge_supply 版本={sorted(map(str, versions))}；v1 下 A3/A3′ 不可判"),
            Result("A3", "na", code="not_registered",
                   message="A3 需 knowledge_supply/v2（15a F7 / t11 待登记）"),
            Result("A3′", "na", code="not_registered", message="A3′ 需 v2 的 tolerance / arms / supply_ledger"),
            Result("REGISTRATION", "na", code="not_registered",
                   message="契约未登记：禁止判 PASS（15a §9 迁移规则）"),
        ]
        # 注意：run_checks 的 `registry` 参数是**数据集 registry**（P3 用），不是断言注册表；
        # 断言注册表恒为 tools/assertion_registry.json（DEFAULT_ASSERTION_REGISTRY）。
        degraded = dict(_load_ownership())
        degraded["_pairing"] = _load_pairing_status()
        return Report(scope=scope, arms=sorted(arm_ids), results=results, inv034=degraded)

    # schema 校验（v2 结构）
    schema_problems = []
    for r in runs:
        errors = store.validate(r.ks, "knowledge_supply.v2.schema.json")
        if errors:
            schema_problems.append(f"{r.arm_id}: {errors[:3]}")
        ledger = r.ledger
        if ledger is not None:
            ledger_errors = store.validate(ledger, "supply_ledger.v1.schema.json")
            if ledger_errors:
                schema_problems.append(f"{r.arm_id}: ledger: {ledger_errors[:3]}")
    results: list[Result] = []
    if schema_problems:
        results.append(Result("SCHEMA", "fail", code="knowledge_supply_schema_violation",
                              message="; ".join(schema_problems[:4])))
    else:
        results.append(Result("SCHEMA", "pass", message="knowledge_supply/v2 与 supply_ledger/v1 结构合法"))

    # transcript 结构：每条 llm_call 必须符合 llm_call/v1（含 block_sha256 必填）
    call_problems: list[str] = []
    for r in runs:
        for c in r.calls:
            errors = store.validate(c.raw, "llm_call.v1.schema.json")
            if errors:
                call_problems.append(f"{r.arm_id}#{c.seq}: {errors[:2]}")
                break
    if call_problems:
        results.append(Result("SCHEMA.calls", "fail", code="llm_call_schema_violation",
                              message="; ".join(call_problems[:4])))
    else:
        results.append(Result("SCHEMA.calls", "pass",
                              message=f"llm_call/v1 结构合法（{sum(len(r.calls) for r in runs)} 条调用）"))

    results.append(gate_p1(runs))
    results.append(gate_p2(runs))
    results.append(gate_p2_repr(runs))
    results.append(gate_p3(runs, registry))
    results.append(gate_p4(runs))
    results += gate_a1(runs, scope_arms, all_arm_ids)
    results += gate_a1_content(scope_arms)
    results += gate_a2(runs)
    results += gate_a3(runs, scope_arms)
    results += gate_a3_prime(runs, store)  # 内含 A3′.5（判定重放）
    results += gate_a4(runs, scope, store)
    results += gate_a5(runs, store)
    results += gate_a6(runs, store)
    inv034 = dict(_load_ownership())
    inv034["_pairing"] = _load_pairing_status()
    return Report(scope=scope, arms=sorted(arm_ids), results=results, inv034=inv034)


def assert_view_has_no_predictions(view: dict) -> None:
    """拼 prompt 前的结构锁（15a §3.3 L-a）：任何含 predictions 键的视图必须被拒。

    这是"不得存在把 predictions 全量放入 prompt 的路径"的可执行落点：
    编排器在用 review_view 拼 prompt 之前必须调用本函数（或等价的 schema 校验）。
    """
    if "predictions" in view:
        raise ValueError("review_view 含 predictions 键：禁止进入 prompt（15a §3.3 L-a）")


def print_human(report: Report) -> None:
    print(f"check_token_gates: scope={report.scope} arms={','.join(report.arms)}")
    print(f"REGISTRATION: {report.registration}")
    print(f"INV034: {_ownership_line(report.inv034, report.inv034.get('_pairing'))}")
    for r in report.results:
        status = {"pass": "PASS", "fail": "FAIL", "na": "N/A "}[r.status]
        suffix = f"  [{r.code}]" if r.code else ""
        print(f"{r.id:<10} {status} {r.message}{suffix}")
    print(f"VERDICT: {report.verdict.upper()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="token 三道闸检查（A1/A2/A3 + A3′ + A4/A5/A6），规格见 docs/analagent/15a-protocol-spec.md")
    parser.add_argument("--run-dir", action="append", default=[], help="可重复；三臂 = 三个 run 目录")
    parser.add_argument("--batch-dir", default=None, help="按 meta.arm.id 收集子目录")
    parser.add_argument("--scope", default="auto",
                        choices=["auto", *SCOPES], help="默认读 meta.condition.comparison_scope")
    parser.add_argument("--registry", default=None, help="data/registry.yaml（用于 P3）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--strict", action="store_true", help="NA 也视为失败（严格模式）")
    parser.add_argument("--check-assertion-registry", nargs="?", const="", default=None,
                        metavar="PATH",
                        help="只校验断言注册表是否满足 INV-034（不给 PATH 则用 tools/assertion_registry.json）")
    args = parser.parse_args(argv)

    source_text = Path(__file__).read_text(encoding="utf-8")
    registry_path = (Path(args.check_assertion_registry) if args.check_assertion_registry
                     else DEFAULT_ASSERTION_REGISTRY)
    if args.check_assertion_registry is not None:
        try:
            spec_path = REPO_ROOT / "docs" / "analagent" / "15a-protocol-spec.md"
            spec_text = spec_path.read_text(encoding="utf-8") if spec_path.exists() else None
            errors = validate_assertion_registry(load_assertion_registry(registry_path), source_text, spec_text)
        except InputError as exc:
            print(f"INV-034: FAIL  {exc}", file=sys.stderr)
            return 2
        if errors:
            print("INV-034: FAIL")
            for e in errors:
                print(" -", e)
            return 1
        print(f"INV-034: PASS  断言注册表合规（{registry_path}）")
        try:
            own = (load_assertion_registry(registry_path).get("ownership") or {})
        except InputError:
            own = {}
        pairing = _load_pairing_status(registry_path)
        print(_ownership_line(own, pairing))
        if pairing["waivers"]:
            print("WAIVER（原理性：不存在可构造的同对象断言；**计入上面的未闭合总数**）: "
                  + ", ".join(pairing["waivers"]))
        if pairing["pending"]:
            print("暂缺（可行但未实现的同对象断言；**计入上面的未闭合总数**）: "
                  + ", ".join(pairing["pending"]))
        return 0

    # 正常 run 前先确认"本工具自己的断言集"合规：不可验证 ⇒ 不得判 PASS
    spec_path = REPO_ROOT / "docs" / "analagent" / "15a-protocol-spec.md"
    spec_text = spec_path.read_text(encoding="utf-8") if spec_path.exists() else None
    try:
        registry_obj = load_assertion_registry(registry_path)
        registry_errors = validate_assertion_registry(registry_obj, source_text, spec_text)
    except InputError as exc:
        print(f"check_token_gates: INVALID  {exc}", file=sys.stderr)
        return 2
    if registry_errors:
        print("check_token_gates: INVALID  断言注册表违反 INV-034，本工具不可信：", file=sys.stderr)
        for e in registry_errors:
            print(" -", e, file=sys.stderr)
        return 2

    try:
        run_dirs = expand_run_dirs(args.run_dir, args.batch_dir)
        registry = Path(args.registry) if args.registry else None
        if registry is None:
            default_registry = REPO_ROOT / "data" / "registry.yaml"
            registry = default_registry if default_registry.exists() else None
        report = run_checks(run_dirs, args.scope, registry)
    except InputError as exc:
        if args.json:
            print(json.dumps({"verdict": "invalid", "error": str(exc), "registration": REGISTRATION_NOTE},
                             ensure_ascii=False, indent=2))
        else:
            print(f"check_token_gates: INVALID  {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({
            "scope": report.scope,
            "arms": report.arms,
            "registration": report.registration,
            "assertions": [r.as_dict() for r in report.results],
            "inv034": {k: v for k, v in report.inv034.items() if k != "rule"},
            "inv034_total_open": (len(report.inv034.get("known_gaps") or [])
                                  + len((report.inv034.get("_pairing") or {}).get("waivers") or [])
                                  + len((report.inv034.get("_pairing") or {}).get("pending") or [])),
            "verdict": report.verdict,
            "exit_code": report.exit_code,
        }, ensure_ascii=False, indent=2))
    else:
        print_human(report)

    code = report.exit_code
    if args.strict and any(r.status == "na" for r in report.results) and code == 0:
        print("STRICT: 存在 N/A 断言，按严格模式判失败", file=sys.stderr)
        code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
