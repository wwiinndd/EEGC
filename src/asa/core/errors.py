class AsaError(Exception):
    """Structured error: code + short message."""

    def __init__(self, code: str, message: str, detail=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.detail = detail or {}


# ---- error catalog (R71/R76) -------------------------------------------
# Stable public codes.  ``segment`` is the numeric block from R76; ``phase`` is
# the semantic stage.  Four legacy codes (F-040/F-060/F-070/F-140) predate the
# final R76 blocks and are kept unchanged for API/log compatibility.  This is a
# *confirmed policy* (2026-12-02): code values are the external contract, so the
# numeric-block deviation is registered in ``SEGMENT_EXCEPTIONS`` and callers
# that need domain grouping should use ``phase`` (``describe()``/``catalog()``)
# instead of the raw numeric range.
ERROR_SCHEMA = "asa.errors/v1"

SEGMENTS = (
    {"id": "general", "range": [0, 29], "title": "通用/配置/存储"},
    {"id": "data", "range": [30, 59], "title": "读取/数据/划分"},
    {"id": "preprocess", "range": [60, 89], "title": "预处理/构建"},
    {"id": "supervisor", "range": [90, 119], "title": "监督者/提案/审批"},
    {"id": "split", "range": [120, 149], "title": "划分（工具码 F-140 兼容占用）"},
    {"id": "knowledge", "range": [150, 179], "title": "知识/检索/核验"},
    {"id": "space", "range": [180, 209], "title": "空间/审计"},
    {"id": "build", "range": [210, 239], "title": "构建"},
    {"id": "asset", "range": [240, 269], "title": "资产/导入"},
    {"id": "apply", "range": [270, 299], "title": "应用"},
    {"id": "runtime", "range": [300, 329], "title": "运行时/崩溃/清理"},
)

#: code -> (symbol, one-line meaning, semantic phase)
ERROR_CATALOG = {
    "F-000": ("UNKNOWN", "未知错误兜底", "general"),
    "F-001": ("INPUT_INVALID", "输入参数/路径/存储上限不合法", "general"),
    "F-002": ("HASH_MISMATCH", "哈希不一致/内容被篡改", "general"),
    "F-003": ("NOT_APPROVED", "缺少用户批准或批准不匹配", "general"),
    "F-010": ("READ_ERROR", "数据读取失败", "data"),
    "F-011": ("UNSUPPORTED_FORMAT", "不支持的数据格式", "data"),
    "F-020": ("PREPROCESS_FAILED", "预处理失败/无产出", "preprocess"),
    "F-030": ("SPLIT_INFEASIBLE", "划分不可行", "data"),
    "F-031": ("SPLIT_CLASS_MISSING", "类别缺失/不一致", "data"),
    "F-032": ("SPLIT_SUBJECT_OVERLAP", "受试者重叠", "data"),
    "F-040": ("KNOWLEDGE_INSUFFICIENT", "知识/agent 输出/检索预算不足", "knowledge"),
    "F-041": ("WEB_SEARCH_FAILED", "网络检索/抓取失败", "knowledge"),
    "F-042": ("KNOWLEDGE_VERIFY_FAILED", "知识核验/版本冲突", "knowledge"),
    "F-051": ("SPACE_REVIEW_FAILED", "空间审计失败/耗尽", "space"),
    "F-060": ("BUILD_FAILED", "构建/预处理无产出", "preprocess"),
    "F-070": ("IMPORT_INVALID", "导入/预处理产物非法", "asset"),
    "F-080": ("STORAGE_LIMIT", "存储超限", "general"),
    "F-090": ("SUPERVISOR_REENTRY_EXHAUSTED", "再次唤起用尽", "supervisor"),
    "F-091": ("PROPOSALS_EXHAUSTED", "提案 3 次失败", "supervisor"),
    "F-092": ("USER_ABANDONED", "用户放弃/审批超时", "supervisor"),
    "F-140": ("TOOL_INVALID", "工具缺失/工具包请求非法", "tools"),
    "F-210": ("BUILD_LABEL_MISSING", "构建标签缺失/无 plan", "build"),
    "F-211": ("CHANNEL_MISMATCH", "构建输入通道/时长不一致", "build"),
    "F-270": ("APPLY_FAILED", "应用全部失败（仍写 report）", "apply"),
    "F-271": ("BATCH_REQUIRED", "自适应资产仅批量/组内单元不足", "apply"),
    "F-272": ("INPUT_INCOMPATIBLE", "输入与资产不兼容", "apply"),
    "F-273": ("ASSET_INVALID", "资产无效/哈希/参考缺失", "apply"),
    "F-320": ("RUNTIME_BUDGET", "token/费用/provider/工具/超时失败", "runtime"),
    "F-321": ("SESSION_CLOSED", "会话停止/取消后仍提交", "runtime"),
    "F-322": ("FLOW_REUSED", "跨 flow 复用/重复启动", "runtime"),
    "F-323": ("BUSY", "写操作互斥：已有 build/写操作进行中", "runtime"),
}

#: Codes whose numeric block differs from their semantic phase (see R76).
SEGMENT_EXCEPTIONS = {
    "F-040": "numeric block is data (030-059); semantic phase is knowledge",
    "F-060": "numeric block is preprocess (060-089); also covers build failure",
    "F-140": "numeric block is split (120-149); semantic phase is tools",
    "F-070": "numeric block is preprocess (060-089), semantic phase is asset/import",
}


def segment_for(code: str) -> str:
    """Return the R76 numeric segment id for an ``F-NNN`` code."""
    try:
        number = int(str(code).split("-", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid error code: {code!r}") from exc
    for seg in SEGMENTS:
        lo, hi = seg["range"]
        if lo <= number <= hi:
            return seg["id"]
    return "unknown"


def describe(code: str) -> dict:
    """Return the catalog entry for ``code`` (``{"code","symbol","message","phase","segment"}``)."""
    symbol, message, phase = ERROR_CATALOG.get(
        str(code), ("UNKNOWN", "unregistered error code", "unknown"))
    return {"code": str(code), "symbol": symbol, "message": message,
            "phase": phase, "segment": segment_for(code)}


def catalog() -> dict:
    """Machine-readable error catalog (``asa.errors/v1``)."""
    return {
        "schema": ERROR_SCHEMA,
        "segments": [dict(s) for s in SEGMENTS],
        "exceptions": dict(SEGMENT_EXCEPTIONS),
        "codes": {code: describe(code) | {"symbol": ERROR_CATALOG[code][0],
                                          "message": ERROR_CATALOG[code][1],
                                          "phase": ERROR_CATALOG[code][2]}
                  for code in sorted(ERROR_CATALOG)},
    }
