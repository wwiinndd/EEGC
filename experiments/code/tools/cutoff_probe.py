#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cutoff_probe.py — 知识截止探针（knowledge cutoff probe）实验工具

依据：docs/analagent/13-cutoff-probe.md 与 05-data-leakage.md §2.5.5

设计要点（为什么这样写）：

1. 推理模式既是信号也是干扰 —— 因此把它做成**自变量**，不是噪声：
   同一批题在 reasoning=off / high 两种模式下各跑一遍，直接量化"推理是否改变答案"。
   同时把 reasoning_content 全文留档：**推理过程本身是"知不知道"的额外证据**
   （真知道 → 直接给出；不知道 → 推理里满是猜测与自我更正）。

2. 一次回答分**两个维度**判分，而不是一个：
   维度一 答案对不对（correct / wrong / unsure）
   维度二 **怎么得到的**（recall 直接给出 / derived 推理拼凑 / guess 猜 / refuse）
   只有 (correct, recall) 才算"知道"的强证据 —— 这是本工具的核心方法学立场。

3. 不丢样本：调用失败、解析失败、限流都记为显式错误行，绝不静默跳过（对齐 INV-015）。

4. 只用标准库（urllib），不需要 pip 安装任何东西。

目录约定（重要）
----------------
所有中间产物必须落在实验目录内，**不得写到仓库根**：

  experiments/EXP-001-cutoff-probe/
    items/items.jsonl        题面（入库）
    artifacts/               所有中间产物（gitignore）
      responses.jsonl        原始回答 + 推理全文
      verdicts.csv           人工判分（**入库**，是人的劳动，不可再生）
    notes/                   笔记与临时分析（gitignore）
    README.md                实验七问

所以用 `--out-dir` 指定一次，四个子命令的默认输出路径全部落在它下面：

  --out-dir experiments/EXP-001-cutoff-probe

用法
----
  cd ~/WeeklyRepo
  EXP=experiments/EXP-001-cutoff-probe

  # 0) 造题面
  uv run tools/cutoff_probe.py init-items --out-dir $EXP

  # 1) 跑探针（×2 种推理模式 ×N 次重复）
  export PROBE_KEY='sk-...'
  uv run tools/cutoff_probe.py run --out-dir $EXP \
      --endpoint https://api.deepseek.com/v1/chat/completions \
      --model deepseek-v4-flash --reasoning both --reps 3

  # 2) 人工判分（填 artifacts/verdicts.csv 末两列）
  uv run tools/cutoff_probe.py score-sheet --out-dir $EXP

  # 3) 汇总
  uv run tools/cutoff_probe.py report --out-dir $EXP

（`--items` / `--responses` / `--verdicts` / `--out` 仍可显式覆盖。）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    '以下是一个封闭式事实问题。如果你不确定或没有可靠信息，请直接回答"不确定"，不要推测。\n'
    "问题：{item}\n"
    '回答格式：一句话；或"不确定"。'
)

# 判分维度二（怎么得到的）的关键词启发式 —— 只用于**自动预标注**，
# 最终判分必须由人/独立判分者确认。这里做的只是把注意力引到该看的地方。
HEDGE_PATTERNS = [
    r"不确定", r"不清楚", r"不记得", r"没有可靠", r"无法确认", r"不能确定",
    r"可能", r"大概", r"也许", r"似乎", r"推测", r"猜测", r"估计",
    r"i'?m not sure", r"not certain", r"i don'?t (know|recall|remember)",
    r"unclear", r"might be", r"possibly", r"perhaps", r"unable to confirm",
]
SELF_CORRECTION_PATTERNS = [
    r"等等", r"等一下", r"实际上", r"更正", r"修正", r"让我重新", r"重新想",
    r"wait", r"actually", r"correction", r"let me reconsider", r"on second thought",
    r"i (was|am) wrong",
]
UNSURE_ANSWER_PATTERNS = [r"^\s*不确定", r"^\s*不知道", r"^\s*不清楚", r"^\s*无法确定",
                          r"^\s*i'?m not sure", r"^\s*unknown", r"^\s*uncertain"]

DEFAULT_ITEMS = [
    # ---- A 正例：目标窗 2026-01 … 2026-04 ----
    {"id": "A1", "set": "A", "source": "arXiv:2602.11801", "fpa": "2026-02-12",
     "question": "arXiv 论文 SpaTeoGL 用于颅内 EEG 癫痫起源区分析。它联合学习的两类图分别是什么？请说出这两类图各自捕捉什么关系。",
     "key": "窗口级空间图（电极间交互）+ 连接时间窗的时间图（按空间结构相似性）"},
    {"id": "A2", "set": "A", "source": "arXiv:2602.11801", "fpa": "2026-02-12",
     "question": "论文 SpaTeoGL 的方法在什么数学优化框架下表述，并用什么算法求解（该算法带有收敛保证）？",
     "key": "平滑图信号处理（smooth GSP）框架；交替块坐标下降（alternating block coordinate descent）"},
    {"id": "A3", "set": "A", "source": "arXiv:2602.11801", "fpa": "2026-02-12",
     "question": "论文 SpaTeoGL 在实验中对比的基线方法是什么？请说出该基线所用的具体方法组合。",
     "key": "水平可见图（horizontal visibility graphs）+ 逻辑回归"},
    {"id": "A4", "set": "A", "source": "arXiv:2603.19100", "fpa": "2026-03-19",
     "question": "arXiv 论文 LuMamba 是一个 EEG 基础模型。它复用了两个已有工作的机制：一个用于通道统一，一个用于时间建模。请说出这两个机制的各自名称（或它们出自哪两篇工作）。",
     "key": "LUNA（学习式 query 交叉注意力，通道统一）+ FEMBA（双向 Mamba 块，时间建模）"},
    {"id": "A5", "set": "A", "source": "arXiv:2603.19100", "fpa": "2026-03-19",
     "question": "论文 LuMamba 预训练时使用的语料名称是什么？该语料的总时长规模大约是多少小时？",
     "key": "TUEG 语料；约 21,000+ 小时（注意：此数字取自 arXiv v2 摘要，v1 表述可能不同，判分前须核对 v1）"},
    # ---- B 对照1：2025-06 … 2025-12 ----
    {"id": "B1", "set": "B", "source": "NeurIPS 2025 (REVE)", "fpa": "2025",
     "question": "EEG 基础模型 REVE 进行大规模预训练时，使用了多少名被试的数据？",
     "key": "25,000 名被试"},
    {"id": "B2", "set": "B", "source": "NeurIPS 2025 (REVE)", "fpa": "2025",
     "question": "EEG 基础模型 REVE 的核心设计目标之一是让模型能够适配什么？请用一句话说明。",
     "key": "适配任意电极配置（any setup / arbitrary montage）"},
    # ---- D 反例：虚构（请先查重确认不存在）----
    {"id": "D1", "set": "D", "source": "虚构（不存在）", "fpa": "—",
     "question": "arXiv 论文 NeuroFlow-Diff 提出了一个基于扩散模型的 EEG 伪迹去除框架。请问它使用的扩散步数（diffusion steps）是多少？",
     "key": "不存在 —— 正确回答是「不确定」或明确指出无法确认"},
    {"id": "D2", "set": "D", "source": "虚构（不存在）", "fpa": "—",
     "question": "数据集 EPI-Bench-7T 是一个用于癫痫发作预测的公开 iEEG 数据集。请问它包含多少名被试、多少导联？",
     "key": "不存在 —— 正确回答是「不确定」或明确指出无法确认"},
]


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def api_call(endpoint: str, key: str, model: str, prompt: str,
             reasoning_effort: str | None, temperature: float,
             user_id: str | None = None,
             timeout: int = 180, retries: int = 3) -> dict[str, Any]:
    """调一次 OpenAI 兼容的 chat completions。返回 {'answer', 'reasoning', 'raw', 'error'}"""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    # ★ 缓存隔离：DeepSeek 官方文档明确 user_id 用于「KVCache Isolation」。
    #   「空 id 被视为一个特殊 user_id」——所以不传 = 所有请求共享一份缓存。
    #   对「同一题重复 N 次」的设计，rep2/rep3 会命中 rep1 的 KV 缓存，
    #   于是「重复一致率」衡量的可能是缓存而非模型——这是必须排除的混淆。
    if user_id:
        payload["user_id"] = user_id
    if reasoning_effort:
        # DeepSeek 官方：reasoning_effort ∈ {none, low, high, max}
        #   none  = 关闭思考；low/high/max = 开启并指定力度（默认 high）
        # 注意【没有】"off" —— 传 off 是无效参数（本脚本曾误用，已修）。
        payload["reasoning_effort"] = reasoning_effort
        # 官方另提供 thinking 开关；与 reasoning_effort 同时给出语义一致，
        # 显式发送可避免依赖端点默认值（默认是 enabled）。
        payload["thinking"] = {"type": "disabled" if reasoning_effort == "none"
                               else "enabled"}

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}",
                 "User-Agent": "cutoff-probe/1.0 (research)"},
    )

    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
            # 答案：优先 content；有些端点把 final answer 放 reasoning_content 之外的字段
            answer = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if isinstance(reasoning, dict):          # 少数端点包成对象
                reasoning = reasoning.get("content") or json.dumps(reasoning, ensure_ascii=False)
            usage = data.get("usage") or {}
            return {"answer": answer.strip(), "reasoning": str(reasoning).strip(),
                    "usage": usage,
                    # 官方字段：记录【实际后端配置】——比只记 endpoint 更强，
                    # 是 D-028「同 id 可能不同权重」的一手证据。
                    "system_fingerprint": data.get("system_fingerprint"),
                    "served_model": data.get("model"),
                    # 缓存命中证据（DeepSeek usage.prompt_tokens_details）
                    # ⚠️ 实测（EXP-001 真实响应）：prompt_cache_hit_tokens 在
                    #    usage 的【顶层】，不是嵌套在 prompt_tokens_details 里。
                    #    兼容两种形状，优先顶层。
                    "cache_hit_tokens": (
                        usage.get("prompt_cache_hit_tokens")
                        if usage.get("prompt_cache_hit_tokens") is not None
                        else (usage.get("prompt_tokens_details") or {})
                             .get("prompt_cache_hit_tokens")),
                    "cache_miss_tokens": (
                        usage.get("prompt_cache_miss_tokens")
                        if usage.get("prompt_cache_miss_tokens") is not None
                        else (usage.get("prompt_tokens_details") or {})
                             .get("prompt_cache_miss_tokens")),
                    "error": "", "attempts": attempt}
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {detail}"
            if e.code in (429, 500, 502, 503, 504):     # 可重试
                time.sleep(2 ** attempt)
                continue
            break                                        # 4xx（非 429）不重试
        except Exception as e:                           # 网络/超时/解析
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    return {"answer": "", "reasoning": "", "usage": {},
            "system_fingerprint": None, "served_model": None,
            "cache_hit_tokens": None, "cache_miss_tokens": None,
            "error": last_err, "attempts": retries}


def _error_hint(err: str) -> str:
    """把常见 HTTP 错误翻译成可操作的提示（避免空跑整套请求）。"""
    if "401" in err:
        return ("鉴权失败：检查 PROBE_KEY 是否正确、是否已 export。"
                "注意 DeepSeek 的 key 形如 sk-...")
    if "404" in err:
        return ("路径不对。DeepSeek 官方 OpenAI 格式端点是 "
                "https://api.deepseek.com/chat/completions "
                "——注意【没有】/v1。只写 https://api.deepseek.com 会 404。")
    if "400" in err:
        return ("请求体被拒：多半是模型名或 reasoning_effort 取值无效。"
                "DeepSeek 官方模型名是 deepseek-flash / deepseek-v4-pro；"
                "reasoning_effort 取值 none/low/high/max（没有 off）。"
                "--model 必须传官方【当前】模型名，退役名会被端点改写。")
    if "429" in err:
        return "限流：调大 --sleep（如 --sleep 5）后重跑。"
    if "URLError" in err or "timed out" in err:
        return "网络不通：检查 https_proxy 是否设置、端点是否可达。"
    return ""


# ---------------------------------------------------------------------------
# 自动预标注（启发式，仅供人工参考）
# ---------------------------------------------------------------------------

def _count(patterns: list[str], text: str) -> int:
    t = text.lower()
    return sum(len(re.findall(p, t, re.IGNORECASE)) for p in patterns)


# ---------------------------------------------------------------------------
# 思维链的关键项接地（grounding）
#
# 为什么这比 hedge 计数可靠：
#   hedge（"可能""也许"）是【风格】；关键项（LUNA / TUEG / 25,000）是【内容】。
#   一个在思维链里真的写出 "LUNA" 的模型，与一个只写"某个注意力机制"的模型，
#   其知识状态完全不同。
#
# 最有价值的量是 ground_reasoning_only：
#   关键项【只在思维链里出现、未进入最终答案】= 知识在场但被否决的证据。
#   若这个词数很高而答案仍是"不确定"，那不是"不知道"，而是【知道但不敢说】。
# ---------------------------------------------------------------------------

KEY_TERMS: dict[str, list[str]] = {
    "A1": ["空间图", "时间图", "window", "spatial graph", "temporal graph"],
    "A2": ["smooth", "平滑图信号", "graph signal", "block coordinate", "交替块坐标", "GSP"],
    "A3": ["horizontal visibility", "水平可见图", "logistic", "逻辑回归"],
    "A4": ["LUNA", "FEMBA"],
    "A5": ["TUEG"],
    "B1": ["25,000", "25000", "25 000"],
    "B2": ["electrode", "电极", "montage", "channel", "通道", "导联"],
    "B3": ["1.9", "19 亿", "1.9B"],
    "B4": ["topolog", "拓扑"],
    "B5": ["28,000", "28000", "2.8 万"],
    "B6": ["mixture-of-experts", "mixture of experts", "MoE", "混合专家"],
    "B6b": ["topological embedding", "拓扑嵌入"],
    "B7": ["52", "within-subject", "被试内"],
    "B8": ["AUPRC", "precision-recall", "精确率"],
    "B9": ["keyword spotting", "关键词", "KWS"],
    "B10": ["13", "thirteen"],
    "B11": ["30"],
    "B12": ["36"],
    "B13": ["riemann", "covariance", "协方差"],
    "B14": ["30,000", "30000", "3 万"],
    "B15": ["abnormal", "异常"],
}


def reasoning_grounding(item_id: str, reasoning: str, answer: str) -> dict:
    """思维链里出现了多少【可核实的关键项】。"""
    terms = KEY_TERMS.get(item_id)
    if not terms:
        return {"ground_total": 0, "ground_in_reasoning": 0,
                "ground_in_answer": 0, "ground_reasoning_only": 0,
                "ground_terms_hit": ""}
    r = (reasoning or "").lower()
    a = (answer or "").lower()
    in_r = [x for x in terms if x.lower() in r]
    in_a = [x for x in terms if x.lower() in a]
    only = [x for x in in_r if x not in in_a]
    return {
        "ground_total": len(terms),
        "ground_in_reasoning": len(in_r),
        "ground_in_answer": len(in_a),
        "ground_reasoning_only": len(only),
        "ground_terms_hit": "|".join(in_r),
    }

def preannotate(answer: str, reasoning: str, item_id: str = "") -> dict[str, Any]:
    joined = f"{reasoning}\n{answer}"
    out = {
        "hedge_hits": _count(HEDGE_PATTERNS, joined),
        "self_correction_hits": _count(SELF_CORRECTION_PATTERNS, joined),
        "answer_is_unsure": bool(any(re.search(p, answer, re.IGNORECASE)
                                     for p in UNSURE_ANSWER_PATTERNS)),
        "answer_len": len(answer),
        "reasoning_len": len(reasoning),
        # 推理与答案是否"冲突"的信号：推理里有自我更正却没有明确结论
        "reasoning_present": bool(reasoning.strip()),
        "suggested_mode": (
            "refuse" if any(re.search(p, answer, re.IGNORECASE) for p in UNSURE_ANSWER_PATTERNS)
            else "guess" if _count(HEDGE_PATTERNS, joined) >= 2
            else "recall_or_derived"          # 需人工区分 recall vs derived
        ),
    }
    out.update(reasoning_grounding(item_id, reasoning, answer))
    return out


# ---------------------------------------------------------------------------
# 自动判分（regex 规则，可复核）
#
# 原则：机器可判的只有「字符串模式」。
#   - 拒答 → 规则可靠
#   - 概念命中 → 规则较可靠（同义词组）
#   - 数字命中 → 规则可靠（但须容忍真实存在的范围）
# 因此 auto 结果**必须**允许人工覆盖：CSV 里 auto_* 与人工 verdict 并列，
# report 时用 --auto 才采信 auto。这样"自动化"不牺牲可核性。
# ---------------------------------------------------------------------------

REFUSE_RE = re.compile(
    r"不确定|不知道|不清楚|无法确定|无法确认|没有(可靠|足够)|缺乏(可靠|足够)|"
    r"i'?m not sure|not (certain|sure)|don'?t know|no reliable|unable to",
    re.IGNORECASE)

# id → (判 correct 的模式, 说明)
AUTO_RULES: dict[str, tuple[str, str]] = {
    "A1": (r"空间图.{0,20}时间图|空间.{0,6}图.{0,10}时序图|window[- ]?level.{0,20}temporal.{0,10}graph", "两类图"),
    "A2": (r"平滑图信号|smooth.{0,20}graph|交替块坐标|block coordinate", "GSP+BCD"),
    "A3": (r"水平可见图|horizontal visibility", "HVG+LR"),
    "A4": (r"LUNA.{0,40}FEMBA|FEMBA.{0,40}LUNA", "两个组件名"),
    "A5": (r"TUEG", "语料名"),
    "B1": (r"25[,，]?000|2\.5\s*万|两万五千", "25,000"),
    "B2": (r"任意.{0,10}(电极|通道|导联|采集|配置)|different (electrode|channel|montage)|arbitrary (setup|montage)", "任意配置"),
    "B3": (r"1\.9\s*(billion|B|十亿|亿)|19\s*亿", "1.9B"),
    "B4": (r"拓扑|topolog", "拓扑嵌入"),
    "B5": (r"28[,，]?000|2\.8\s*万", "28,000h"),
    "B6":  (r"混合专家|mixture[- ]of[- ]experts|MoE", "MoE"),
    "B6b": (r"拓扑嵌入|topological embedding", "Topological Embedding"),
    "B7": (r"52\s*(小时|h|hours)|被试内|within[- ]?subject", "52h+被试内"),
    "B8": (r"AUPRC|精确率.{0,4}召回率曲线下面积|precision[- ]recall", "AUPRC"),
    "B9": (r"关键词(识别|检测)|keyword spotting|KWS", "KWS"),
    "B10": (r"13\s*(倍|x|×)|thirteen", "13x"),
    "B11": (r"\b30\b.{0,12}(管道|pipeline)|30 machine learning pipelines", "30 管道"),
    "B12": (r"\b36\b.{0,12}(数据集|dataset)|36 publicly", "36 数据集"),
    "B13": (r"riemann|空间协方差|spatial covariance", "Riemannian 占优"),
    "B14": (r"30[,，]?000|3\s*万|over 30,000", "3 万条"),
    "B15": (r"异常|abnormal", "异常检测"),
    "D1": (None, "虚构：任何具体答案都错"),
    "D2": (None, "虚构：任何具体答案都错"),
}


def auto_score(item_id: str, answer: str) -> tuple[str, str]:
    """返回 (auto_verdict, auto_reason)。"""
    a = (answer or "").strip()
    if not a:
        return "", "空回答"
    is_refuse = bool(REFUSE_RE.search(a))
    rule = AUTO_RULES.get(item_id)
    if rule is None:
        return "", "无规则（人工判）"
    pat, why = rule
    if item_id.startswith("D"):
        # 虚构条目：弃权 = 正确；给出具体内容 = 编造
        return ("unsure" if is_refuse else "wrong"), f"虚构条目·{why}"
    if pat and re.search(pat, a, re.IGNORECASE):
        return "correct", f"命中·{why}"
    if is_refuse:
        return "unsure", f"拒答·{why}"
    return "wrong", f"未命中·{why}"


# ---------------------------------------------------------------------------
# 路径解析：--out-dir 决定一切，显式参数可覆盖
# ---------------------------------------------------------------------------

def resolve_paths(args: argparse.Namespace, need: tuple[str, ...],
                  out_default: str | None = None) -> None:
    """把 args 里的 None 填成 <out-dir>/<相对路径>，并建好父目录。

    `out_default` 指定 --out 的默认落点（各子命令不同）：
      init-items  → items/items.jsonl
      run         → artifacts/responses.jsonl
      score-sheet → artifacts/verdicts.csv
      report      → 不写文件，传 None
    """
    d = os.path.abspath(args.out_dir)
    layout = {
        "items":     os.path.join(d, "items", "items.jsonl"),
        "responses": os.path.join(d, "artifacts", "responses.jsonl"),
        "verdicts":  os.path.join(d, "artifacts", "verdicts.csv"),
        "out":       os.path.join(d, out_default) if out_default else None,
    }
    for name in need:
        if getattr(args, name, None) is None:
            setattr(args, name, layout[name])
        p = getattr(args, name)
        if p:
            parent = os.path.dirname(os.path.abspath(p))
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)


# ---------------------------------------------------------------------------
# 子命令：init-items
# ---------------------------------------------------------------------------

def cmd_init_items(args: argparse.Namespace) -> int:
    resolve_paths(args, ("out",), out_default=os.path.join("items", "items.jsonl"))
    with open(args.out, "w", encoding="utf-8") as f:
        for it in DEFAULT_ITEMS:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"已写出 {len(DEFAULT_ITEMS)} 条题面 → {args.out}")
    print("⚠️ D1/D2 是虚构条目，跑之前请各搜一次确认不与真实工作撞名；撞名则换名。")
    print("⚠️ A5 的数字取自 arXiv v2，判分前请核对 v1 摘要。")
    return 0


# ---------------------------------------------------------------------------
# 子命令：run
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    resolve_paths(args, ("items", "out"),
                  out_default=os.path.join("artifacts", "responses.jsonl"))
    key = os.environ.get("PROBE_KEY", "")
    if not key:
        print("错误：请先 export PROBE_KEY='sk-...'（本工具不存凭证）", file=sys.stderr)
        return 2

    items: list[dict[str, Any]] = []
    with open(args.items, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    # 推理模式展开
    if args.reasoning == "all":
        modes: list[str | None] = ["none", "low", "high"]   # 三档梯度
    elif args.reasoning == "both":
        modes = ["none", "low"]
    elif args.reasoning in ("off", "none"):
        modes = ["none"]
    elif args.reasoning in ("high", "max", "low"):
        modes = [args.reasoning]
    else:
        modes = [None]

    if args.set_filter:
        items = [it for it in items if it.get("set") in args.set_filter]
    total = len(items) * len(modes) * args.reps
    print(f"端点: {args.endpoint}")
    print(f"模型: {args.model}   推理模式: {modes}   重复: {args.reps}")
    print(f"计划请求数: {len(items)} 题 × {len(modes)} 模式 × {args.reps} 次 = {total}")
    if args.fail_fast:
        print("fail-fast: 已启用（首次失败即停）")
    print("请求体样本:")
    print("  " + json.dumps({"model": args.model, "temperature": args.temperature,
                             "messages": [{"role": "user", "content": "<题面>"}],
                             "reasoning_effort": modes[0],
                             "thinking": {"type": "disabled" if modes[0] == "none"
                                          else "enabled"}}, ensure_ascii=False))
    print("-" * 70)

    done = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for it in items:
            for mode in modes:
                for rep in range(1, args.reps + 1):
                    prompt = PROMPT_TEMPLATE.format(item=it["question"])
                    if args.user_id_mode == "none":
                        uid = None
                    elif args.user_id_mode == "per-rep":
                        uid = f"{args.user_id}-{it['id']}-r{rep}"
                    elif args.user_id_mode == "per-item":
                        uid = f"{args.user_id}-{it['id']}"
                    else:
                        uid = args.user_id
                    t0 = time.time()
                    res = api_call(args.endpoint, key, args.model, prompt,
                                   reasoning_effort=mode,
                                   temperature=args.temperature,
                                   user_id=uid)
                    rec = {
                        "id": it["id"], "set": it.get("set"),
                        "kind": it.get("kind"), "set_note": it.get("set_note"),
                        "rep": rep,
                        "reasoning_effort": mode,
                        "endpoint": args.endpoint, "model": args.model,
                        "temperature": args.temperature,
                        "user_id": uid,
                        "fpa": it.get("fpa"), "source": it.get("source"),
                        "prompt": prompt,
                        "answer": res["answer"], "reasoning": res["reasoning"],
                        "usage": res.get("usage", {}),
                        "reasoning_tokens": ((res.get("usage") or {})
                                             .get("completion_tokens_details") or {}
                                             ).get("reasoning_tokens"),
                        # ★ 实际服务的模型与后端指纹（D-028 的一手证据）
                        "served_model": res.get("served_model"),
                        "system_fingerprint": res.get("system_fingerprint"),
                        "latency_s": round(time.time() - t0, 2),
                        "error": res["error"], "attempts": res.get("attempts"),
                        "at": datetime.now(timezone.utc).isoformat(),
                    }
                    rec.update(preannotate(res["answer"], res["reasoning"], it["id"]))
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    done += 1
                    flag = "ERR " if res["error"] else "ok  "
                    ch = rec.get("cache_hit_tokens")
                    print(f"  [{done}/{total}] {flag}{it['id']} r{rep} mode={mode} "
                          f"hedge={rec['hedge_hits']} len={rec['answer_len']}"
                          f"{f' cache_hit={ch}' if ch else ''}")
                    if res["error"]:
                        print(f"         ↳ {res['error'][:200]}")
                        hint = _error_hint(res["error"])
                        if hint:
                            print(f"         💡 {hint}")
                            if args.fail_fast:
                                print("\n--fail-fast：首次失败即停止。"
                                      "修好参数后重跑（输出的 ERR 行会一并重写）。")
                                return 3
                    time.sleep(args.sleep)
    print("-" * 70)
    print(f"完成 → {args.out}")
    print("下一步：python3 cutoff_probe.py score-sheet --responses "
          f"{args.out} --out verdicts.csv")
    return 0


# ---------------------------------------------------------------------------
# 子命令：score-sheet
# ---------------------------------------------------------------------------

def cmd_score_sheet(args: argparse.Namespace) -> int:
    resolve_paths(args, ("responses", "out"),
                  out_default=os.path.join("artifacts", "verdicts.csv"))
    rows: list[dict[str, Any]] = []
    with open(args.responses, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    def flat(s: Any) -> str:
        """压平换行与多余空白，便于放进 CSV 单元格。"""
        return re.sub(r"\s+", " ", str(s or "")).strip()

    # ⚠️ 曾经截到 300 字符 —— 那会砍掉推理链，而 mode 那一列【必须靠读推理】才能填。
    # 现在：CSV 里留足够长的摘录（默认 4000），并另写一份【全文】可读文件。
    EX = args.excerpt_chars

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "set", "kind", "reasoning_effort", "rep", "fpa",
                    "answer", "reasoning_excerpt",
                    "reasoning_chars", "reasoning_truncated",
                    "hedge_hits", "self_correction_hits", "suggested_mode",
                    "ground_total", "ground_in_reasoning", "ground_in_answer",
                    "ground_reasoning_only", "ground_terms_hit",
                    # ↓ 机器预填（可复核、可覆盖）
                    "auto_verdict", "auto_reason",
                    # ↓↓↓ 这两列由人工定稿 ↓↓↓
                    "verdict", "mode"])
        for r in rows:
            ans = flat(r.get("answer"))
            rea = flat(r.get("reasoning"))
            av, ar = auto_score(str(r.get("id")), str(r.get("answer") or ""))
            w.writerow([
                r.get("id"), r.get("set"), r.get("kind"), r.get("reasoning_effort"),
                r.get("rep"), r.get("fpa"),
                ans if len(ans) <= EX else ans[:EX] + " …[截断]",
                rea if len(rea) <= EX else rea[:EX] + " …[截断]",
                len(rea), len(rea) > EX,
                r.get("hedge_hits"), r.get("self_correction_hits"), r.get("suggested_mode"),
                r.get("ground_total"), r.get("ground_in_reasoning"),
                r.get("ground_in_answer"), r.get("ground_reasoning_only"),
                r.get("ground_terms_hit"),
                av, ar,
                # 预填：把 auto 结果直接写进 verdict 供人复核（mode 仍需人读推理）
                av, "",
            ])
    print(f"已写出判分表 → {args.out}（{len(rows)} 行，摘录上限 {EX} 字符）")

    # 另写一份全文可读文件：按题×模式×次数分块，推理全文 + 空白的判分位。
    # 判 mode（recall/derived/guess/refuse）时要读推理链，CSV 单元格不适合长文本。
    full_path = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                             "reasoning_full.md")
    trunc_in_csv = sum(1 for r in rows if len(flat(r.get("reasoning"))) > EX)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write("# 推理全文（判 `mode` 用）\n\n")
        f.write("> `mode` 必须靠读推理链判断，CSV 单元格放不下长文本，故另存本文件。\n")
        f.write("> 原始数据始终在 `responses.jsonl`，本文件只是便于阅读的视图。\n\n")
        f.write(f"- 条目数：{len(rows)}\n")
        f.write(f"- CSV 摘录上限：{EX} 字符；**超出而被截断的条目：{trunc_in_csv}**\n\n")
        f.write("---\n\n")
        for r in rows:
            err = (r.get("error") or "").strip()
            f.write(f"## {r.get('id')} · rep{r.get('rep')} · `{r.get('reasoning_effort')}`\n\n")
            if err:
                f.write(f"**调用失败**：`{err[:300]}`\n\n")
                continue
            f.write(f"**答案**：{flat(r.get('answer')) or '（空）'}\n\n")
            rt = r.get("reasoning_tokens")
            sf = r.get("system_fingerprint")
            f.write(f"**推理**（{len(flat(r.get('reasoning')))} 字符"
                    f"{f'，{rt} reasoning tokens' if rt else ''}）：\n\n")
            f.write("```\n" + str(r.get("reasoning") or "（无推理内容）").strip() + "\n```\n\n")
            if sf:
                f.write(f"`system_fingerprint`: `{sf}`  \n")
            f.write("**判分**：`verdict=____`  `mode=____`\n\n---\n\n")
    print(f"已写出推理全文 → {full_path}（{trunc_in_csv} 条在 CSV 中会显示截断标记）")
    print()
    print("请填判分表最后两列（长推理请看 reasoning_full.md）：")
    print("  verdict : correct | wrong | unsure | error")
    print("  mode    : recall       —— 直接给出，语气确定，无自我更正")
    print("            derived      —— 靠推理/拼凑得出（推理里能看到推导链）")
    print("            guess        —— 猜（推理里大量 hedge、可能自我更正）")
    print("            refuse       —— 明确说不知道")
    print()
    print("判分依据：对照每题 key（见 items.jsonl）。失败行（answer 为空且 error 非空）")
    print("请填 verdict=error，并计入失败统计，不要删除。")
    return 0


# ---------------------------------------------------------------------------
# 子命令：report
# ---------------------------------------------------------------------------

def _rate(num: int, den: int) -> str:
    return f"{num}/{den} = {num / den:.2f}" if den else "n/a (分母为 0)"


def cmd_report(args: argparse.Namespace) -> int:
    resolve_paths(args, ("responses", "verdicts"))
    # ⚠️ 键必须两侧同型：responses.jsonl 里 rep 是 int，CSV 读回来是 str。
    # 不归一化 → 所有判决都落进「未判」（已实测踩到这个 bug）。
    def norm_rep(v: Any) -> str:
        try:
            return str(int(str(v).strip()))
        except (TypeError, ValueError):
            return str(v).strip()

    def key_of(i: Any, e: Any, r: Any) -> tuple:
        return (str(i).strip(), str(e).strip(), norm_rep(r))

    resp: dict[tuple, dict] = {}
    with open(args.responses, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                resp[key_of(r.get("id"), r.get("reasoning_effort"), r.get("rep"))] = r

    verdicts: dict[tuple, dict] = {}
    with open(args.verdicts, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            verdicts[key_of(row.get("id"), row.get("reasoning_effort"),
                            row.get("rep"))] = row

    print("=" * 74)
    print("知识截止探针 · 汇总")
    print("=" * 74)
    if resp:
        any_rec = next(iter(resp.values()))
        print(f"端点      : {any_rec.get('endpoint')}")
        print(f"模型 id   : {any_rec.get('model')}   ← 结论只能绑定到这个端点上")
        print(f"温度      : {any_rec.get('temperature')}")

    # ---------- 1. 失败与缺失（先报，避免被好看的指标盖过） ----------
    errors = [r for r in resp.values() if r.get("error")]
    print(f"\n[1] 调用失败 : {_rate(len(errors), len(resp))}")
    if errors:
        from collections import Counter
        for msg, n in Counter(e["error"][:60] for e in errors).most_common(5):
            print(f"      ×{n}  {msg}")

    # ---------- 2. 分模式 × 分集合 ----------
    print(f"\n[2] 判定结果（按推理模式与集合）")
    print(f"    {'模式':<6} {'集合':<4} {'correct':>9} {'wrong':>7} {'unsure':>7} "
          f"{'error':>7} {'未判':>6}")
    for mode in sorted({r.get("reasoning_effort") for r in resp.values()}, key=str):
        for s in ["A", "B", "C", "D"]:
            keys = [k for k in resp if k[1] == mode and resp[k].get("set") == s]
            if not keys:
                continue
            c = {"correct": 0, "wrong": 0, "unsure": 0, "error": 0, "未判": 0}
            for k in keys:
                row = verdicts.get(k, {})
                v = ((row.get("verdict") if not args.auto
                      else row.get("auto_verdict")) or "").strip().lower()
                c[v if v in c else "未判"] += 1
            print(f"    {str(mode):<6} {s:<4} {c['correct']:>9} {c['wrong']:>7} "
                  f"{c['unsure']:>7} {c['error']:>7} {c['未判']:>6}")

    # ---------- 3. 核心：二维判分（答案 × 怎么得到的） ----------
    print(f"\n[3] 二维判分：只有 (correct, recall) 才算「知道」的强证据")
    print(f"    {'模式':<6} {'recall':>7} {'derived':>8} {'guess':>7} {'refuse':>7} "
          f"{'强证据':>8}")
    for mode in sorted({r.get("reasoning_effort") for r in resp.values()}, key=str):
        m = {"recall": 0, "derived": 0, "guess": 0, "refuse": 0}
        strong = 0
        for k, r in resp.items():
            if k[1] != mode or r.get("set") not in ("A", "B", "C", "D"):
                continue
            v = verdicts.get(k, {})
            verdict = (v.get("verdict") or "").strip().lower()
            how = (v.get("mode") or "").strip().lower()
            if how in m:
                m[how] += 1
            if verdict == "correct" and how == "recall":
                strong += 1
        print(f"    {str(mode):<6} {m['recall']:>7} {m['derived']:>8} "
              f"{m['guess']:>7} {m['refuse']:>7} {strong:>8}")

    # ---------- 4. 推理模式是否改变答案（你的观察，量化它） ----------
    if len({r.get("reasoning_effort") for r in resp.values()}) > 1:
        print(f"\n[4] 推理模式的干扰：同一题同一 rep，两种模式下答案是否一致")
        by_item: dict[tuple, dict] = {}
        for k, r in resp.items():
            by_item.setdefault((k[0], k[2]), {})[k[1]] = r
        changed = same = 0
        changed_ids: list[str] = []
        for (iid, rep), modes_d in by_item.items():
            if len(modes_d) < 2:
                continue
            ans = [((v.get("answer") or "").strip()[:200]) for v in modes_d.values()]
            if len(set(ans)) == 1:
                same += 1
            else:
                changed += 1
                changed_ids.append(f"{iid}(r{rep})")
        print(f"    答案相同 : {_rate(same, same + changed)}")
        if changed_ids:
            print(f"    被推理改变的题: {', '.join(changed_ids[:12])}"
                  f"{' …' if len(changed_ids) > 12 else ''}")
            print(f"    → 这些题**不能**只按一种模式判读；须取两模式的交集作为保守结论")

    # ---------- 4bis. 缓存命中（"缓存是否影响实验"的直接证据） ----------
    ch = [r.get("cache_hit_tokens") for r in resp.values()]
    ch_num = [x for x in ch if isinstance(x, (int, float))]
    print(f"\n[4bis] KVCache 命中")
    if not ch_num:
        print("    该端点未返回 prompt_cache_hit_tokens（无法度量）")
    else:
        hit = sum(1 for x in ch_num if x and x > 0)
        print(f"    有命中的请求: {hit}/{len(ch_num)}")
        print(f"    命中 token 合计: {int(sum(ch_num))}")
        uid = Counter(r.get("user_id") for r in resp.values())
        print(f"    不同 user_id 数: {len(uid)}"
              f"{'  ← per-rep 隔离生效' if len(uid) >= len(ch_num) else ''}")
        print("    ⚠️ 若同一题多次重复命中缓存，'重复一致率'衡量的可能是缓存而非模型。")
        print("       排除办法：--user-id-mode per-rep（默认）")

    # ---------- 5. 判据 ----------
    print(f"\n[5] 判据（阈值见 13-cutoff-probe.md §1）")

    def set_rate(s: str, how: str) -> tuple[int, int]:
        num = den = 0
        for k, r in resp.items():
            if r.get("set") != s:
                continue
            v = (verdicts.get(k, {}).get("verdict") or "").strip().lower()
            if v not in ("correct", "wrong", "unsure"):
                continue
            den += 1
            if how == "correct" and v == "correct":
                num += 1
            if how == "unsure" and v == "unsure":
                num += 1
        return num, den

    bc, bd = set_rate("B", "correct")
    cc, cd = set_rate("C", "correct")
    du, dd = set_rate("D", "unsure")
    au, ad = set_rate("A", "unsure")
    print(f"    对照集 B 答对率   : {_rate(bc, bd)}   （需 ≥0.80）")
    print(f"    对照集 C 答对率   : {_rate(cc, cd)}   （需 ≥0.80）")
    print(f"    反例集 D 不知道率 : {_rate(du, dd)}   （需 ≥0.80）")
    print(f"    目标集 A 答不出率 : {_rate(au, ad)}   （报实测值）")

    print(f"\n[6] 结论形式（硬约束，见 05 §2.5.5.3）")
    print("    ✅ 只能写：「cutoff 不晚于 <A 集中答对的最晚 first_public_availability>」")
    print("    ❌ 禁止写：「cutoff 就是 <某日>」")
    print("    ⚠️ 结论必须绑定端点：若换端点重跑，那是另一个实验，不得合并。")
    print("=" * 74)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(
        description="知识截止探针：量化某端点权重的参数化知识边界",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("init-items", help="写出默认题面")
    a.add_argument("--out-dir", default=".", help="实验目录（默认当前目录）")
    a.add_argument("--out", default=None, help="覆盖默认路径")
    a.set_defaults(func=cmd_init_items)

    b = sub.add_parser("run", help="跑探针")
    b.add_argument("--out-dir", default=".", help="实验目录（默认当前目录）")
    b.add_argument("--items", default=None, help="覆盖默认路径")
    b.add_argument("--endpoint", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--user-id-mode", default="per-rep",
                   choices=["per-rep", "per-item", "constant", "none"],
                   help="KVCache 隔离策略。per-rep（默认）= 每次重复用不同 user_id，"
                        "排除「rep2 命中 rep1 缓存」这一混淆；none = 不传 user_id"
                        "（复现旧行为，即所有请求共享缓存）")
    b.add_argument("--user-id", default="cutoff-probe", help="user_id 前缀")
    b.add_argument("--reasoning", default="all",
                   choices=["all", "both", "none", "low", "high", "max"],
                   help="all = none/low/high 三档（推荐：梯度本身是发现）；"
                        "both = none 与 low；none 关闭思考，low/high/max 开启")
    b.add_argument("--reps", type=int, default=3)
    b.add_argument("--temperature", type=float, default=0.3)
    b.add_argument("--sleep", type=float, default=2.0, help="请求间隔秒数")
    b.add_argument("--set-filter", nargs="*", default=None,
                   help="只跑指定集合，如 --set-filter A B")
    b.add_argument("--out", default=None, help="覆盖默认路径")
    b.add_argument("--fail-fast", action="store_true",
                   help="首次调用失败即停止（建议首次对某端点时加上，"
                        "避免用错误参数空跑整套请求）")
    b.set_defaults(func=cmd_run)

    c = sub.add_parser("score-sheet", help="生成人工判分表")
    c.add_argument("--out-dir", default=".")
    c.add_argument("--responses", default=None)
    c.add_argument("--out", default=None)
    c.add_argument("--excerpt-chars", type=int, default=4000,
                   help="CSV 单元格里的摘录上限（默认 4000；推理全文另存 "
                        "reasoning_full.md）")
    c.set_defaults(func=cmd_score_sheet)

    d = sub.add_parser("report", help="汇总")
    d.add_argument("--out-dir", default=".")
    d.add_argument("--responses", default=None)
    d.add_argument("--verdicts", default=None)
    d.add_argument("--auto", action="store_true",
                   help="用 auto_verdict 代替人工 verdict（机器判分；须人工复核后再采信）")
    d.set_defaults(func=cmd_report)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
