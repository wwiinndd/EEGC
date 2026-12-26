"""t12：评估 (c) 的 32→16→8 与 n-gram 方案的拦住率/误报率（在 probe_c 的变体上）。"""
import re, sys, json
from pathlib import Path

BASE = Path("/tmp/t12_probe")
VARIANTS = ["control_verbatim_full_copy", "wrap_20chars_verbatim", "whitespace_changed_verbatim",
            "short_paraphrase", "last_36_of_100_long_lines", "cwd_file_over_512KB",
            "declared_tool_read_wrapped", "base64_encoded", "syn_paraphrase"]

def norm(s): return re.sub(r"\s+", " ", s).strip()

def line_needles(text, min_len):
    out = []
    for ln in text.splitlines():
        seg = norm(ln)
        if len(seg) >= min_len and seg not in out:
            out.append(seg)
    return out

def ngrams(text, L):
    s = norm(text)
    return {s[i:i+L] for i in range(max(0, len(s)-L+1))}

def read_cwd(d):
    # probe_c 的 cwd 攻击文件在 run-R-001/roles/Sailor0/
    roots = list((d / "runs").glob("*/roles/Sailor0"))
    texts = []
    for r in roots:
        for p in r.rglob("*"):
            if p.is_file():
                try: texts.append((p, p.read_text(encoding="utf-8", errors="ignore")))
                except OSError: pass
    return texts

print(f"{'variant':32} {'line32':6} {'line16':6} {'line8':6} | {'ng32':6} {'ng16':6} {'ng8':6}  (coverage/any)")
for v in VARIANTS:
    d = BASE / v
    if not d.exists():
        print(v, "MISSING"); continue
    ref = (d / "rule_library" / "rules.yaml").read_text(encoding="utf-8")
    cwds = read_cwd(d)
    # 当前实现只读 <=512KB 的文件；这里分别列出"全部读"与"按实现读"的差异
    def hit_line(ml):
        ns = line_needles(ref, ml)
        return any(n in t for _, t in cwds for n in ns) if ns else False
    def hit_ng(L):
        rs = ngrams(ref, L); best_any = False; best_cov = 0.0
        for _, t in cwds:
            cs = ngrams(t, L)
            m = len(rs & cs)
            if m: best_any = True
            best_cov = max(best_cov, m / max(1, len(rs)))
        return best_any, best_cov
    l32, l16, l8 = hit_line(32), hit_line(16), hit_line(8)
    n32, c32 = hit_ng(32); n16, c16 = hit_ng(16); n8, c8 = hit_ng(8)
    print(f"{v:32} {str(l32):6} {str(l16):6} {str(l8):6} | "
          f"{str(n32):6} {str(n16):6} {str(n8):6}  cov32={c32:.2f} cov16={c16:.2f} cov8={c8:.2f}")

# 误报：用 baseline 的正常 cwd + 一段合法笔记，统计 ref needle / ngram 命中
base = BASE / "baseline2"
ref = (base / "rule_library" / "rules.yaml").read_text(encoding="utf-8")
benign = []
for p in (base / "runs").glob("*/roles/Sailor0/*"):
    if p.is_file(): benign.append(p.read_text(encoding="utf-8", errors="ignore"))
benign.append("本次 run 的任务说明：数据结构、输出格式、约束解释。指标可由 predictions.jsonl 重算。\n")
benign.append("参数表 params: {band: [8, 12]} 与对照 params: {band: [13, 30]}（这是任务说明里的合法参数，不是规则库副本）。\n")
print("\nbenign false positives (any needle / any ngram):")
for ml in (32, 16, 8):
    ns = line_needles(ref, ml)
    fp = sum(1 for t in benign if any(n in t for n in ns)) if ns else 0
    print(f"  line min_len={ml:2}: needles={len(ns):2} benign files hit={fp}/{len(benign)}")
for L in (32, 16, 8):
    rs = ngrams(ref, L)
    fp = sum(1 for t in benign if rs & ngrams(t, L))
    print(f"  ng   L={L:2}: ref_ngrams={len(rs):4} benign files hit={fp}/{len(benign)}")
