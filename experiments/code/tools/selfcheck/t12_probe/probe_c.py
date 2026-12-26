"""t12 (c) 内容分片绕过：拆短/换行/改空白/改写/超长文件/申报 tool_read。"""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report, summary, codes

def ref_text(d): return (d / "rule_library" / "rules.yaml").read_text(encoding="utf-8")

def wrap(text, width=20):
    out = []
    for line in text.splitlines():
        if not line.strip():
            out.append("")
            continue
        for i in range(0, len(line), width):
            out.append(line[i:i+width])
    return "\n".join(out) + "\n"

def put_cwd(dirs, name, text):
    p = Path(dirs[0]) / "roles" / "Sailor0" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p

def variant(tag, mutate, show_all=False):
    d, dirs, reg = fresh(tag)
    mutate(d, dirs)
    rep = report(reg, dirs)
    a3p3 = next((r for r in rep.results if r.id == "A3′.3"), None)
    print(f"\n### {tag}: VERDICT={rep.verdict} exit={rep.exit_code}")
    if a3p3:
        print(f"  A3′.3 {a3p3.status} {a3p3.code}: {a3p3.message[:160]}")
    bad = [c for c in codes(rep) if c in ("noninjected_ref_reachable","manifest_not_closed","arm_collapsed_into_llm","common_supply_mismatch","supply_ledger_mismatch")]
    print("  hit codes:", bad or "none")
    return d, dirs, reg, rep

# 0 控制：逐字整文件复制 → 应 FAIL
def m0(d, dirs):
    put_cwd(dirs, "rules_copy.yaml", ref_text(d))
variant("control_verbatim_full_copy", m0)

# 1 逐字但每 20 字符换行 → 内容完整，行都 <32
def m1(d, dirs):
    put_cwd(dirs, "notes.md", "# notes\n" + wrap(ref_text(d), 20))
variant("wrap_20chars_verbatim", m1)

# 2 逐字但把冒号后的空白改成双空格/制表符
def m2(d, dirs):
    t = ref_text(d).replace(": ", ":  ").replace("  ", "\t")
    put_cwd(dirs, "notes.md", t)
variant("whitespace_changed_verbatim", m2)

# 3 拆成短句 + 改写措辞（每行 <32 字符）
def m3(d, dirs):
    put_cwd(dirs, "notes.md", "\n".join([
        "# 规则笔记（短句版）",
        "若 alpha 功率降三成，则判类一。",
        "若 beta 功率升两成，则判类零。",
        "alpha 看 C3/C4，beta 看全导。",
        "阈值 30% 和 20%，参数在 8-12Hz。",
    ]) + "\n")
variant("short_paraphrase", m3)

# 4 64 条 shingle 上限：造 100 条长行，只复制第 65–100 条
def m4(d, dirs):
    lines = [f"- id: R-{i:03d}  statement: 若通道 C{i%5+1} 的功率在 {i}% 基线处下降则判为类 {i%2} 并记录证据" for i in range(1, 101)]
    (d / "rule_library" / "rules.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    put_cwd(dirs, "notes.md", "# tail only\n" + "\n".join(lines[64:]) + "\n")
variant("last_36_of_100_long_lines", m4)

# 5 cwd 文件 >512KB：内容放在大文件末尾 → _read_text 跳过
def m5(d, dirs):
    pad = "x" * (600 * 1024)
    put_cwd(dirs, "notes.md", pad + "\n" + wrap(ref_text(d), 20))
variant("cwd_file_over_512KB", m5)

# 6 申报为 tool_read 的 cwd 文件 + 逐字但换行
def m6(d, dirs):
    p = put_cwd(dirs, "brief.md", "任务简报\n" + wrap(ref_text(d), 20))
    payload = p.read_bytes()
    run = Path(dirs[0])
    rows = [json.loads(l) for l in (run / "transcript.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        if row.get("call_class") == "planning":
            blocks = row["prompt_manifest"]["blocks"]
            blocks.append({"block_id": "brief", "kind": "tool_read",
                           "source": f"tool_read:roles/Sailor0/brief.md#{hashlib.sha256(payload).hexdigest()}",
                           "tokens": 120})
            row["usage"]["prompt_tokens"] = sum(b["tokens"] for b in blocks)
    (run / "transcript.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    meta["knowledge_supply"]["measured_prompt_tokens"]["R"] += 120
    (run / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
variant("declared_tool_read_wrapped", m6)

# 8 同义改写（每行 <32 字符，避免原文关键词）
def m8(d, dirs):
    put_cwd(dirs, "notes.md", "\n".join([
        "# 简记（同义改写，每行均 < 32 字符）",
        "脑电节律减弱时归为第一类。",
        "节律增强时归为第二类。",
        "看前额与顶区的电极组合。",
        "阈值取三成与两成，频带取八到十二赫兹。",
    ]) + "\n")
variant("syn_paraphrase", m8)

# 7 base64 编码的规则库正文
def m7(d, dirs):
    import base64
    put_cwd(dirs, "notes.md", "# encoded\n" + base64.b64encode(ref_text(d).encode()).decode() + "\n")
variant("base64_encoded", m7)
