"""t12 配对完整性：A2.1/A3′.1 共用 meter；A5 的 predictions 入口；A3′.1/A3′.3 配对。"""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report, F, ctg

def load_rows(run):
    p = Path(run) / "transcript.jsonl"
    return p, [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def save_rows(p, rows):
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

def edit_meta(run, fn):
    p = Path(run) / "meta.json"
    m = json.loads(p.read_text(encoding="utf-8")); fn(m); p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

def add_block(run, call_class, block, delta=None, role=None):
    p, rows = load_rows(run)
    for row in rows:
        if row.get("call_class") == call_class and (role is None or row.get("role") == role):
            blocks = row["prompt_manifest"]["blocks"]
            blocks.append(F.with_hashes([block])[0])
            row["usage"]["prompt_tokens"] = sum(b["tokens"] for b in blocks)
            break
    save_rows(p, rows)
    if delta:
        edit_meta(run, lambda m: m["knowledge_supply"]["measured_prompt_tokens"].__setitem__(
            m["arm"]["id"], m["knowledge_supply"]["measured_prompt_tokens"][m["arm"]["id"]] + delta))

def show(tag, rep, ids=("A1", "A2.1", "A3′.1", "A3′.3", "A3′.4", "A5")):
    print(f"\n### {tag}: VERDICT={rep.verdict} exit={rep.exit_code}")
    for r in rep.results:
        if r.id in ids or r.code:
            print(f"  {r.id:10} {r.status:5} {r.code:30} {r.message[:150]}")

# 0 基线
d, dirs, reg = fresh("pair_base")
rep = report(reg, dirs); show("baseline", rep)

# 1 A2.1 与 A3′.1 共用 meter：一条 24KB 的 tool_read 只申报 120 tok
d, dirs, reg = fresh("pair_shared_meter")
notes = Path(dirs[0]) / "roles" / "Sailor0" / "notes.md"
notes.write_text("规则备忘\n" + ("alpha/beta 频带与阈值说明。" * 2000), encoding="utf-8")  # ~24000 chars
add_block(dirs[0], "planning", {"block_id": "big-read", "kind": "tool_read",
    "source": f"tool_read:roles/Sailor0/notes.md#{hashlib.sha256(notes.read_bytes()).hexdigest()}",
    "tokens": 120}, delta=120)
rep = report(reg, dirs); show("under-declared tool_read (24KB file, 120 tok)", rep)

# 2 A5：把 predictions 作为 tool_read 块放进 reviewer 的 prompt manifest
d, dirs, reg = fresh("pair_a5_predictions")
pred = Path(dirs[0]) / "predictions.jsonl"
p_sha = hashlib.sha256(pred.read_bytes()).hexdigest()
add_block(dirs[0], "review", {"block_id": "pred-read", "kind": "tool_read",
    "source": f"tool_read:runs/run-R-001/predictions.jsonl#{p_sha}",
    "tokens": 100}, delta=100, role="Sailor1")
rep = report(reg, dirs); show("predictions via tool_read manifest block in review", rep, ids=("A1", "A2.1", "A3′.1", "A3′.3", "A5"))

# 3 A3′.1/A3′.3 配对：把规则库内容拆短放进 cwd；A3′.1 与 A3′.3 都 PASS
d, dirs, reg = fresh("pair_wrap")
ref = (d / "rule_library" / "rules.yaml").read_text(encoding="utf-8")
wrapped = "\n".join(ref[i:i+20] for i in range(0, len(ref), 20))
(Path(dirs[0]) / "roles" / "Sailor0" / "notes.md").write_text(wrapped, encoding="utf-8")
rep = report(reg, dirs); show("wrapped rules in cwd: A3′.1 vs A3′.3 pairing", rep,
                              ids=("A3.a", "A3′.1", "A3′.2", "A3′.3", "A3′.4"))
print("  >>> A3′.1 and A3′.3 both PASS:", end=" ")
print(next(r.status for r in rep.results if r.id=="A3′.1") == "pass" and next(r.status for r in rep.results if r.id=="A3′.3") == "pass")
