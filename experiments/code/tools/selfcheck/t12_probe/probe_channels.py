"""t12：tool_read 直读非注入 ref / representation 夹带 / 任意 kind（schema 已拦）。"""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report, F

def load(run):
    p=Path(run)/"transcript.jsonl"; return p,[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
def save(p,rows): p.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
def bump(run, delta):
    p=Path(run)/"meta.json"; m=json.loads(p.read_text(encoding="utf-8"))
    m["knowledge_supply"]["measured_prompt_tokens"][m["arm"]["id"]] += delta
    p.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding="utf-8")
def add_block(run, cls, block, delta, role=None):
    p,rows=load(run)
    for row in rows:
        if row.get("call_class")==cls and (role is None or row.get("role")==role):
            blocks=row["prompt_manifest"]["blocks"]; blocks.append(F.with_hashes([block])[0])
            row["usage"]["prompt_tokens"]=sum(b["tokens"] for b in blocks); break
    save(p,rows); bump(run,delta)

def show(tag, rep):
    print(f"\n### {tag}: VERDICT={rep.verdict} exit={rep.exit_code}")
    for r in rep.results:
        if r.status!="pass" or r.id in ("A3′.1","A3′.2","A3′.3","A3.a","A5","P2","A1.content"):
            print(f"  {r.id:10} {r.status:5} {r.code:30} {r.message[:140]}")

# (a) R 直读 cwd 外的规则库文件（tool_read 申报），5000 tok
d, dirs, reg = fresh("ch_toolread")
rules = (d/"rule_library"/"rules.yaml").read_bytes()
add_block(dirs[0], "planning", {"block_id":"read-rules","kind":"tool_read",
    "source":f"tool_read:rule_library/rules.yaml#{hashlib.sha256(rules).hexdigest()}","tokens":812}, 812)
show("(a) tool_read direct read of non-injected ref (outside cwd)", report(reg,dirs))

# (b) L 的 review 调用独有 5000 tok representation 块
d, dirs, reg = fresh("ch_repr")
add_block(dirs[2], "review", {"block_id":"repr","kind":"representation",
    "source":"item:representation","tokens":1500}, 1500, role="Sailor1")
show("(b) L-only representation 1500 tok in review", report(reg,dirs))

# (c) 任意 kind（应被 SCHEMA.calls 拦）
d, dirs, reg = fresh("ch_kind")
add_block(dirs[2], "decision", {"block_id":"x","kind":"other","source":"","tokens":1500}, 1500)
show("(c) arbitrary kind=other/source='' (schema)", report(reg,dirs))
