"""t12：τ_A3 / τ_closure 硬上界——调大越过上界必须 FAIL。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report

def set_tol(run, key, value):
    p = Path(run) / "meta.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["knowledge_supply"]["tolerance"][key] = value
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

def run_case(tag, key, value):
    d, dirs, reg = fresh(tag)
    for r in dirs:
        set_tol(r, key, value)
    rep = report(reg, dirs)
    hits = [(r.id, r.status, r.code) for r in rep.results if r.code == "tolerance_above_cap" or r.status == "fail"]
    print(f"{tag:28} {key}={value:<5} VERDICT={rep.verdict:5} exit={rep.exit_code}  hits={hits[:4]}")
    return rep

print("baseline (a3=2, closure=8):")
d, dirs, reg = fresh("tau_base"); rep = report(reg, dirs)
print("  VERDICT", rep.verdict, "exit", rep.exit_code)
for key, vals in [("a3_tokens", [2, 3, 65, 5000]), ("closure_tokens", [8, 9, 33, 500])]:
    for v in vals:
        run_case(f"tau_{key}_{v}", key, v)
