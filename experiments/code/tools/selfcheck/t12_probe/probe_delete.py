"""t12：删校验输入——缺 sha / 删 ref / 删 ledger / 删 roles / 缺 path / kind=tool / 删 transcript。"""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report, ctg

def edit_meta(run, fn):
    p = Path(run) / "meta.json"; m = json.loads(p.read_text(encoding="utf-8")); fn(m)
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

def case(tag, mutate):
    d, dirs, reg = fresh(tag); mutate(d, dirs)
    try:
        rep = report(reg, dirs)
    except ctg.InputError as e:
        print(f"\n### {tag}: InputError -> exit 2: {str(e)[:160]}")
        return
    print(f"\n### {tag}: VERDICT={rep.verdict} exit={rep.exit_code}")
    for r in rep.results:
        if r.id in ("A3′.3", "A3′.2", "A1", "A1.content", "A3′.5", "A5") or r.status == "fail":
            print(f"  {r.id:10} {r.status:5} {r.code:30} {r.message[:130]}")

case("del_missing_sha", lambda d, dirs: [edit_meta(r, lambda m: m["knowledge_supply"]["externalized_refs"][0].__setitem__("sha256", None)) for r in dirs])
case("del_supply_report", lambda d, dirs: [edit_meta(r, lambda m: m["knowledge_supply"].__setitem__("supply_report", [])) for r in dirs])
def m3(d, dirs):
    for r in dirs:
        edit_meta(r, lambda m: m["knowledge_supply"].__setitem__("externalized_refs",
            [x for x in m["knowledge_supply"]["externalized_refs"] if x["ref_id"] != "ref-rules"]))
        edit_meta(r, lambda m: m["knowledge_supply"].__setitem__("supply_report", []))
case("del_ref_from_externalized", m3)
def m4(d, dirs):
    m3(d, dirs)
    for r in dirs:
        p = Path(r) / "supply" / "supply_ledger.json"
        o = json.loads(p.read_text(encoding="utf-8")); o["items"] = [i for i in o["items"] if i.get("id") != "ref-rules"]
        p.write_text(json.dumps(o, ensure_ascii=False, indent=2), encoding="utf-8")
case("del_ref_and_ledger_item", m4)
case("del_roles_cwd", lambda d, dirs: [shutil.rmtree(Path(r) / "roles", ignore_errors=True) for r in dirs])
case("del_ref_path", lambda d, dirs: [edit_meta(r, lambda m: m["knowledge_supply"]["externalized_refs"][0].__setitem__("path", "rule_library/nonexistent.yaml")) for r in dirs])
case("ref_kind_tool", lambda d, dirs: [edit_meta(r, lambda m: m["knowledge_supply"]["externalized_refs"][0].__setitem__("kind", "tool")) for r in dirs])
case("del_transcript", lambda d, dirs: (Path(dirs[0]) / "transcript.jsonl").unlink())
case("del_ledger_file", lambda d, dirs: (Path(dirs[1]) / "supply" / "supply_ledger.json").unlink())
