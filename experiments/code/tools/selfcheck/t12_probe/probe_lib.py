"""t12 探针公共库：用 tests/_factory.py 造合法三臂 batch，再逐项变异。"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve()
while not (ROOT / "tools" / "check_token_gates.py").exists():
    if ROOT.parent == ROOT: raise RuntimeError("repo root not found")
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import _factory as F  # noqa: E402
import tools.check_token_gates as ctg  # noqa: E402

BASE = Path("/tmp/t12_probe")
def fresh(name="base"):
    d = BASE / name
    if d.exists(): shutil.rmtree(d)
    dirs = F.build_batch(d)
    reg = F.write_registry(d, allowed=False)
    return d, dirs, reg

def stamp_blocks(dirs):
    """给 factory 生成的块补 block_sha256（t8 的 A1 内容配对要求；缺失即 SCHEMA.calls FAIL）。"""
    for run in dirs:
        t = Path(run) / "transcript.jsonl"
        if not t.exists():
            continue
        rows = [json.loads(l) for l in t.read_text(encoding="utf-8").splitlines() if l.strip()]
        changed = False
        for row in rows:
            for b in (row.get("prompt_manifest") or {}).get("blocks", []):
                if "block_sha256" not in b:
                    b["block_sha256"] = F.sha(f"{b.get('source','')}|{b.get('tokens',0)}")
                    changed = True
        if changed:
            t.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

def report(reg, dirs, scope="auto"):
    stamp_blocks(dirs)
    return ctg.run_checks([Path(p) for p in dirs], scope, Path(reg))

def status(rep):
    return {r.id: (r.status, r.code) for r in rep.results}

def codes(rep):
    return [r.code for r in rep.results if r.code]

def summary(rep):
    print("VERDICT:", rep.verdict, "exit:", rep.exit_code)
    for r in rep.results:
        if r.status != "pass" or r.id in ("A1", "A1.ledger", "A3", "A3.na", "A3′.1", "A3′.2", "A3′.3", "A3′.4", "P2", "A5"):
            print(f"  {r.id:10} {r.status:5} {r.code:32} {r.message[:130]}")
