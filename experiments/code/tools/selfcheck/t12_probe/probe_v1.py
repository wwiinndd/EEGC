"""t12：v1 登记解耦——必须真退 2、无 PASS 路径、REGISTRATION 提示。"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path("/home/argonaut/WeeklyRepo")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh

def run_cli(dirs, *extra):
    cmd = [sys.executable, str(ROOT / "tools/check_token_gates.py")]
    for d in dirs: cmd += ["--run-dir", str(d)]
    cmd += list(extra)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

# 基线 v2
d, dirs, reg = fresh("v1_base")
code, out, err = run_cli(dirs, "--registry", str(reg))
print("v2 baseline: exit", code, "| first lines:", out.splitlines()[:3])

# 把一份 meta 降为 v1（去 schema_version）
d, dirs, reg = fresh("v1_one")
p = Path(dirs[0]) / "meta.json"; m = json.loads(p.read_text(encoding="utf-8"))
m["knowledge_supply"].pop("schema_version", None); p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
code, out, err = run_cli(dirs, "--registry", str(reg))
print("\nv1 one arm: exit", code)
print("  stdout first lines:", out.splitlines()[:4])
print("  stderr:", err.strip()[:200])

# v1 + json
code, out, err = run_cli(dirs, "--registry", str(reg), "--json")
print("\nv1 json: exit", code, "| verdict in json:", json.loads(out).get("verdict") if out.strip().startswith("{") else "?")

# v1 + smoke + single run
code, out, err = run_cli([dirs[0]], "--scope", "smoke", "--registry", str(reg))
print("v1 smoke single: exit", code, "| stdout:", " / ".join(out.splitlines()[:3]))

# v1 + strict
code, out, err = run_cli(dirs, "--registry", str(reg), "--strict")
print("v1 strict: exit", code)

# v1 + batch-dir
parent = Path(dirs[0]).parent
code, out, err = run_cli([], "--batch-dir", str(parent), "--registry", str(reg))
print("v1 batch-dir: exit", code)
