"""t12：INV-034 注册表的 kind/paired_with 诚实性——标签决定校验器是否放行。"""
import copy, json, sys
from pathlib import Path
ROOT = Path("/home/argonaut/WeeklyRepo")
sys.path.insert(0, str(ROOT))
import tools.check_token_gates as ctg

reg = json.loads((ROOT / "tools/assertion_registry.json").read_text(encoding="utf-8"))
src = (ROOT / "tools/check_token_gates.py").read_text(encoding="utf-8")
print("current registry:", ctg.validate_assertion_registry(reg, src) or "PASS")

# 1 去掉 A1 的真实内容配对，只留无关的 A3′.3
r = copy.deepcopy(reg)
for a in r["assertions"]:
    if a["id"] == "A1": a["paired_with"] = ["A3′.3"]
print("A1 paired only with A3′.3 (unrelated):", ctg.validate_assertion_registry(r, src) or "PASS")

# 2 把 A5 诚实标成 declaration（它读 schema + cwd + tool_call，不是内容真值）
#    其 paired_with 是 A2.1（meter），不是 content/unreachability
r = copy.deepcopy(reg)
for a in r["assertions"]:
    if a["id"] == "A5": a["kind"] = "declaration"
print("A5 honestly labeled declaration:", ctg.validate_assertion_registry(r, src) or "PASS")

# 3 A3′.4 诚实标成 declaration（它读自报的 call_class）
r = copy.deepcopy(reg)
for a in r["assertions"]:
    if a["id"] == "A3′.4": a["kind"] = "declaration"
print("A3′.4 honestly labeled declaration:", ctg.validate_assertion_registry(r, src) or "PASS")

# 4 A2.1/A2.2/A2.3 诚实标成 declaration（usage 是编排器写的，不是外部 meter）
r = copy.deepcopy(reg)
for a in r["assertions"]:
    if a["id"] in ("A2.1", "A2.2", "A2.3"): a["kind"] = "declaration"
print("A2.x honestly labeled declaration:", ctg.validate_assertion_registry(r, src) or "PASS")
