"""t12：独立复跑 test_a1_content_hash_one_byte_change，并检查它是否断言『只有 A1.content FAIL』。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report, F

d, dirs, reg = fresh("a1_onebyte")
# 复现 t8 测试：把 F 的所有 COMMON_ENTRIES[0] 块的 block_sha256 改首字符（内容变、token 不变）
run = [r for r in dirs if "run-F" in str(r)][0]
p = Path(run) / "transcript.jsonl"
rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
for row in rows:
    for b in row["prompt_manifest"]["blocks"]:
        if b.get("source") == f"common:{F.COMMON_ENTRIES[0]}":
            h = b["block_sha256"]
            b["block_sha256"] = ("0" if h[0] != "0" else "1") + h[1:]
p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
rep = report(reg, dirs)
print("VERDICT:", rep.verdict, "exit:", rep.exit_code)
fails = [r for r in rep.results if r.status == "fail"]
print("FAIL count:", len(fails), "->", [(r.id, r.code) for r in fails])
print("\nall assertion statuses:")
for r in rep.results:
    print(f"  {r.id:12} {r.status:5} {r.code}")
# 测试断言的内容（t8 test）
print("\ntest asserts: A1 pass, P2 pass, no A3 fail, A1.content fail, code common_supply_content_mismatch")
print("test does NOT assert: A2/A3′/A4/A5/A6 all pass")
