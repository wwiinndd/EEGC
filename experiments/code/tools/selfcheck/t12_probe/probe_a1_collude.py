"""t12：三臂一致申报错误 block_sha256（共谋）→ A1.content 不应失败（界定其强度）。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import fresh, report, F

d, dirs, reg = fresh("a1_collude")
wrong = F.sha("polluted-common-content-v2")  # 三臂一致的错误哈希；真实渲染可被污染
for run in dirs:
    p = Path(run) / "transcript.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        for b in row["prompt_manifest"]["blocks"]:
            if str(b.get("source", "")).startswith("common:"):
                b["block_sha256"] = wrong
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
rep = report(reg, dirs)
print("VERDICT:", rep.verdict, "exit:", rep.exit_code)
for r in rep.results:
    if r.id.startswith("A1") or r.status != "pass":
        print(f"  {r.id:12} {r.status:5} {r.code} {r.message[:120]}")
print("\n结论：三臂一致申报同一错误哈希时 A1.content 不失败；它只能发现单臂偏离。")
