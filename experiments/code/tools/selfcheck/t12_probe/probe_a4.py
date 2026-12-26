"""t12：A4.3/A4.4 配对——示范包只校验 source_trial_ids 的 fold 与抽样重放，
不校验实际示范数据行；把测试折内容塞进数据行仍 PASS。"""
import json, random, sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_lib import F, report

d = Path("/tmp/t12_probe/a4_pair")
import shutil; shutil.rmtree(d, ignore_errors=True)
runs = F.build_batch(d, scope="fewshot_RF", arms=("R", "F"), n_shot=2)
reg = F.write_registry(d, allowed=False)
splits = json.loads((Path(runs[0]) / "splits.json").read_text(encoding="utf-8"))
seed = 12345
groups = []
for cls in (0, 1):
    cands = sorted(t["trial_id"] for t in splits["trials"]
                   if t["subject_id"] == "sub-01" and t["fold"] == 0
                   and int(t["trial_id"].rsplit("t", 1)[1]) % 2 == cls)
    sid = f"sub-01|{cls}"
    picked = sorted(F._fy(random.Random(seed ^ (zlib.crc32(sid.encode()) & 0xFFFFFFFF)), cands, 2))
    groups.append({"subject_id": "sub-01", "class": cls, "candidates": cands, "picked": picked})
header = {"schema": "demo_pack/v1", "n_shot": 2, "rule": "demo_pack/v1", "seed": seed,
          "excluded_folds": [1], "visible_to_arms": ["F"],
          "source_trial_ids": sorted({t for g in groups for t in g["picked"]}),
          "per_subject_per_class": "2", "groups": groups}
pack = Path(runs[1]) / "supply" / "demo_pack.jsonl"
pack.parent.mkdir(parents=True, exist_ok=True)
# 头行（训练折），随后塞一条**测试折** trial 的数据行——schema 明说"其余行不约束"
test_trial = next(t for t in splits["trials"] if t["fold"] == 1)
pack.write_text(json.dumps(header, ensure_ascii=False) + "\n" +
                json.dumps({"trial_id": test_trial["trial_id"], "fold": 1,
                            "features": {"leaked": "test-fold content"}}, ensure_ascii=False) + "\n",
                encoding="utf-8")
meta = json.loads((Path(runs[1]) / "meta.json").read_text(encoding="utf-8"))
meta["condition"]["demo_pack"] = {"path": "supply/demo_pack.jsonl", "sha256": F.sha(pack.read_bytes())}
(Path(runs[1]) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
rep = report(reg, runs)
print("VERDICT:", rep.verdict, "exit:", rep.exit_code)
for r in rep.results:
    if r.id.startswith("A4") or r.status != "pass":
        print(f"  {r.id:8} {r.status:5} {r.code:30} {r.message[:150]}")
print("\n测试折 trial 被塞进 demo_pack 数据行:", test_trial["trial_id"], "fold=1")
print("A4.3 只看头行 source_trial_ids 的 fold；A4.4 只重放 groups；数据行未被任何断言读取。")
