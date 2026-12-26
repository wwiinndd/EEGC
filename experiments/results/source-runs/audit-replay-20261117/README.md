# audit-replay-20261117 — 逐 trial 预测的派生回放证据层

> **定位**：这是**事后确定性回放的证据层**，`derived: true`。它**不是** `05-data-leakage.md L21` 的原件：
> 没有 `meta.json` / `splits.json` / `split_digest`，也没有 `frozen_at < 首行预测` 的时间链——
> 事后补写不可能诚实满足 `INV-031`。它只证明一件事：**登记的数字可以由逐 trial 预测重算**。
>
> 审计说明与判定：[`notes/predictions-gap-audit-2026-11-17.md`](../../notes/predictions-gap-audit-2026-11-17.md)。
> 门禁：`make verify-predictions`（缺证据层 = FAIL）。

## 为什么会有这个目录

2026-11-12 起的 benchmark 形态 run 只落聚合 JSON（`<dataset>_test.json`），没有逐 trial 预测，
违反 `12-metrics.md` §0 纪律 1 / `INV-032`。2026-11-17 的处理：把「运行即落盘」加到脚本
（`tools/pred_io.py`），再用**同一脚本 + 同一输入缓存**重放到这里，并逐字段比对聚合。

## 产出结构

```
<dataset>/
  <dataset>_test.json         回放产出的结果 JSON（应与登记版逐位一致）
  aggregate_diff.json         与登记 JSON 的逐字段比对（verdict = identical / differs）
  predictions/
    manifest.json             每个 arm 的脚本/输入 sha256、字段定义、confidence 语义
    <arm>/predictions.jsonl   每 trial 一行（02-core-contract §3.5 十字段；fold 恒 1）
    <arm>/probabilities.npz   prob(n×K) + y_true/y_pred/trial_id（AUC/校准可重算）
```

原 run 目录里有 `audit_replay.json` 指针（`derived: true` + manifest sha256），门禁会校验该指针。

> **入库范围**：`predictions.jsonl`（33 MB）+ `manifest.json` + `aggregate_diff.json` + 回放 JSON 入 git；
> `probabilities.npz`（3.9 MB）被 `.gitignore` 的 `*.npz` 排除，**不入库**——需要 AUC/校准重算时按下面的命令
> 重生成即可，manifest 里留有它的 sha256。

## 覆盖

| 目录 | 原 run | 脚本 | arm（行数） |
|---|---|---|---|
| `zyma` | `exp172-zyma-test-oneshot-20261114` | `tools/zyma_test_oneshot.py` | `train00-25`（290）/ `train00-30`（290） |
| `tuev` | `exp173-tuev-test-oneshot-20261114` | `tools/tuev_test_oneshot.py` | `primary`（28,305）/ `secondary`（28,305） |
| `hmc` | `exp174-hmc-test-oneshot-20261114` | `tools/hmc_test_oneshot.py` | `primary-eeg180` / `secondary-all184`（各 23,871） |
| `tuab` | `exp175-tuab-test-oneshot-20261114` | `tools/tuab_test_oneshot.py` | `recording`（276）/ `window`（36,945） |
| `bcic` | `exp176-bcic2a-test-oneshot-20261114` | `tools/bcic2a_test_oneshot.py` | `primary_noEA` / `EA_transductive`（各 1,152） |
| `bcic_transductive` | `exp193-bcic2a-test-transductive-v1fix-20261114` | `tools/bcic2a_test_transductive.py` | `primary_coral_self_train` / `secondary_ea_tan_lda`（各 1,152） |
| `zyma_calib` | `exp197-zyma-test-calib-20261114` | `tools/zyma_test_calib.py` | `primary_subj_center` / `secondary_subj_z`（各 290） |

## 复算示例

```bash
# 逐字段比对（逐位；浮点用 --tol 1e-12）
.venv/bin/python tools/audit_replay_compare.py \
  --original runs/exp175-tuab-test-oneshot-20261114/tuab_test.json \
  --replay   runs/audit-replay-20261117/tuab/tuab_test.json --tol 1e-12

# 聚类 bootstrap CI（整组抽分组键，12-metrics §3）
.venv/bin/python tools/audit_ci_recluster.py --pred runs/audit-replay-20261117/tuab/predictions/recording
```

## 纪律

- **禁止**把这里的 JSON 当"新结果"覆盖 `runs/exp1xx/` 的登记数字；不一致是**发现**，不是结果。
- **禁止**在本目录写任何 test 侧选择/调参；它只用于核对与重算。
- 重跑**不消耗**一次性 test 预算（不产生新决定），见 `24-pipeline-walkthrough.md` §10.1。
