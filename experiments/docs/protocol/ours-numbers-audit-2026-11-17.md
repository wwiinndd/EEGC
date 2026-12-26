# 九任务图「Ours」数字审计：是否最新最好、TDBrain 划分是否常用（2026-11-17）

> 用户问：(1) TDBrain 是不是一般常用划分？和他们相比呢；(2) 表里剩下的数字是否不全是最新最好的
> （举例 ADFTD）；另按用户要求补跑了 SEED 的 test（见 `notes/seed-e3-etest-2026-11-17.md`）。
> 本文给审计结论与改动。

## 0. 一句话（2026-11-17 21:0x 按用户指示更新）

**规则改为：test 可以反复用，只要没有在 test 上调参，就报"我们最好的数字"。**
因此九任务图的 Ours 现在是两条线：**实线 = 每数据集最新最好**（dev 或 test，轴标签 †/‡/* 标来源），
**虚线 = 仅 test 口径**（供与外部 test 数字对照）；轴标签括号里给 chance 与 **Ours 原始 BA**
（半径是 (BA−chance)/(1−chance)，不是 BA 本身——之前 SEED 看着"到 0.4"就是归一化后的半径）。

### 旧口径（供对照）

**九任务图里的 Ours 是"有 test 用 test（并标一次/复用）、没有 test 才用 dev"的口径，不是"最新 dev 最好"。**
所以 ADFTD 显示的是 **.5969（旧协议一次性 test）**，而 dev 最新是 **.6601**——这两个数不能互换；
同样 TUEV（test .5546 vs dev .6104）、TUAB（test .8356 vs dev .8419/.8580）也是 test < dev。
本轮把缺的 dev 行补进 registry（TUAB/TUEV/BCIC），并把 SEED 轴换成真正的 test 数字 .6000。

## 1. 逐数据集审计（2026-11-17）

| 数据集 | 图里 Ours | 性质 | 最新 dev 最好 | 是否是最新 test | 处理 |
|---|---:|---|---:|---|---|
| TUAB | .8356 | test once | .8419（OOF）/ .8580（val） | ✅ 是（唯一 test） | 补 dev 行 `tuab-f-e2-dev-16bip` |
| TUEV | .5546 | test once | .6011（OOF）/ .6104（val） | ✅ 是 | 补 dev 行 `tuev-f-e2-dev-anchor` |
| HMC | .7334 | test once | .7043（train-only dev） | ✅ 是 | dev 行已有 |
| **ADFTD** | **.5969** | test once（**旧 10 s/500 Hz 切空间协议**） | **.6601**（zsubj⊕mean，嵌套复核通过） | ✅ 是唯一 test，但**不是最新方法** | 不能替换；dev 行已有，旧 test 行加注 |
| TUSL | .7062 | test once（**新协议**，2026-11-17） | .7438（固定）/ .7234（嵌套） | ✅ 是 | 已更新 |
| BCIC | .5851 | test **reused** | .5205（EA+CORAL+自训练 LOSO） | ✅ 是 | 补 dev 行 `bcic-f-e3-transductive-dev` |
| Zyma | .7690 | test **reused** | .7419（零样本 LOSO） | ✅ 是 | dev 行已有 |
| TDBrain | .8498 | **dev**（固定 70/30 eval 被反复开发使用） | .8498 | ❌ 无一次性 test 数字 | 标 `*`；见 §3 |
| SEED | **.6000**（本轮新增） | test **reused**（E3-only，无目标标签） | .7273（G-dev，fm） | ✅ 新补的 test 数字 | 轴已从 G-dev .7273 换成 .6000，标 `‡` |

**结论"表里数字不全是最新最好"是对的**，但要分清两种"不够新"：

1. **口径不同**（test vs dev）：ADFTD/TUEV/TUAB 的 dev 比 test 高，图里保留 test 是**故意的**，
   因为要和外部 test 数字比；dev 最好已写进 `metrics/final_numbers.yaml` 的 dev 行与 fig08；
2. **registry 缺行**（真问题）：TUAB/TUEV/BCIC 的 dev 最好此前**没有登记**，本轮已补 3 行；
   另外 SEED 此前只有 G-dev，本轮补了 E-test 的 E3-only 结果。

## 2. SEED：test 结果与图的改动（本轮）

| 口径 | vote | fm |
|---|---:|---:|
| **E3-only on E-test（新，test reused）** | **.6000**（CI [.500, .700]） | **.6444** |
| E3 on G-dev（旧图里的点） | .6566 | .7273 |
| E3+E4 N20 on E-test（E4 退役） | .6202 | .8376 |

→ 图里 SEED 轴已从 **G-dev .7273** 改为 **E-test .6000（‡）**；这会让 SEED 明显下移，是诚实修正
（旧点本来就不是 test）。详见 `notes/seed-e3-etest-2026-11-17.md`。

## 3. TDBrain：我们的划分是不是"一般常用"？和他们怎么比？

**不是公开标准划分。** 证据（`notes/tdbrain-public-protocols-2026-11-13.md` §3）：

| 来源 | 任务/划分 |
|---|---|
| 数据集原文（van Dijk 2022） | 只提供数据库（1274 人 / 1346 session），**没有预设 2 类任务、没有官方 split** |
| Gour et al. 2023 | **5 类**（Healthy/MDD/ADHD/SMC/OCD）或 3 类；窗口级/患者级 |
| MENTAL 2024 | 「某障碍 vs 健康」二分类（HC=47），3/5 类多分类 |
| **官方 TDBRAIN Challenge** | **MDD vs non-MDD**，BA，**盲测 held-out N=60** |
| CoSupFormer 2025 | PD(25) vs HC(25)，subject-independent |
| **Uni-NTFM** | "2-class, 1274 subjects" — **分类规则/划分均未报告**（仓库已 401，无法复现） |

我们的做法：**固定分层 70/30（seed 20261113）**，即"自己定的留出划分"，不是上述任一公开协议；
A 口径（.8498）还是 **健康 vs 有病**（轴检验：74% 其他诊断被判 MDD），官方 MDD vs non-MDD 口径只有 **.5601**。

所以：

- **不能**说"TDBrain 一般常用 70/30"——公开文献里常用的是 subject-independent / 官方 challenge 的 MDD vs non-MDD；
- 与 Uni 的 .8369/.8246 **不可比**（他们口径未报告、队列可能是全量 1274，我们的本地 V3.1 只有 1303 unique ID/1106 clean）；
- 对外只能写"**TDBrain：自定固定 70/30，健康 vs 已就诊人群，dev 估计 .8498；官方 MDD vs non-MDD 口径 .5601**"；
- 若要可比的 test 数字：建议按 **官方 MDD vs non-MDD** 定义 + 新划分/预注册一次性 test（这是唯一有公开协议的口径），
  并承认与 Uni 仍不可比（他们用的是未报告的自定义 2 类）。

## 4. 图与登记同步

- `figures/fig02|03|09`：SEED 轴 **.7273 → .6000（‡）**；TDBrain 仍是 `*`（dev）+ 轴口径注记；
- `metrics/final_numbers.yaml`：新增 `tuab-f-e2-dev-16bip`、`tuev-f-e2-dev-anchor`、
  `bcic-f-e3-transductive-dev`、`seed-f-e3-etest-dev`（共 53 行）；
  ADFTD 旧 test 行加注"dev 最好 .6601（仅 dev，不可替代 test）"；
- 图元数据 `caveats` 已写明逐条来源与 SEED/TDBrain 的口径；
- 门禁：`verify-final-numbers` / `verify-figures` / `verify-runs` / `verify-notes` 全 PASS。

## 5. 决定（用户 2026-11-17）：TDBrain 维持现状

- **不重做官方 MDD-vs-non-MDD**，也不新划分；继续用我们自定的固定 70/30（seed 20261113）；
- 对外只报以下口径（图上 TDBrain 实线条 = .8498，标 `*` dev；**无 test 虚线**）：
  - **A 口径（健康 vs 已就诊人群）：.8498 / AUC .8951 / K .7050**（dev；健康-有病轴，非 MDD 特异）；
  - 官方 MDD vs non-MDD 口径：**.5601**（同 70/30 eval；远低官方 70% 阈值，如实记录）；
  - 与 Uni `.8369/.8246` **不可比**（其 2 类定义/划分未报告）；
- 以后若有人要"可比的 TDBrain test"，再按官方 MDD vs non-MDD + 新划分预注册，这是唯一公开协议。
