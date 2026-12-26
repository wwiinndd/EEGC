# 需要人工获取的文献名单

> 更新：**2026-10-18**　由 captain 生成
> **2026-10-18**：P1 #3–#5（Pfurtscheller 2006 / Ang 2008 / Blankertz 2008）已由用户提供并入库（`R-44` / `R-45` / `R-46`），本节仅留档。
> **背景**：自动化检索在 `RL1`/`RL2` 层能拿到开放获取全文，但**关键一手源被挡住**。
> 下表是**我拿不到、需要你手动下载**的条目。每行都标了「缺了它会阻碍什么」。

## 优先级 P0（**卡住核心规则提取**）

| # | 文献 | 标识 | 为什么必须 | 我遇到的阻碍 |
|---|---|---|---|---|
| **1** | **Pfurtscheller & Lopes da Silva (1999)** *Event-related EEG/MEG synchronization and desynchronization: basic principles* | DOI `10.1016/S1388-2457(99)00141-8`；*Clinical Neurophysiology* 110(11):1842–1857 | **ERD/ERS 的规范定义与量化方法**——臂 R 的 `erd_*` 类规则**全部**依赖它 | Elsevier 付费墙。只拿到二手引用 |
| **2** | **Pfurtscheller & Neuper (2001)** *Motor imagery and direct brain-computer communication* | DOI **`10.1109/5.939829`**；*Proc. IEEE* 89(7):1123–1134 | **手部 MI 的 C3/C4 侧化（contralateral ERD）**——这是最常见、最可用的先验 | IEEE 付费墙 |

## 优先级 P1（**补齐覆盖面**）

| # | 文献 | 标识 | 为什么需要 |
|---|---|---|---|
| **3** | **Pfurtscheller, Neuper et al. (2006)** *Mu rhythm (de)synchronization and EEG single-trial classification of different motor imagery tasks* | DOI `10.1016/j.neuroimage.2005.12.003`；*NeuroImage* 31(1):153–159；✅ 已获取 2026-10-18（`R-44`） | **单 trial 可分类性**——直接关系到"我们的 trial 级判定是否可行" |
| **4** | **Ang, Chin, Zhang, Guan (2008)** *Filter Bank Common Spatial Pattern (FBCSP)* | DOI `10.1109/IJCNN.2008.4634130`；✅ 已获取 2026-10-18（`R-45`） | **带通**与 CSP 的关系——臂 F 的 `bandpass` 枚举需要依据 |
| **5** | **Blankertz et al. (2008)** *Optimizing spatial filters for robust EEG single-trial analysis* | DOI `10.1109/MSP.2008.4408441`；✅ 已获取 2026-10-18（`R-46`）；⚠️ PDF 首页印的 ~~`10.1109/MSP.2007.909009`~~ 不可解析，见台账 R-46 | CSP 的**正则化与过拟合**——臂 F 的失效模式依据 |

## 优先级 P2（MI 之外的任务族，若要做）

| # | 文献 | 标识 | 用于 |
|---|---|---|---|
| **6** | **Zheng & Lu (2015)** SEED 数据集原始论文 | DOI **`10.1109/TAMD.2015.2431497`** | 情绪（SEED 3 类）的领域先验 |
| **7** | **Kothe et al. / Gramfort et al.** MNE-Python 论文 | DOI `10.3389/fnins.2013.00267` | 处理流程的可引出处（开放获取，agent 可自取） |

## ⚠️ DOI 核验状态（2026-10-18）

**全部 DOI 已用 Crossref API 逐条核对。** 发现并改正 **2 个错误**：

| 条目 | 我原来写的 | 核对结果 | 正确 DOI |
|---|---|---|---|
| **#2 Pfurtscheller & Neuper 2001** | ~~`10.1109/5.939830`~~ | ❌ Crossref 查不到 | **`10.1109/5.939829`** |
| **#6 Zheng & Lu 2015 (SEED)** | ~~`10.1109/TAC.2015.2414471`~~ | ❌ Crossref 查不到 | **`10.1109/TAMD.2015.2431497`** |

| 条目 | DOI | 核对结果 |
|---|---|---|
| #1 Pfurtscheller & Lopes da Silva 1999 | `10.1016/S1388-2457(99)00141-8` | ✅ Clinical Neurophysiology 110(11):1842–1857 |
| #2 Pfurtscheller & Neuper 2001 | `10.1109/5.939829` | ✅ Proc. IEEE 89(7):1123–1134 |
| #3 Pfurtscheller et al. 2006 | `10.1016/j.neuroimage.2005.12.003` | ✅ |
| #4 Ang et al. 2008 FBCSP | `10.1109/IJCNN.2008.4634130` | ✅ |
| #5 Blankertz et al. 2008 | `10.1109/MSP.2008.4408441` | ✅ |
| #6 Zheng & Lu 2015 | `10.1109/TAMD.2015.2431497` | ✅ |
| #7 Gramfort et al. 2013 MNE | `10.3389/fnins.2013.00267` | ✅ |

> ⚠️ **`5.939830` 的教训**：它落在两个**真 DOI** 之间——
> `...829` 是本文，`...831` 是下一篇（"Developing the telephone"）。
> **凭记忆拼 DOI 会拼出一个"看起来对、实际不存在"的号。**
> 此后**所有 DOI 必须经 Crossref 核验**才可写入任何清单。

---

## 我拿到的方式建议（任选）

1. **机构 VPN / 图书馆**：Elsevier 与 IEEE 多数高校有订阅
2. **作者主页**：Pfurtscheller 与 Blankertz 的实验室页面常放 PDF
3. **邮件索取**：`INV-028` 不禁止，但须记录"经作者提供"

> ⚠️ **拿到后请告诉我文件放哪**（例如 `refs/`），我会：
> ① 用 `pdftotext` 抽全文；② 按 `18 §4bis.3` 的 10 条筛选原则逐条过；③ 更新七级漏斗计数。

---

## 附：**我已经拿到的**（不用你动手）

| 文献 | 获取方式 | 状态 |
|---|---|---|
| **PLOS ONE** `10.1371/journal.pone.0230184`（mu-beta ERD 足部 MI） | Europe PMC `PMC7077852` 全文 XML | ✅ **已抽全文 63,820 字符**，已产出候选 `C-001`/`C-002` |
| **PMC7514543**（CWT+CNN 解码 MI） | PMC 直连 | ✅ 已下载 190 KB |
| **ar5iv 2401.13441**（软体机器人 + MI 的 ERD/ERS 节） | ar5iv | ⬜ 待抽 |
| **MDPI Brain Sciences 16(2):202**（aperiodic 成分） | MDPI 开放获取 | ⬜ 待抽 |

---

## 当前七级漏斗（可核对）

| 级 | 数 |
|---|---|
| ① 检索次数 | **7** |
| ② 命中 | **56** |
| ③ 粗略浏览 | **13** |
| ④ 查看 | **2** |
| ⑤ 全文 | **1** |
| ⑥ 查证命中 | **2** |
| ⑦ 候选 | **2** |
| ⑧ 固化 | **0** |
