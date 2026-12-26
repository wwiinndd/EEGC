# 先验知识检索 · 统计报告

> **本文件由 `rules/sources/funnel.py` 自动生成，请勿手改。**
> 复跑：`python3 rules/sources/funnel.py`
>
> 所有数字的来源：`queries.jsonl` / `links.jsonl` / `screening_log.jsonl` / `candidates.jsonl`

## 1. 七级漏斗

| 级 | 数 | 转化 |
|---|---|---|
| ① 检索次数 | **7** | 平均每次命中 8.0 条 |
| ② 命中 | **56** | — |
| ③ 粗略浏览 | **15** | 26.8% |
| ④ 查看 | **3** | 20.0% |
| ⑤ 取得全文 | **3** | 100.0% |
| ⑥ 查证命中 | **3** | 100.0% |
| ⑦ 候选 | **7** | 产出 2.3 条/源 |
| ⑧ 固化 | **6** | 85.7% |

## 2. 链接级统计（看到 → 打开 → 取到字节）

| 指标 | 数 | 比率 |
|---|---|---|
| 去重后实际看到的链接 | **27** | — |
| 实际打开过 | **6** | 打开率 22.2% |
| 成功取到字节 | **4** | 取到率 14.8% |

返回结果含跨查询重复共 56 条 → 去重后 27 条（去重率 48.2%）

### 按域名分布

| 域名 | 条数 |
|---|---|
| `pmc.ncbi.nlm.nih.gov` | 3 |
| `theses.hal.science` | 3 |
| `journals.plos.org` | 2 |
| `local` | 2 |
| `onlinelibrary.wiley.com` | 1 |
| `pdfs.semanticscholar.org` | 1 |
| `acikbilim.yok.gov.tr` | 1 |
| `tandfonline.com` | 1 |
| `sciencedirect.com` | 1 |
| `repositorium.meduniwien.ac.at` | 1 |
| `pubmed.ncbi.nlm.nih.gov` | 1 |
| `infoscience.epfl.ch` | 1 |
| `rcseng.ovidds.com` | 1 |
| `ece.uprm.edu` | 1 |
| `ora.ox.ac.uk` | 1 |
| `hull-repository.worktribe.com` | 1 |
| `mdpi.com` | 1 |
| `proquest.com` | 1 |
| `repository.tudelft.nl` | 1 |
| `ar5iv.labs.arxiv.org` | 1 |
| `www.ebi.ac.uk` | 1 |

## 3. 筛选结果分类

| 分类 | 数 | 占比 |
|---|---|---|
| **无关数据（噪音）** | **7** | **46.7%** |
| 相关但暂缓 | 4 | 26.7% |
| 需人工获取（付费墙） | 1 | 6.7% |
| 提取成功 | 3 | 20.0% |

## 4. 关键比率

| 比率 | 值 | 含义 |
|---|---|---|
| 噪音率 | **46.7%** | 检索质量（越低越好） |
| 有效命中率 | 53.3% | 与噪音率互补 |
| 全文获取率 | 20.0% | **可及性瓶颈** |
| 入库率 | **40.0%** | 转成可用先验的比例 |
| 链接打开率 | 22.2% | 筛选效率 |
| 链接取到率 | 14.8% | 可及性瓶颈（更细） |

## 5. 候选与裁决

- 候选 **7** 条 → 入库 **6**（其中条件入库 **1**）／ 拒绝 **1**

### 拒绝理由分布

| 代码 | 数 |
|---|---|
| `out_of_scope` | 7 |
| `insufficient_grade` | 5 |

## 6. 文件位置

| 文件 | 内容 |
|---|---|
| `rules/sources/queries.jsonl` | 每次检索的逐字记录 |
| `rules/sources/links.jsonl` | **链接级**记录（看到/打开/取到） |
| `rules/sources/screening_log.jsonl` | 逐条筛选（四类 decision） |
| `rules/sources/candidates.jsonl` | 候选规则 + 裁决 |
| `rules/sources/funnel.json` | 机器可读的汇总 |
| `rules/K0-rules.yaml` | **K0 规则库**（已入库的规则） |

