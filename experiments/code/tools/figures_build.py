#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figures_build.py — 项目**数据图**的唯一构建入口：统一输出到 `figures/` 并自动登记。

规则（figures/README.md）：
  - 所有数据图都由本脚本从 run 数据/脚本函数生成；**禁止**手改 `figures/*.png`；
  - 每张图有同名 `.json` 元数据（来源 run、脚本、字体、口径与注意事项）；
  - 每张图有同名 `.csv`（可复用的绘图数据，长表格式）；
  - `figures/INDEX.md` 由本脚本自动生成（表：文件 / 标题 / 数据来源 / 更新日期）。

字体：`tools/plot_style.apply_style()`（Times 系：Times New Roman > Nimbus Roman > Liberation Serif）。

用法：`.venv/bin/python tools/figures_build.py`
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / 'figures'
import matplotlib  # noqa: E402
matplotlib.use('Agg')
from tools.plot_style import apply_style, resolve_times_font, save_figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import tools.paper_figures as pf  # noqa: E402
from tools.data_efficiency_curves import plot_all  # noqa: E402


def _font() -> str:
    return resolve_times_font()


def fig01(out: Path):
    src = ROOT / 'runs/exp201-data-efficiency-curves-9ds-20261115/curves.json'
    res = json.loads(src.read_text(encoding='utf-8'))
    plot_all(res, out / 'fig01_data_efficiency_9ds.png')
    rows = []
    for ds, r in res.items():
        if ds == 'elapsed_s':
            continue
        key = next(k for k in r if k.endswith('_curve'))
        for p in r[key]:
            units = p.get('k_subjects') or p.get('n_files') or p.get('n_patients')
            rows.append({'dataset': ds, 'setting': 'zero_shot', 'frac': p['frac'],
                         'n_units': units, 'mean_ba': p['zero_shot_mean'],
                         'sd': p.get('zero_shot_sd', ''), 'n_reps': p.get('n_reps', 1)})
            if 'transductive_mean' in p:
                rows.append({'dataset': ds, 'setting': 'transductive', 'frac': p['frac'],
                             'n_units': units, 'mean_ba': p['transductive_mean'],
                             'sd': p.get('transductive_sd', ''), 'n_reps': p.get('n_reps', 1)})
    with open(out / 'fig01_data_efficiency_9ds.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    return {
        'title': 'Training-data-efficiency curves on nine Uni-NTFM downstream datasets',
        'description': '固定 dev 验证集、只改变训练被试/患者/文件比例；零样本 vs transductive（目标无标签校准）',
        'builder': 'tools/figures_build.py → tools/data_efficiency_curves.plot_all',
        'source_data': [str(src.relative_to(ROOT)),
                        'runs/exp199 + exp200 + exp201 的 curves.json（逐数据集见笔记）'],
        'source_notes': ['notes/data-efficiency-curves-9ds-2026-11-15.md'],
        'axes': 'x = fraction of available training data; y = BA（统一 [0.16,0.94]）',
        'caveats': '九个数据集的评估单位不同（trial/window/recording/epoch/subject/segment）；'
                   'transductive 用目标无标签数据，单列；不碰 test',
        'csv': 'fig01_data_efficiency_9ds.csv',
    }


def _radar_csv(out: Path):
    rows = []
    for ds in pf.DATASETS:
        chance = pf.DATASETS[ds]['chance']
        for m in pf.PROFILE_ORDER:
            j = pf.RADAR_ORDER.index(ds)
            ba = pf.UNI_TABLE[m][j]
            if ba is not None:
                rows.append({'dataset': ds, 'method': m, 'ours': 0,
                             'source': 'REVE (other paper)' if m == 'REVE' else 'Uni-NTFM Tables 1-3',
                             'ba': ba, 'chance': chance,
                             'norm_ba': round(pf._norm(ba, chance), 4)})
        rows.append({'dataset': ds, 'method': 'Ours (best setting)', 'ours': 1,
                     'source': 'this repo test notes', 'ba': pf.OURS[ds], 'chance': chance,
                     'norm_ba': round(pf._norm(pf.OURS[ds], chance), 4)})
    with open(out / 'fig02_radar_values.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def fig02(out: Path):
    pf.radar(out, 'fig02_nine_task_radar_all.png')
    _radar_csv(out)
    return {
        'title': 'Nine-task radar — every method compared in Uni-NTFM (plus ours)',
        'description': '9 个下游任务、Uni-NTFM Table 1–3 的全部对比方法 + REVE + Ours，逐方法一条线；'
                       '缺失值断开不插值；按 chance 归一化',
        'builder': 'tools/figures_build.py → tools/paper_figures.radar',
        'source_data': ['paper: arXiv:2509.24222v2 Table 1–3 (Balanced Acc., mean of 5 trials); '
                        'local PDF: refs/neighbor/R-48__Chen__2026__Uni-NTFM-unified-EEG-foundation-model.pdf',
                        'notes/comparability-table-2026-11-14.md', '各数据集 test 笔记'],
        'source_notes': ['notes/paper-figures-2026-11-15.md'],
        'axes': '半径 = (BA - chance)/(1 - chance)（标签内含 chance 与 Ours 原始 BA，半径≠BA）；径向只画到 0.80（1.0=完美分类不可达，'
                '截断只为放大差异；chance 仍映射到圆心 0）', 'csv': 'fig02_radar_values.csv',
        'caveats': 'Ours 只有一条线：**每数据集最新最好**（dev 或 test，轴标签标记 †/‡/* 标来源）；每个数字的来源：TUAB/TUEV/HMC/ADFTD/TUSL = 一次性 test（†）；BCIC/Zyma = test 但已多次使用（‡）；TDBrain = dev（有固定 70/30 eval 但被多轮开发使用；且 .8498 是「健康 vs 有病」轴）；SEED = E3-only 在 E-test 上的 .6000（2026-11-17，E-test 复用；G-dev 同协议 .6566/.7273 仅参考）。 另外，本图混排三种训练机制（从零单任务 / 仅多任务预训练 / 预训练+单任务微调），'
                   '按机制拆分请看 fig03（单任务）与 fig09（仅多任务预训练）；'
                   '外部数字为原论文报告值（未逐项复核）；Ours 取每数据集最好设置（BCIC/Zyma 转导、'
                   'SEED E3 G-dev .7273；E4 已退役），与 fine-tune 基线层不同；协议不同，直接对比但需注明；'
                   '外圈 = 0.80 归一化 BA（不是 1.0），图注需说明半径截断；'
                   'TUSL 的 Ours 已于 2026-11-17 换成新协议一次性 test .7062（纵向双极 + 5 带 bp + SVM，'
                   '8 患者/105 段，患者级 CI [.533,.828]），旧 .5714 是 bp-beta 旧流程',
    }


def _family_csv(out: Path, fid: str, methods: list[str]):
    rows = []
    for ds in pf.RADAR_ORDER:
        chance = pf.DATASETS[ds]['chance']
        for m in methods:
            ba = pf.UNI_TABLE[m][pf.RADAR_ORDER.index(ds)]
            if ba is not None:
                rows.append({'dataset': ds, 'method': m, 'ours': 0, 'ba': ba,
                             'chance': chance, 'norm_ba': round(pf._norm(ba, chance), 4)})
        rows.append({'dataset': ds, 'method': 'Ours', 'ours': 1, 'ba': pf.OURS[ds],
                     'chance': chance, 'norm_ba': round(pf._norm(pf.OURS[ds], chance), 4)})
    with open(out / f'{fid}.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['dataset', 'method', 'ours', 'ba', 'chance',
                                           'norm_ba'], lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def fig03(out: Path):
    """9 任务雷达：Ours vs **任务专用/传统**模型（单任务方法）。"""
    pf.radar_group(out, 'fig03_radar_single_task.png', pf.GROUP_SINGLE_TASK)
    _family_csv(out, 'fig03_radar_single_task', pf.GROUP_SINGLE_TASK)
    return {
        'title': 'Nine-task radar — ours vs single-task-trained models',
        'description': '9 个下游任务；**单任务训练**口径 = Uni-NTFM 表里的 '
                       '「Traditional Task-specific Methods (Single-task)」+「Pretrained and Fine-tuned '
                       'Foundation Models (Single-task)」：'
                       f'{", ".join(pf.GROUP_SINGLE_TASK)}；Ours = 每数据集最好设置；按 chance 归一化',
        'builder': 'tools/figures_build.py → tools/paper_figures.radar_group',
        'source_data': ['paper: arXiv:2509.24222v2 Table 1–3 (Balanced Acc., mean of 5 trials)',
                        'notes/comparability-table-2026-11-14.md', '各数据集 test 笔记'],
        'source_notes': ['notes/paper-figures-2026-11-15.md'],
        'axes': '半径 = (BA - chance)/(1 - chance)（chance 映射到圆心 0、0.80 截断）；轴标签只标 chance（半径是归一化值，不是 BA）；Ours 原始 BA 见正文/元数据',
        'csv': 'fig03_radar_task_specific.csv',
        'caveats': '外部数字为原论文报告值（未逐项复核）。机制拆分依据 Uni-NTFM Table 1–3 的分组表头：'
                   '前 7 个为"从零单任务训练"，后 6 个为"多任务预训练 + 单任务微调"；'
                   'REVE 用的是 REVE-Base fine-tune（其 linear 变体 .821 未采用）；CSBrain 数字来自其论文；'
                   'Uni-NTFM 为 large fine-tune（其 linear 变体在 fig09）。Ours 取每数据集最好设置'
                   '（BCIC/Zyma 转导、SEED E3 G-dev）；TUSL 的 Ours 为 2026-11-17 新协议一次性 test .7062；'
                   '协议不同，直接对比但需在图注注明；外圈 = 0.80 归一化 BA（不是 1.0）；'
                   'Ours 只有一条线：**每数据集最新最好**（dev 或 test，轴标签标记 †/‡/* 标来源）；每个数字的来源：TUAB/TUEV/HMC/ADFTD/TUSL = 一次性 test（†）；BCIC/Zyma = test 但已多次使用（‡）；TDBrain = dev（有固定 70/30 eval 但被多轮开发使用；且 .8498 是「健康 vs 有病」轴）；SEED = E3-only 在 E-test 上的 .6000（2026-11-17，E-test 复用；G-dev 同协议 .6566/.7273 仅参考）。',
    }


def fig09(out: Path):
    """9 任务雷达：Ours vs **多任务/预训练基础模型**。"""
    pf.radar_group(out, 'fig09_radar_multitask_pretrained.png', pf.GROUP_MULTITASK)
    _family_csv(out, 'fig09_radar_multitask_pretrained', pf.GROUP_MULTITASK)
    return {
        'title': 'Nine-task radar — ours vs multi-task-pretrained (frozen, linear probing)',
        'description': '9 个下游任务；**多任务训练**口径 = Uni-NTFM 表里的「Only Pretrained Foundation '
                       'Models (Multi-tasks)」：多任务预训练后**冻结表示 + 线性探针**（无下游单任务训练）：'
                       f'{", ".join(pf.GROUP_MULTITASK)}；Ours = 每数据集最好设置；按 chance 归一化',
        'builder': 'tools/figures_build.py → tools/paper_figures.radar_group',
        'source_data': ['paper: arXiv:2509.24222v2 Table 1–3 (Balanced Acc., mean of 5 trials)',
                        'notes/comparability-table-2026-11-14.md', '各数据集 test 笔记'],
        'source_notes': ['notes/paper-figures-2026-11-15.md'],
        'axes': '半径 = (BA - chance)/(1 - chance)（chance 映射到圆心 0、0.80 截断）；轴标签只标 chance（半径是归一化值，不是 BA）；Ours 原始 BA 见正文/元数据',
        'csv': 'fig09_radar_multitask_foundation.csv',
        'caveats': '本图只放"仅多任务预训练、未做下游微调"的数字（Uni-NTFM-linear probing 组）；'
                   '**多任务预训练 + 单任务微调**的 BIOT/LaBraM/CBraMod/CSBrain/Uni-NTFM/REVE 在 fig03；'
                   '同一模型若有两种机制的数字（如 Uni-NTFM 的 linear vs fine-tune）被拆到两张图，不得混用；'
                   '层与 Ours 不同（Ours 是非 DL 手工特征）；缺失值断线不插值；'
                   'Ours 只有一条线：**每数据集最新最好**（dev 或 test，轴标签标记 †/‡/* 标来源）；每个数字的来源：TUAB/TUEV/HMC/ADFTD/TUSL = 一次性 test（†）；BCIC/Zyma = test 但已多次使用（‡）；TDBrain = dev（有固定 70/30 eval 但被多轮开发使用；且 .8498 是「健康 vs 有病」轴）；SEED = E3-only 在 E-test 上的 .6000（2026-11-17，E-test 复用；G-dev 同协议 .6566/.7273 仅参考）。',
    }


def fig04(out: Path):
    pf.radar_by_dataset(out, 'fig04_radar_by_dataset.png')
    return {
        'title': 'Per-dataset radar: ours vs each reported method',
        'description': '9 个数据集各一个雷达，轴 = 该数据集报告过的每个具体方法 + chance，轴上标原始 BA',
        'builder': 'tools/figures_build.py → tools/paper_figures.radar_by_dataset',
        'source_data': ['同 fig02（Uni-NTFM Tables 1–3 + REVE + 本仓库 test 笔记）'],
        'source_notes': ['notes/paper-figures-2026-11-15.md'],
        'axes': '半径 = 归一化 BA（截到 0.80）；轴标签含方法名 + 原始 BA',
        'csv': 'fig02_radar_values.csv',
        'caveats': 'TDBrain/ADFTD 只有 Uni 一个外部对照（雷达退化为三轴）；外圈 = 0.80，不是 1.0',
    }


def fig05(out: Path):
    data = pf.tsne_zyma(out, 'fig05_tsne_zyma.png', return_data=True)
    import numpy as np
    with open(out / 'fig05_tsne_zyma.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['tsne1', 'tsne2', 'subject', 'class'])
        for (x, y), s, c in zip(data['Z'], data['subj'], data['y']):
            w.writerow([round(float(x), 4), round(float(y), 4), int(s), int(c)])
    return {
        'title': 't-SNE of Zyma handcrafted features',
        'description': 'Zyma 窗级特征（1,798×1,995）的 t-SNE；左按类别、右按被试（31 色）',
        'builder': 'tools/figures_build.py → tools/paper_figures.tsne_zyma (sklearn TSNE)',
        'source_data': ['runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz'],
        'source_notes': ['notes/zyma-theory-diag-2026-11-14.md'],
        'axes': 't-SNE 1/2（无单位）；perplexity 40, init=pca, random_state 20261115',
        'csv': 'fig05_tsne_zyma.csv',
        'caveats': '手工特征（非 DL）；被试簇主导与诊断（被试可识别性 1.00）一致',
    }


def fig06(out: Path):
    pf.pipeline(out, 'fig06_pipeline_bcic.png')
    return {
        'title': 'BCIC-IV-2a transductive pipeline (schematic)',
        'description': '从原始 trial 到 test 预测的转导管线：EA → 切空间 → CORAL → LDA → 自训练；'
                       '橙色 = 使用目标无标签数据',
        'builder': 'tools/figures_build.py → tools/paper_figures.pipeline（matplotlib 矢量图元）',
        'source_data': ['runs/exp193-bcic2a-test-transductive-v1fix-20261114 的协议'],
        'source_notes': ['notes/bcic2a-test-transductive-2026-11-14.md',
                         'notes/preregistration-bcic2a-transductive-2026-11-14.md'],
        'axes': '示意图（无数据轴）', 'csv': None,
        'caveats': '结构示意图；正式排版建议用 TikZ/draw.io 重绘',
    }



def fig07(out: Path):
    """TUEV dev：clean 子集 vs 全 val（同一模型、同一 val；来源 exp212 + exp205）。"""
    src = ROOT / 'runs/exp212-tuev-clean-repro-20261117/tuev_clean_repro.json'
    r = json.loads(src.read_text(encoding='utf-8'))
    labels = ['6-class BA\n(all val)', '6-class BA\n(clean val)',
              'gped|pled BA\n(all val)', 'gped|pled BA\n(clean val)']
    vals = [r['six_class']['all']['ba'], r['six_class']['clean']['ba'],
            r['gped_vs_pled']['all']['ba'], r['gped_vs_pled']['clean']['ba']]
    colors = ['#4c72b0', '#8cb3d9', '#dd8452', '#f0b27a']
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar(range(4), vals, color=colors, edgecolor='black', linewidth=.6)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + .012, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)
    ax.axhline(1 / 6, color='grey', ls=':', lw=1)
    ax.text(3.45, 1 / 6 + .012, '6-class chance', ha='right', fontsize=8, color='grey')
    ax.axhline(.5, color='grey', ls='--', lw=.8)
    ax.text(3.45, .5 + .012, 'binary chance', ha='right', fontsize=8, color='grey')
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel('Balanced accuracy (val, dev)')
    ax.set_ylim(0, 1.0)
    ax.set_title('TUEV dev: clean subset vs full validation (same model)', fontsize=10)
    ax.grid(axis='y', ls=':', lw=.6, alpha=.6)
    save_figure(fig, out / 'fig07_tuev_clean_vs_all.png'); plt.close(fig)
    rows = [{'subset': '6class_all', 'n': r['six_class']['all']['n'], 'ba': vals[0]},
            {'subset': '6class_clean', 'n': r['six_class']['clean']['n'], 'ba': vals[1]},
            {'subset': 'pair_all', 'n': r['gped_vs_pled']['all']['n'], 'ba': vals[2]},
            {'subset': 'pair_clean', 'n': r['gped_vs_pled']['clean']['n'], 'ba': vals[3]}]
    with open(out / 'fig07_tuev_clean_vs_all.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['subset', 'n', 'ba'], lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    return {
        'title': 'TUEV dev — clean subset vs full validation (same model)',
        'description': '同一模型（morph224⊕morph2 1:1 logreg）在官方 val 的全集与 clean 子集上的 6 类 BA；'
                       '以及 gped vs pled 二分类在同两个子集上的 BA',
        'builder': 'tools/figures_build.py → fig07（数据来自 run JSON）',
        'source_data': [str(src.relative_to(ROOT)),
                        'runs/exp205-tuev-clean-pairwise-20261117/tuev_mixed_flags.npz（clean flag，r=2.5 s）'],
        'source_notes': ['notes/tuev-clean-pairwise-2026-11-17.md',
                         'notes/tuev-clean-mixed-2026-11-17.md'],
        'axes': 'y = balanced accuracy（val，dev-only）；x = 4 个口径',
        'csv': 'fig07_tuev_clean_vs_all.csv',
        'caveats': 'clean = 事件中点 ±2.5 s 内无另一类事件（train 11.6% / val 10.2% 被剔除）；'
                   '外部方法（BIOT/LaBraM/CSBrain/Uni）报告的是官方 eval 全集的 test 数字，'
                   '没有 clean 子集数字 → 本图只能做「我们自己的 all vs clean」，不能与外部表格直接比；'
                   'test 未评分。',
    }


def fig08(out: Path):
    """dev-only 优化阶梯：三数据集「上一轮 dev 基线 → 本轮 dev 最好」，附选择校正标记。"""
    tusl = json.loads((ROOT / 'runs/exp206-tusl-repeat-cv-20261117/tusl_repeat.json').read_text(encoding='utf-8'))
    tusl_nested = json.loads((ROOT / 'runs/exp209-tusl-nested-20261117/tusl_nested.json').read_text(encoding='utf-8'))
    adftd = json.loads((ROOT / 'runs/exp210-adftd-zsubj2-20261117/adftd_zsubj2.json').read_text(encoding='utf-8'))
    adftd_nested = json.loads((ROOT / 'runs/exp215-adftd-nested-20261117/adftd_nested.json').read_text(encoding='utf-8'))
    adftd_sub = json.loads((ROOT / 'runs/exp221-adftd-subtype-20261117/adftd_subtype.json').read_text(encoding='utf-8'))
    tuev = json.loads((ROOT / 'runs/exp208-tuev-ovo-20261117/tuev_ovo.json').read_text(encoding='utf-8'))
    tuev_rare_p = ROOT / 'runs/exp211-tuev-rare-20261117/tuev_rare.json'
    tuev_rare = json.loads(tuev_rare_p.read_text(encoding='utf-8')) if tuev_rare_p.exists() else None

    groups = []
    # TUSL: 基线 bp95+logreg（重复 CV）→ 集成（固定规则）→ 嵌套选择口径
    tusl_bip_p = ROOT / 'runs/exp216-tusl-bip-20261117/tusl_bip.json'
    tusl_bip = json.loads(tusl_bip_p.read_text(encoding='utf-8')) if tusl_bip_p.exists() else None
    tg_tusl = [
        ('bp95+logreg', tusl['baseline']['ba_mean'], tusl['baseline']['ba_sd'], '#4c72b0'),
        ('ensemble', tusl_nested['fixed']['ensemble']['ba_mean'],
         tusl_nested['fixed']['ensemble']['ba_sd'], '#dd8452'),
        ('nested select', tusl_nested['nested']['mean'], tusl_nested['nested']['sd'], '#8c8c8c'),
    ]
    if tusl_bip:
        b = tusl_bip['best']
        tg_tusl.append(('bipolar+SVM', b['ba_mean'], b['ba_sd'], '#55a868'))
        tg_tusl.append(('nested (bip set)', tusl_bip['nested']['ba_mean'],
                        tusl_bip['nested']['ba_sd'], '#9c9c9c'))
    groups.append(('TUSL\n(segment, dev CV)', tg_tusl))
    groups.append(('ADFTD\n(subject, dev LOSO)', [
        ('mean+logreg', adftd['baseline']['loso']['ba'],
         adftd['baseline']['loso']['ba_ci95_subject_bootstrap'], '#4c72b0'),
        ('zsubj', adftd['results']['1s_zsubj_logreg']['loso']['ba'],
         adftd['results']['1s_zsubj_logreg']['loso']['ba_ci95_subject_bootstrap'], '#dd8452'),
        ('zsubj+mean', adftd['results']['1s_zsubj+mean_logreg']['loso']['ba'],
         adftd['results']['1s_zsubj+mean_logreg']['loso']['ba_ci95_subject_bootstrap'], '#55a868'),
        ('nested select', adftd_nested['nested']['loso']['ba'], None, '#9c9c9c'),
        ('+grad (edge)', adftd_sub['best_fixed']['loso']['ba'], None, '#8172b3'),
    ]))
    tg = [('baseline 1:1', tuev['summary']['baseline']['val'], None, '#4c72b0')]
    for name, lab in (('ovo_coupling_morph2', 'OvO'), ('prior_correction', 'prior'),
                      ('expert_override', 'pair expert')):
        tg.append((lab, tuev['summary'][name]['val'], None, '#c44e52'))
    if tuev_rare:
        tg.append(('cap-8k baseline', tuev_rare['baseline_repro']['val']['ba'], None, '#8c8c8c'))
        for name, lab in (('spsw_class_weight', 'spsw weight'),
                          ('spsw_expert_override', 'spsw expert')):
            tg.append((lab, tuev_rare['summary'][name]['val'], None, '#c44e52'))
    pc_p = ROOT / 'runs/exp213-tuev-pcweights-20261117/tuev_pcweights.json'
    if pc_p.exists():
        pc = json.loads(pc_p.read_text(encoding='utf-8'))
        tg.append(('per-class w\n(full, n.s.)', pc['per_class_weights']['val']['ba'], None, '#dd8452'))
    groups.append(('TUEV\n(window 6-class, dev val)', tg))

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    for ax, (title, items) in zip(axes, groups):
        vals = [v for _, v, _, _ in items]
        errs = []
        for _, _, e, _ in items:
            if e is None:
                errs.append(0.0)
            elif isinstance(e, (list, tuple)) and len(e) == 2:   # CI → 对称误差近似
                errs.append(abs(float(e[1]) - float(e[0])) / 2)
            else:
                errs.append(float(e))
        bars = ax.bar(range(len(items)), vals, yerr=errs, capsize=3,
                      color=[c for *_, c in items], edgecolor='black', linewidth=.6)
        for b_i, v in zip(bars, vals):
            ax.text(b_i.get_x() + b_i.get_width() / 2, v + .02, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=7.5)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([n for n, *_ in items], fontsize=7.5, rotation=20, ha='right')
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0.3, 0.85)
        ax.grid(axis='y', ls=':', lw=.6, alpha=.6)
        if 'TUEV' in title:
            ax.axhline(1 / 6 if False else tuev['summary']['baseline']['val'], color='grey',
                       ls='--', lw=.8)
    axes[0].set_ylabel('Balanced accuracy (dev)')
    fig.suptitle('Dev-only optimization ladder: what moved and what did not '
                 '(test numbers unchanged)', fontsize=10)
    save_figure(fig, out / 'fig08_dev_optimization_ladder.png'); plt.close(fig)

    rows = []
    for title, items in groups:
        for name, v, e, _ in items:
            rows.append({'group': title.replace('\n', ' '), 'config': name,
                         'ba': round(float(v), 4),
                         'err': '' if e is None else (f'{e[0]:.4f}-{e[1]:.4f}'
                                                      if isinstance(e, list) and len(e) == 2
                                                      else round(float(e), 4))})
    with open(out / 'fig08_dev_optimization_ladder.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['group', 'config', 'ba', 'err'], lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    return {
        'title': 'Dev-only optimization ladder (TUSL / ADFTD / TUEV)',
        'description': '每个数据集的「上一轮 dev 基线 → 本轮 dev 最好」；误差线为 seed sd（TUSL）'
                       '或被试/前缀 bootstrap 95% CI 的半宽（ADFTD）',
        'builder': 'tools/figures_build.py → fig08（数据来自各 run JSON）',
        'source_data': ['runs/exp206-tusl-repeat-cv-20261117/tusl_repeat.json',
                        'runs/exp209-tusl-nested-20261117/tusl_nested.json',
                        'runs/exp210-adftd-zsubj2-20261117/adftd_zsubj2.json',
                        'runs/exp208-tuev-ovo-20261117/tuev_ovo.json',
                        'runs/exp211-tuev-rare-20261117/tuev_rare.json（若存在）',
                        'runs/exp213-tuev-pcweights-20261117/tuev_pcweights.json（若存在）',
                        'runs/exp215-adftd-nested-20261117/adftd_nested.json（嵌套 LOSO）',
                        'runs/exp216-tusl-bip-20261117/tusl_bip.json（纵向双极）',
                        'runs/exp221-adftd-subtype-20261117/adftd_subtype.json + adftd_perm.json（A/F 亚型 +grad，置换 p=.074）'],
        'source_notes': ['notes/tusl-repeat-2026-11-17.md', 'notes/tusl-bipolar-2026-11-17.md',
                         'notes/adftd-hier-2026-11-17.md',
                         'notes/tuev-decision-layer-2026-11-17.md'],
        'note_tuev': 'TUEV 面板前 4 根 = 全量训练基线与其三招（OvO/先验/类对专家）；'
                     '灰色 cap-8k baseline 与其后 2 根 = 稀有类实验（训练集每类上限 8,000 窗），'
                     '只能各自内部比较；橙色 per-class w(full, n.s.) = 全量逐类决策权重，'
                     'val +0.6 pp 但配对 CI 跨 0（n.s. = not significant）且 Kappa −0.045',
        'axes': 'y = balanced accuracy（dev-only，量纲/单位不同，不能跨数据集比较绝对高低；'
                'TUEV 是 6 类 chance=1/6，TUSL/ADFTD 是 3 类 chance=1/3）',
        'csv': 'fig08_dev_optimization_ladder.csv',
        'caveats': 'dev-only：不改变任何 test 数字；TUEV 的三招都是「无提升/不达标」的负结果，'
                   '故意画出来是为了记录「决策层不是杠杆」；跨数据集不可比绝对高低。',
    }


def fig10(out: Path):
    """9 任务雷达（原始 BA，不归一化；0.8–1.0 压缩）：Ours vs 单任务训练组。"""
    pf.radar_group_raw(out, 'fig10_radar_single_task_raw.png', pf.GROUP_SINGLE_TASK)
    _family_csv(out, 'fig10_radar_single_task_raw', pf.GROUP_SINGLE_TASK)
    return {
        'title': 'Nine-task radar (raw BA, 0.8–1.0 compressed) — ours vs single-task-trained models',
        'description': '半径 = **原始 Balanced Accuracy**（不做 chance 归一化）；0.8–1.0 的区间被压缩'
                       f'到半径 0.8–0.86（拐点 {pf.RAW_KNEE}，即 0.8–1.0 的间距缩到常规刻度的 30%），以便看清 0.3–0.8 的差异；'
                       f'方法组 = 单任务训练（{", ".join(pf.GROUP_SINGLE_TASK)}）；灰点 = 各数据集 chance',
        'builder': 'tools/figures_build.py → tools/paper_figures.radar_group_raw',
        'source_data': ['paper: arXiv:2509.24222v2 Table 1–3 (Balanced Acc., mean of 5 trials)',
                        'notes/comparability-table-2026-11-14.md', '各数据集 test 笔记'],
        'source_notes': ['notes/paper-figures-2026-11-15.md',
                         'notes/figure-regime-taxonomy-2026-11-17.md'],
        'axes': '半径 = 原始 BA（0.8–1.0 压缩到 0.8–0.86；刻度 0.2/0.4/0.6/0.8/1.0）；'
                '轴标签只标数据集名 + †/‡/* 来源；半径 = 原始 BA，不标 chance/ours',
        'csv': 'fig10_radar_single_task_raw.csv',
        'caveats': '**未归一化**：各数据集机会水平不同（0.17–0.5），跨轴绝对高低不可直接比，'
                   '只能同轴内比；0.8–1.0 段被压缩（视觉放大低分区），读图需注意；'
                   'Ours 取每数据集最新最好（†/‡/* 标来源）；外部数字为原论文报告值',
    }


def fig11(out: Path):
    """9 任务雷达（原始 BA，不归一化；0.8–1.0 压缩）：Ours vs 仅多任务预训练组。"""
    pf.radar_group_raw(out, 'fig11_radar_multitask_raw.png', pf.GROUP_MULTITASK)
    _family_csv(out, 'fig11_radar_multitask_raw', pf.GROUP_MULTITASK)
    return {
        'title': 'Nine-task radar (raw BA, 0.8–1.0 compressed) — ours vs multi-task-pretrained (frozen) models',
        'description': '半径 = **原始 BA**（不归一化）；0.8–1.0 压缩到 0.8–0.92；'
                       f'方法组 = 仅多任务预训练（冻结线性探针）：{", ".join(pf.GROUP_MULTITASK)}'
                       '灰点 = 各数据集 chance',
        'builder': 'tools/figures_build.py → tools/paper_figures.radar_group_raw',
        'source_data': ['paper: arXiv:2509.24222v2 Table 1–3 (Balanced Acc., mean of 5 trials)',
                        'notes/comparability-table-2026-11-14.md'],
        'source_notes': ['notes/paper-figures-2026-11-15.md',
                         'notes/figure-regime-taxonomy-2026-11-17.md'],
        'axes': '半径 = 原始 BA（0.8–1.0 压缩到 0.8–0.92）；轴标签含 chance 与 Ours 原始 BA',
        'csv': 'fig11_radar_multitask_raw.csv',
        'caveats': '未归一化：跨轴绝对高低不可比；0.8–1.0 段压缩；'
                   '本图只放"仅多任务预训练、未下游微调"的数字（单任务微调组见 fig10）',
    }


BUILDERS = [
    ('fig01_data_efficiency_9ds', fig01),
    ('fig02_nine_task_radar_all', fig02),
    ('fig03_radar_single_task', fig03),
    ('fig04_radar_by_dataset', fig04),
    ('fig05_tsne_zyma', fig05),
    ('fig06_pipeline_bcic', fig06),
    ('fig07_tuev_clean_vs_all', fig07),
    ('fig08_dev_optimization_ladder', fig08),
    ('fig09_radar_multitask_pretrained', fig09),
    ('fig10_radar_single_task_raw', fig10),
    ('fig11_radar_multitask_raw', fig11),
]


def write_index(meta_all: list[dict], font: str):
    lines = ['# figures/ — 项目数据图（唯一权威位置）', '',
             '> 本目录由 `tools/figures_build.py` **自动生成**；**禁止手改 PNG**。',
             f'> 字体：Times 系，解析为 **{font}**（Times New Roman 未安装时回退 Nimbus Roman / Liberation Serif）。',
             f'> 构建时间（UTC）：{datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")}；'
             '规则见 [`README.md`](README.md)。', '',
             '| 文件（PNG / PDF） | 标题 | 数据来源 | 说明笔记 | 更新 |',
             '|---|---|---|---|---|']
    for m in meta_all:
        pdf = m.get('pdf', '')
        links = f"[`{m['file']}`]({m['file']})" + (f" / [`{pdf}`]({pdf})" if pdf else '')
        lines.append(f"| {links} | {m['title']} | {m['source_data'][0]} | "
                     f"{', '.join('[' + Path(n).name + '](' + '../' + n + ')' for n in m['source_notes'])} | "
                     f"{m['built_at']} |")
    paper = FIG / 'paper_figures.json'
    if paper.is_file():
        spec = json.loads(paper.read_text(encoding='utf-8'))
        lines += ['', '## 论文专属图（paper1 镜像）', '',
                  f"> {spec.get('note', '')}", '',
                  '| 文件（PNG / PDF） | 论文文件名 | 标题 | 来源 | 构建脚本 |',
                  '|---|---|---|---|---|']
        for m in spec.get('figures', []):
            links = (f"[`{m['file']}`]({m['file']})"
                     + (f" / [`{m['pdf']}`]({m['pdf']})" if m.get('pdf') else ''))
            lines.append(f"| {links} | `{m.get('paper_name', '')}` | {m['title']} | "
                         f"{m['source_data'][0]} | `{m.get('builder', '')}` |")
    lines += ['', '## 每张图的元数据与数据', '',
              '每张图都有同名 `.json`（来源/口径/注意事项）与 `.csv`（绘图数据），'
              '例如 `fig01_data_efficiency_9ds.{png,json,csv}`。', '']
    (FIG / 'INDEX.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def fig12(out: Path):
    """两面板九任务雷达：左=单任务/微调家族，右=冻结多任务线性探针家族。"""
    pf.radar_pair_raw(out, 'fig12_radar_pair_raw.png', pf.GROUP_SINGLE_TASK, pf.GROUP_MULTITASK)
    return {
        'title': 'Nine-task radar pair — single-task/fine-tuned (left) vs frozen multi-task linear probe (right)',
        'description': '两面板使用相同的半径约定：原始 BA，0.8–1.0 压缩；左侧方法组 = '
                       + ', '.join(pf.GROUP_SINGLE_TASK) + '；右侧 = ' + ', '.join(pf.GROUP_MULTITASK),
        'builder': 'tools/figures_build.py → tools/paper_figures.radar_pair_raw',
        'source_data': ['paper: arXiv:2509.24222v2 Table 1–3 (Balanced Acc., mean of 5 trials)',
                        'notes/comparability-table-2026-11-14.md'],
        'source_notes': ['notes/paper-figures-2026-11-15.md'],
        'axes': '半径 = 原始 BA（0.8–1.0 压缩到 0.8–0.86）；轴标签为数据集名',
        'caveats': '两面板分别对应不同外部方法家族，不可跨面板连线比较；0.8–1.0 段被压缩',
    }


BUILDERS.append(('fig12_radar_pair_raw', fig12))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    apply_style()
    font = _font()
    meta_all = []
    for fid, fn in BUILDERS:
        meta = fn(FIG)
        png = f'{fid}.png'
        meta.update({'id': fid, 'file': png, 'pdf': f'{fid}.pdf', 'font': font,
                     'built_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})
        (FIG / f'{fid}.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n',
                                         encoding='utf-8')
        meta_all.append(meta)
        print(f'built {fid}')
    write_index(meta_all, font)
    (FIG / '_build.json').write_text(json.dumps(
        {'font': font, 'figures': [m['file'] for m in meta_all],
         'built_at': datetime.now(timezone.utc).isoformat(timespec='seconds')},
        indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'all figures built into {FIG} (font: {font})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
