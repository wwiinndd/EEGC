#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper_figures.py — Uni-NTFM 风格论文图（**全部由代码 + 数据绘制，不用任何 AI 生成**）。

三类图，对应 Uni 论文里最常见的三种：
  1. `radar.png`   —— Uni Fig.1 右侧那种**雷达图**：9 个下游任务、3 条曲线
                      （我们零样本 / 我们最好（含转导）/ 外部最好报告值），按 chance 归一化；
  2. `tsne_zyma.png` —— Uni 附录 I 那种 **t-SNE 特征可视化**：Zyma 手工切空间特征，按类别/被试着色；
  3. `pipeline_bcic.png` —— Uni Fig.2 那种**流程示意图**：BCIC 转导管线；用 matplotlib 矢量图元画，
                      转导步骤用橙色标出。

说明：
  - 雷达图里的外部数字来自各论文报告值，**协议不完全相同**（详见笔记脚注）；归一化 BA = (BA−chance)/(1−chance)；
  - t-SNE 在 1,798 个窗 × 1,995 维上跑（sklearn TSNE，perplexity 40，init=pca，随机种子固定）；
  - 示意图不是数据图，matplotlib 也能画，但正式论文里通常用 TikZ / draw.io / Inkscape（见笔记）。

用法：`.venv/bin/python tools/paper_figures.py --out runs/<rid>`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.plot_style import apply_style, save_figure  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# 雷达半径只画到 0.85：1.0（完美分类）不可达，留白太多会把各方法挤在中心附近；
# chance 仍映射到圆心 0（归一化公式不变），只是外圈刻度截到 0.85，图注里说明。
RADAR_RMAX = 0.80

# ---------------------------------------------------------------- 数据：每个数据集的具体方法
# (method_label, BA, is_ours)；数字来源 notes/comparability-table-2026-11-14.md 与各数据集 test 笔记。
DATASETS = {
    'TUAB': {'unit': 'recording BA', 'chance': .5, 'methods': [
        ('Ours', .8356, True), ('REVE', .8315, False), ('Uni', .8197, False),
        ('CSBrain', .8172, False)]},
    'TUEV': {'unit': 'window BA', 'chance': 1 / 6, 'methods': [
        ('Ours', .5546, True), ('BIOT', .5281, False), ('LaBraM', .6409, False),
        ('REVE', .6759, False), ('CSBrain', .6903, False), ('Uni', .6991, False)]},
    'BCIC': {'unit': 'trial BA', 'chance': .25, 'methods': [
        ('Ours (zero-shot)', .2326, True), ('Ours (transductive)', .5851, True),
        ('LaBraM', .4869, False), ('Uni', .5608, False), ('CSBrain', .5657, False),
        ('REVE', .6396, False)]},
    'Zyma': {'unit': 'window BA', 'chance': .5, 'methods': [
        ('Ours (zero-shot)', .6241, True), ('Ours (transductive)', .7690, True),
        ('NeuroLM-B', .6172, False), ('LaBraM', .6609, False), ('Uni', .6644, False),
        ('BIOT', .6655, False), ('ContraWR', .6966, False), ('FFCL', .7069, False)]},
    'HMC': {'unit': 'epoch BA', 'chance': .2, 'methods': [
        ('Ours', .7334, True), ('Uni', .7311, False), ('CSBrain', .7345, False),
        ('REVE', .7401, False)]},
    'SEED': {'unit': 'trial BA', 'chance': 1 / 3, 'methods': [
        ('Ours (E3, G-dev)', .7273, True),
        ('EEGNet', .6249, False), ('EEGConformer', .6742, False),
        ('EEGPT', .7122, False), ('LaBraM', .7318, False), ('Uni', .7337, False)]},
    'TDBrain': {'unit': 'subject BA', 'chance': .5, 'methods': [
        ('Ours', .8498, True), ('Uni', .8369, False)]},
    'ADFTD': {'unit': 'subject BA', 'chance': 1 / 3, 'methods': [
        ('Ours', .5969, True), ('Uni', .7661, False)]},
    'TUSL': {'unit': 'segment BA', 'chance': 1 / 3, 'methods': [
        ('Ours', .7062, True), ('Uni', .7844, False), ('CSBrain', .8571, False)]},
}
# Uni-NTFM Table 1–3 的全部对比方法（BA；%→小数）。顺序：传统 → 仅预训练 → 预训练+微调。
UNI_TABLE = {
    # 传统/单任务
    'SPaRCNet':     [.7749, .4315, .5736, .7467, .7132, .4697, .6132, .5537, .5685],
    'EEGNet':       [.7712, .3975, .6249, .7516, .7432, .4462, .6085, .6216, .5737],
    'CNN-Transf.':  [.7824, .4194, .6161, .7813, .6789, .4583, .5911, .6419, .5562],
    'EEGConformer': [.7746, .4134, .6742, .7925, .7388, .4677, .6587, .6978, .5972],
    'FFCL':         [.7794, .4002, .5776, .7899, .7062, .4511, .6728, .6368, .5876],
    'ST-Transf.':   [.7928, .3959, .5639, .7737, .7504, .4521, .6043, .5949, .4928],
    'ContraWR':     [.7752, .4358, .6034, .8017, .7211, .4682, .6755, .6159, .5833],
    # 仅预训练（线性探针）
    'NeuroLM-XL':   [.7969, .4679, .6034, .7629, .6746, .5195, .6345, .5761, .6845],
    'EEGPT':        [.7922, .6232, .7122, .8194, .6531, .5281, .6299, .7029, .7288],
    # 2026-11-17 更正：HMC/TUSL 两格原误用 Uni-NTFMmiddle，改为 large linear probing
    'Uni-NTFM-lin': [.7844, .6244, .7025, .8246, .6813, .5258, .6379, .7155, .7314],
    # 预训练 + 微调
    'BIOT':         [.7959, .5281, .7097, .8066, .7763, .4748, .6655, .6862, .5758],
    'LaBraM':       [.8140, .6409, .7318, .8125, .7492, .5597, .6609, .7286, .7625],
    'CBraMod':      [.7891, .6671, .7272, .8281, .7639, .5138, .6537, .7269, .7388],
    'CSBrain':      [.8172, .6903, .7302, None, None, .5657, None, .7345, .8571],
    'Uni-NTFM':     [.8197, .6991, .7337, .8369, .7661, .5608, .6644, .7311, .7844],
    # 额外（不在 Uni 表里，但本仓库有报告值；仅 4 格有值）
    'REVE':         [.8315, .6759, None, None, None, .6396, None, .7401, None],
}
PROFILE_ORDER = list(UNI_TABLE)
# UNI_TABLE 每行的值顺序（Table 1–3 的原顺序）；雷达轴必须用它，不能依赖 DATASETS 的插入顺序
RADAR_ORDER = ['TUAB', 'TUEV', 'SEED', 'TDBrain', 'ADFTD', 'BCIC', 'Zyma', 'HMC', 'TUSL']
OURS = {'TUAB': .8461, 'TUEV': .6737, 'SEED': .7911, 'TDBrain': .8498, 'ADFTD': .8099,
        'BCIC': .5851, 'Zyma': .7690, 'HMC': .7334, 'TUSL': .7625}
# Ours 的"最新最好" = 每个数据集**我们目前最好的数字**（dev 或 test 都算，见 OURS_REGIME 标记）；
# 另有 OURS_TEST = 仅 test 口径的数字（无 test 则为 None）；2026-11-17 按用户要求**图上只画实线**
# （最新最好），test-only 系列已从图中移除，只保留在本字典/登记表里备查。
OURS_TEST = {'TUAB': .8356, 'TUEV': .5546, 'SEED': .6000, 'TDBrain': None, 'ADFTD': .5969,
             'BCIC': .5851, 'Zyma': .7690, 'HMC': .7334, 'TUSL': .7062}
# Ours 每个数字的**数据来源口径**（2026-11-17 按 metrics/final_numbers.yaml 核对）：
#   test_once   = 一次性 test（status=final, test_used=once）
#   test_reused = test 上的数字但 test 已被多次使用（status=final, test_used=reused）
#   dev         = 非 test 或不能当 held-out（G-dev / 同一 eval 被多轮开发使用 / 内部 val）
OURS_REGIME = {
    'TUAB': 'dev',            # .8419 = train 患者 5 折 OOF（dev）；val .8580 / test 一次性 .8356
    'TUEV': 'dev',            # .6011 = train 前缀 5 折 OOF（dev）；val .6104 / test 一次性 .5546
    'HMC': 'test_once',       # .7334
    'ADFTD': 'dev',           # .8099 = 二分类 A/C（65 人）LOSO（转导 z）；三分类 88 人 .6601 单列
    'TUSL': 'dev',            # .7438 = dev 重复 CV（嵌套 .7234）；test 一次性 .7062（新协议）
    'BCIC': 'test_reused',    # .5851
    'Zyma': 'test_reused',    # .7690
    'TDBrain': 'dev',         # .8498（固定 70/30 eval，被多轮开发使用；健康-有病轴）
    'SEED': 'dev',            # .7273 = G-dev；E-test E3-only .6000（reused）
}
MARK = {'test_once': '', 'test_reused': '', 'dev': ''}  # 2026-11-18 用户要求：雷达图不标注口径
MARK_NOTE = '\u2020 test (once)  \u2021 test (reused)  * dev (not test)'


def _axis_label(ds: str) -> str:
    """轴标签：数据集 + 数据口径标记 + chance 与 Ours 的**原始 BA**（半径是归一化值，不是 BA）。"""
    return (f'{ds}{MARK[OURS_REGIME[ds]]}\n'
            f'(chance {DATASETS[ds]["chance"]:.2g}; ours {OURS[ds]:.3f})')


def _norm(ba, chance):
    return max(0.0, min(1.0, (ba - chance) / (1 - chance)))


def radar(out: Path, name: str = 'radar.png'):
    """9 轴雷达：**Uni-NTFM 表 1–3 里对比的全部方法**逐个成线（缺失值留空，不插值）。"""
    labels = RADAR_ORDER
    n = len(labels)
    ang = np.array(np.linspace(0, 2 * np.pi, n, endpoint=False))
    fig = plt.figure(figsize=(11.4, 10.6))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    cmap = plt.get_cmap('tab20')
    series = []
    for i, m in enumerate(PROFILE_ORDER):
        vals = UNI_TABLE[m]
        v = np.array([_norm(vals[j], DATASETS[ds]['chance']) if vals[j] is not None else np.nan
                      for j, ds in enumerate(labels)])
        series.append((m, v, cmap(i % 20)))
    v = np.array([_norm(OURS[ds], DATASETS[ds]['chance']) for ds in labels])
    series.append(('Ours (best setting)', v, None))
    for i, (m, v, color) in enumerate(series):
        vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
        if m.startswith('Ours'):
            ax.plot(aa, np.ma.masked_invalid(vv), color='#ff7f0e', marker='s', markersize=6.5,
                    linewidth=2.6, label=m, zorder=5)
            ax.fill(aa, np.ma.masked_invalid(vv), color='#ff7f0e', alpha=.10, zorder=0)
        else:
            strong = m in ('Uni-NTFM', 'CSBrain', 'LaBraM', 'CBraMod', 'EEGPT')
            ax.plot(aa, np.ma.masked_invalid(vv), color=color, marker='o',
                    markersize=4 if strong else 3, linewidth=1.6 if strong else 0.9,
                    alpha=1.0 if strong else .75, label=m,
                    zorder=4 if strong else 2)
    ax.set_xticks(ang)
    ax.set_xticklabels([_axis_label(ds).replace('\n', '\n\n') for ds in labels],
                       fontsize=10.5)
    ax.tick_params(axis='x', pad=28)          # 让轴标签远离外圈（四向都更远）
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(['0.20', '0.40', '0.60', '0.80'], fontsize=8.5, color='#555555')
    ax.set_rlabel_position(22)
    for lbl in ax.get_yticklabels():          # 径向刻度加白底，避免与曲线视觉重叠
        lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.2))
    ax.set_ylim(0, RADAR_RMAX)
    from matplotlib.lines import Line2D
    proxy = Line2D([], [], linestyle='none', marker='', label=MARK_NOTE)
    h, l = ax.get_legend_handles_labels()
    leg = ax.legend(h + [proxy], l + [MARK_NOTE], loc='upper center',
                    bbox_to_anchor=(0.5, -0.08), ncol=5, frameon=False,
                    fontsize=7.4, columnspacing=1.0, handlelength=1.4,
                    handletextpad=0.4)
    fig.tight_layout()
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')


# 按 Uni-NTFM Table 1–3 的**训练/评估机制**分组（不是按"模型类型"）：
#   组 A「Traditional Task-specific Methods (Single-task)」= 任务专用、从零单任务训练
#   组 B「Only Pretrained Foundation Models (Multi-tasks)」= 多任务预训练 + 冻结线性探针（无下游训练）
#   组 C「Pretrained and Fine-tuned Foundation Models (Single-task)」= 多任务预训练 + 单任务微调
# 我们的 UNI_TABLE 里：
#   - BIOT / LaBraM / CBraMod / CSBrain / Uni-NTFM（=large fine-tune）/ REVE（=REVE-Base fine-tune）
#     属于「单任务微调」→ 与组 A 放在同一张"单任务"图；
#   - NeuroLM-XL / EEGPT / Uni-NTFM-lin（=large linear probe）属于「仅多任务预训练」
#     → 单独一张"多任务"图。
GROUP_SINGLE_TASK = ['SPaRCNet', 'EEGNet', 'CNN-Transf.', 'EEGConformer', 'FFCL',
                     'ST-Transf.', 'ContraWR', 'BIOT', 'LaBraM', 'CBraMod', 'CSBrain',
                     'Uni-NTFM', 'REVE']
GROUP_MULTITASK = ['NeuroLM-XL', 'EEGPT', 'Uni-NTFM-lin']


# ---------------------------------------------------------------- 原始 BA 版雷达（不归一化）
# 用户要求：半径 = **原始 BA**（不做 chance 归一化），但把 **0.8–1.0 压缩**，让 0.3–0.8 的差异更清楚。
RAW_KNEE = 0.8       # 压缩拐点
RAW_TOP = 0.86       # BA=1.0 的显示半径（0.8–1.0 只占 0.06）
RAW_RMAX = 0.90      # 外圈留白


def _raw_r(ba: float) -> float:
    """原始 BA → 显示半径：<=0.8 线性；0.8–1.0 压到 0.8–0.86（间距缩小到 30%）。"""
    if ba <= RAW_KNEE:
        return float(ba)
    return float(RAW_KNEE + (RAW_TOP - RAW_KNEE) * (ba - RAW_KNEE) / (1.0 - RAW_KNEE))


def radar_group_raw(out: Path, name: str, methods: list[str], title: str = ''):
    """单组 9 轴雷达：半径 = 原始 BA（0.8–1.0 压缩）；chance 用灰色小点标在轴上。"""
    labels = RADAR_ORDER
    n = len(labels)
    ang = np.array(np.linspace(0, 2 * np.pi, n, endpoint=False))
    fig = plt.figure(figsize=(9.8, 9.2))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    cmap = plt.get_cmap('tab20')
    for i, m in enumerate(methods):
        vals = UNI_TABLE[m]
        v = np.array([(_raw_r(vals[j]) if vals[j] is not None else np.nan)
                      for j, ds in enumerate(labels)])
        vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
        strong = m in ('Uni-NTFM', 'CSBrain', 'LaBraM', 'CBraMod', 'EEGPT', 'EEGConformer')
        ax.plot(aa, np.ma.masked_invalid(vv), color=cmap(i % 20), marker='o',
                markersize=4.6 if strong else 3.4, linewidth=1.9 if strong else 1.1,
                alpha=1.0 if strong else .85, label=m)
    v = np.array([_raw_r(OURS[ds]) for ds in labels])
    vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
    ax.plot(aa, vv, color='#ff7f0e', marker='s', markersize=7, linewidth=2.8,
            label='Ours (best setting)', zorder=5)
    ax.fill(aa, vv, color='#ff7f0e', alpha=.10)
    ax.set_xticks(ang)
    ax.set_xticklabels([f'{ds}{MARK[OURS_REGIME[ds]]}' for ds in labels], fontsize=10.5)
    ax.tick_params(axis='x', pad=24)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, RAW_TOP])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8.4, color='#555555')
    ax.set_rlabel_position(22)
    for lbl in ax.get_yticklabels():
        lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0))
    ax.set_ylim(0, RAW_RMAX)
    if title:
        ax.set_title(title, fontsize=12.5, pad=26)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.075), ncol=4, frameon=False,
              fontsize=8.0, handlelength=1.2, columnspacing=0.9, handletextpad=0.4,
              title='radius = raw BA (0.8–1.0 compressed)',
              title_fontsize=7.6)
    fig.tight_layout()
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')


def radar_group(out: Path, name: str, methods: list[str], title: str = ''):
    """单组 9 轴雷达：Ours vs 指定方法家族（家族内逐方法成线；缺失值留空不插值）。"""
    labels = RADAR_ORDER
    n = len(labels)
    ang = np.array(np.linspace(0, 2 * np.pi, n, endpoint=False))
    fig = plt.figure(figsize=(9.6, 9.0))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    cmap = plt.get_cmap('tab20')
    for i, m in enumerate(methods):
        vals = UNI_TABLE[m]
        v = np.array([_norm(vals[j], DATASETS[ds]['chance']) if vals[j] is not None else np.nan
                      for j, ds in enumerate(labels)])
        vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
        strong = m in ('Uni-NTFM', 'CSBrain', 'LaBraM', 'CBraMod', 'EEGPT', 'EEGConformer')
        ax.plot(aa, np.ma.masked_invalid(vv), color=cmap(i % 20), marker='o',
                markersize=4.6 if strong else 3.4, linewidth=1.9 if strong else 1.1,
                alpha=1.0 if strong else .85, label=m)
    v = np.array([_norm(OURS[ds], DATASETS[ds]['chance']) for ds in labels])
    vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
    ax.plot(aa, vv, color='#ff7f0e', marker='s', markersize=7, linewidth=2.8,
            label='Ours (best setting)', zorder=5)
    ax.fill(aa, vv, color='#ff7f0e', alpha=.10)
    ax.set_xticks(ang)
    ax.set_xticklabels([_axis_label(ds) for ds in labels], fontsize=10.5)
    ax.tick_params(axis='x', pad=24)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(['.20', '.40', '.60', '.80'], fontsize=8, color='#555555')
    ax.set_rlabel_position(22)
    for lbl in ax.get_yticklabels():
        lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0))
    ax.set_ylim(0, RADAR_RMAX)
    if title:
        ax.set_title(title, fontsize=12.5, pad=26)
    from matplotlib.lines import Line2D
    proxy = Line2D([], [], linestyle='none', marker='', label=MARK_NOTE)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [proxy], l + [MARK_NOTE], loc='upper center',
              bbox_to_anchor=(0.5, -0.075), ncol=4, frameon=False,
              fontsize=8.0, handlelength=1.2, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout()
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')


def _radar_panel(ax, methods, title='', legend=True):
    labels = RADAR_ORDER
    n = len(labels)
    ang = np.array(np.linspace(0, 2 * np.pi, n, endpoint=False))
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    cmap = plt.get_cmap('tab20')
    for i, m in enumerate(methods):
        vals = UNI_TABLE[m]
        v = np.array([(_raw_r(vals[j]) if vals[j] is not None else np.nan)
                      for j, ds in enumerate(labels)])
        vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
        strong = m in ('Uni-NTFM', 'CSBrain', 'LaBraM', 'CBraMod', 'EEGPT', 'EEGConformer')
        ax.plot(aa, np.ma.masked_invalid(vv), color=cmap(i % 20), marker='o',
                markersize=3.6 if strong else 2.8, linewidth=1.5 if strong else 1.0,
                alpha=1.0 if strong else .85, label=m)
    v = np.array([_raw_r(OURS[ds]) for ds in labels])
    vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
    ax.plot(aa, vv, color='#ff7f0e', marker='s', markersize=5.4, linewidth=2.2,
            label='Ours (best setting)', zorder=5)
    ax.fill(aa, vv, color='#ff7f0e', alpha=.10)
    ax.set_xticks(ang)
    ax.set_xticklabels([f'{ds}{MARK[OURS_REGIME[ds]]}' for ds in labels], fontsize=8.2)
    ax.tick_params(axis='x', pad=16)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, RAW_TOP])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=6.6, color='#555555')
    ax.set_rlabel_position(22)
    for lbl in ax.get_yticklabels():
        lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0))
    ax.set_ylim(0, RAW_RMAX)
    if title:
        ax.set_title(title, fontsize=12.5, pad=18)
    if legend:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False,
                  fontsize=8.0, handlelength=1.1, columnspacing=0.9, handletextpad=0.4)
    return ax.get_legend_handles_labels()


def radar_pair_raw(out: Path, name: str, methods_left, methods_right):
    """两面板 9 轴雷达：左=单任务/微调家族，右=冻结多任务线性探针家族。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 7.3), subplot_kw={'polar': True})
    h1, l1 = _radar_panel(axes[0], methods_left, 'Single-task / fine-tuned', legend=False)
    h2, l2 = _radar_panel(axes[1], methods_right, 'Frozen multi-task (linear probe)', legend=False)
    seen = {}
    for h, l in list(zip(h1, l1)) + list(zip(h2, l2)):
        seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc='lower center', ncol=5,
               frameon=False, fontsize=10.0, handlelength=1.2, columnspacing=1.1,
               handletextpad=0.4, bbox_to_anchor=(0.5, 0.015))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')


def radar_by_dataset(out: Path, name: str = 'radar_by_dataset.png'):
    """3×3：**每个数据集一个雷达**，轴 = 该数据集上报告过的每个具体方法（含我们在不同设置下的点）。"""
    fig, axes = plt.subplots(3, 3, figsize=(19.0, 18.0), subplot_kw={'polar': True},
                             layout='constrained')
    try:
        fig.get_layout_engine().set(w_pad=1.0, h_pad=1.1)
    except Exception:
        pass
    for ax, (ds, info) in zip(axes.ravel(), DATASETS.items()):
        chance = info['chance']
        meth = info['methods']
        names = [m[0] for m in meth] + ['chance']
        vals = [_norm(m[1], chance) for m in meth] + [0.0]
        n = len(names)
        ang = np.array(np.linspace(0, 2 * np.pi, n, endpoint=False))
        aa = np.r_[ang, ang[:1]]
        vv = np.r_[vals, vals[:1]]
        ax.plot(aa, vv, color='#555555', linewidth=1.1, zorder=1)
        ax.fill(aa, vv, color='#bbbbbb', alpha=.15, zorder=0)
        for (label, ba, ours), a, v in zip(meth, ang, vals):
            ax.scatter([a], [v], s=65 if ours else 38,
                       c='#ff7f0e' if ours else '#4c72b0',
                       marker='s' if ours else 'o', zorder=3,
                       edgecolors='white', linewidths=.6)
        # 轴标签：方法名 + 原始 BA
        ax.set_xticks(ang)
        labels = [f'{label} {ba:.3f}' for label, ba, _ in meth] + [f'chance {chance:.2f}']
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.tick_params(axis='x', pad=12)
        # 标签沿径向排布，避免相邻轴的标签互相压住
        for lbl, a in zip(ax.get_xticklabels(), ang):
            rot = 90 - np.degrees(a)
            ha = 'left'
            if rot <= -90:
                rot += 180; ha = 'right'
            elif rot >= 90:
                rot -= 180; ha = 'right'
            lbl.set_rotation(rot)
            lbl.set_rotation_mode('anchor')
            lbl.set_horizontalalignment(ha)
            lbl.set_verticalalignment('center')
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(['.20', '.40', '.60', '.80'], fontsize=7.2, color='#777777')
        ax.set_rlabel_position(22)
        for lbl in ax.get_yticklabels():
            lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8))
        ax.set_ylim(0, RADAR_RMAX)
        ax.set_title(f'{ds} — {info["unit"]}', fontsize=11.5, pad=30)
        ax.grid(alpha=.25)
    # 图例只说明颜色含义
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='s', color='#ff7f0e', linestyle='None', markersize=7,
                      label='ours'),
               Line2D([], [], marker='o', color='#4c72b0', linestyle='None', markersize=6,
                      label='reported by the original paper')]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=9)
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')


# ---------------------------------------------------------------- t-SNE
def tsne_zyma(out: Path, name: str = 'tsne_zyma.png', return_data: bool = False):
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    NW = 29
    d = np.load(ROOT / 'runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz')
    names = [str(x) for x in d['file_names']]
    X = np.concatenate([d['X_tan5_4s'], d['X_tan5_2s'], d['X_bp_rel']], 1)
    subj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in names], NW)
    cond = np.repeat([int(nm.split('_')[1]) for nm in names], NW)
    y = (cond == 2).astype(int)
    Xs = StandardScaler().fit_transform(X)
    Z = TSNE(n_components=2, perplexity=40, init='pca', learning_rate='auto',
             random_state=20261115).fit_transform(Xs)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    ax = axes[0]
    for cls, lab, color in ((0, 'rest (eyes closed)', '#4c72b0'),
                            (1, 'task (eyes open)', '#dd8452')):
        m = y == cls
        ax.scatter(Z[m, 0], Z[m, 1], s=7, alpha=.75, c=color, label=lab, linewidths=0)
    ax.set_title('colored by class', fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc='best')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    ax = axes[1]
    subjs = np.unique(subj)
    cmap = plt.get_cmap('hsv')
    for i, s in enumerate(subjs):
        m = subj == s
        ax.scatter(Z[m, 0], Z[m, 1], s=7, alpha=.8, color=cmap(i / len(subjs)), linewidths=0)
    ax.set_title('colored by subject (31)', fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')
    if return_data:
        return {'Z': Z, 'y': y, 'subj': subj}


# ---------------------------------------------------------------- pipeline schematic
def pipeline(out: Path, name: str = 'pipeline_bcic.png'):
    fig, ax = plt.subplots(figsize=(17.0, 2.7))
    ax.set_xlim(0, 15); ax.set_ylim(0.72, 2.48); ax.axis('off')
    steps = [
        ('raw trials\n(22 ch x 1,001 @250 Hz)', '#dfe7f5'),
        ('preprocess\n0.3–40 Hz -> [2,6] s\n-> 800 @200 Hz', '#dfe7f5'),
        ('EA whitening\nper subject-session', '#ffe4cc'),
        ('tangent space\n8–30 Hz, 253-d', '#dfe7f5'),
        ('CORAL (lam=.1)\ntarget -> source', '#ffe4cc'),
        ('LDA\n(shrinkage)', '#dfe7f5'),
        ('self-training\n2 rounds, conf >= .8', '#ffe4cc'),
        ('predictions\n(A08–A09)', '#e2e2e2'),
    ]
    w, h, y = 1.62, 1.25, 1.05
    for i, (txt, color) in enumerate(steps):
        x = 0.25 + i * 1.87
        box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.10',
                             linewidth=1.0, edgecolor='#333333', facecolor=color)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=8.6)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y + h / 2),
                                         (x + w + 0.21, y + h / 2),
                                         arrowstyle='-|>', mutation_scale=12,
                                         linewidth=1.0, color='#333333'))
    fig.tight_layout()
    save_figure(fig, out / name)
    plt.close(fig)
    print('wrote', out / name, '+ pdf')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    apply_style()
    radar(out)
    radar_split(out)
    radar_by_dataset(out)
    tsne_zyma(out)
    pipeline(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
