#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_style.py — 项目统一的图表样式与多面板模板。

标准化契约（所有项目图表都走这里）：
  - 字体：DejaVu Sans；标题 12 / 轴标签 11 / 刻度 9 / 图例 10；
  - 图例：**统一放在图顶部居中、无边框**（`loc='upper center'`，`bbox_to_anchor=(0.5, 1.02)`）；
  - 网格：浅网格（alpha .3），去掉上/右边框；
  - 面板：等宽、共享 x 轴、每面板自己的 y 轴；共享 x 轴标签放在图底部居中；
  - 配色/标记：`SERIES` 词表固定（zero_shot=蓝圆、transductive=橙方、single=蓝圆）；
  - DPI 150，`bbox_inches='tight'`。

用法：
    from tools.plot_style import standard_grid
    standard_grid(panels, 'out.png', supxlabel='fraction of available training data')
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# 字体要求：Times 系。优先级：Times New Roman > Nimbus Roman（URW Times 克隆）> Liberation Serif。
# 把 TimesNewRoman*.ttf 放进 assets/fonts/ 后会被自动注册并优先使用。
FONT_CHAIN = ['Times New Roman', 'Nimbus Roman', 'Liberation Serif', 'DejaVu Serif']
_FONT_CACHE: str | None = None


def resolve_times_font() -> str:
    """返回实际可用的 Times 系字体名；同时把 assets/fonts/ 下的字体注册给 matplotlib。"""
    global _FONT_CACHE
    if _FONT_CACHE:
        return _FONT_CACHE
    from matplotlib import font_manager
    root = Path(__file__).resolve().parents[1]
    for fonts_dir in (root / 'assets/fonts', root / 'figures', root / 'fonts'):
        if not fonts_dir.is_dir():
            continue
        for f in sorted(fonts_dir.rglob('*')):
            if f.suffix.lower() in ('.ttf', '.otf', '.ttc'):
                try:
                    font_manager.fontManager.addfont(str(f))
                except Exception:
                    pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in FONT_CHAIN:
        if cand in names:
            _FONT_CACHE = cand
            return cand
    _FONT_CACHE = 'DejaVu Serif'
    return _FONT_CACHE


RC = {
    'font.family': 'serif',
    'font.serif': FONT_CHAIN,
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 10,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'lines.linewidth': 1.8,
    'lines.markersize': 5.5,
}

SERIES = {
    'zero_shot': {'color': '#1f77b4', 'marker': 'o', 'label': 'zero-shot (no target data)'},
    'transductive': {'color': '#ff7f0e', 'marker': 's', 'label': 'transductive (target unlabeled)'},
    'single': {'color': '#1f77b4', 'marker': 'o', 'label': 'single config (zero-shot)'},
}


def save_figure(fig, out_path) -> None:
    """保存 PNG，并在同目录再存一份同名 PDF（矢量）。"""
    from pathlib import Path as _P
    out = _P(out_path)
    fig.savefig(out)
    if out.suffix.lower() == '.png':
        fig.savefig(out.with_suffix('.pdf'))


def apply_style() -> None:
    fam = resolve_times_font()
    plt.rcParams.update(RC)
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = [fam] + [c for c in FONT_CHAIN if c != fam]
    print(f'[plot_style] Times-family font resolved to: {fam}')


def standard_grid(panels: list[dict], out_path: str | Path, supxlabel: str | None = None,
                  ncols: int = 3, figsize_per: tuple[float, float] = (5.2, 4.4),
                  sharex: bool = False, sharey: bool = False,
                  ylim: tuple[float, float] | None = (0.15, 0.95),
                  yticks: list[float] | None = None,
                  xlabel: str = 'training data fraction', ylabel: str = 'BA',
                  legend_loc: dict | None = None, dodge: float = 0.016) -> None:
    """多排等宽面板（默认 3 列）。

    v4：**每个面板都写自己的 x/y 轴标签与刻度数值**（不再只标最左列/最底行），
    便于单独阅读任一格；共享 y 轴范围但各自显示刻度。
    同一 x 上两条系列会左右错开 dodge，避免点与误差线重叠。
    """
    import math
    apply_style()
    n = len(panels)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows),
                             sharex=sharex, sharey=sharey, squeeze=False, layout='constrained')
    try:
        fig.get_layout_engine().set(w_pad=0.85, h_pad=0.50)
    except Exception:
        pass
    yticks = yticks or [0.2, 0.4, 0.6, 0.8]
    handles, labels = [], []
    for idx, p in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        for si, s in enumerate(p['series']):
            st = SERIES[s['style']]
            off = 0.0
            if len(p['series']) > 1:
                off = -dodge if si == 0 else dodge
            x = [v + off for v in s['x']]
            kw = dict(color=st['color'], marker=st['marker'], label=st['label'])
            if s.get('yerr') is not None:
                ax.errorbar(x, s['y'], yerr=s['yerr'], capsize=2.5, **kw)
            else:
                ax.plot(x, s['y'], **kw)
            if st['label'] not in labels:
                handles.append(plt.Line2D([], [], color=st['color'], marker=st['marker']))
                labels.append(st['label'])
        ax.set_title(p['title'])
        ax.set_xticks(p.get('xticks', [0.2, 0.4, 0.6, 0.8, 1.0]))
        ax.set_xticklabels([f'{int(round(t * 100))}%' for t in
                            p.get('xticks', [0.2, 0.4, 0.6, 0.8, 1.0])])
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlim(0.15, 1.05)          # 固定 x 范围，保证 20% 刻度在每一格都显示
        ax.set_yticks(yticks)
        ax.tick_params(labelbottom=True, labelleft=True)   # 每格都显示刻度数值
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.margins(x=0.06)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    if supxlabel:
        fig.supxlabel(supxlabel, fontsize=11)
    loc = {'loc': 'upper center', 'bbox_to_anchor': (0.5, 1.012),
           'ncol': len(labels), 'frameon': False}
    if legend_loc:
        loc.update(legend_loc)
    fig.legend(handles, labels, **loc)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out)
    plt.close(fig)
    print('plot saved', out, '+', out.with_suffix('.pdf'))
