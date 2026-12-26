#!/usr/bin/env python3
"""Redraw only data-driven figures with large fonts and compact layout.

Outputs new copies to paper/paper1/img/regen/ (does not overwrite originals).
Schematic figures (03-method/*.png) are intentionally untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.plot_style import resolve_times_font  # noqa: E402

OUT = ROOT / 'output/regen'
OUT.mkdir(parents=True, exist_ok=True)
MET = ROOT / 'data' / 'metrics-full'
ABL = ROOT / 'data' / 'ablation' / 'cost_accuracy.json'

FONT = resolve_times_font()
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': [FONT, 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12.5,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10.5,
    'axes.linewidth': 0.9,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

BLUE = '#2b6cb0'
ORANGE = '#dd6b20'
GRAY = '#718096'
RED = '#c53030'

def save(fig, name):
    fig.savefig(OUT / f'{name}.png')
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)
    print('wrote', name)

# ---------------------------------------------------------------- radar
import tools.paper_figures as pf

def radar_pair():
    labels = pf.RADAR_ORDER
    n = len(labels)
    ang = np.array(np.linspace(0, 2*np.pi, n, endpoint=False))
    palette = ['#1f77b4','#2ca02c','#9467bd','#d62728','#8c564b','#e377c2',
               '#7f7f7f','#bcbd22','#17becf','#aec7e8','#98df8a','#c5b0d5','#ffbb78']
    markers = ['o','s','^','D','v','p','*','X','<','>','h','P','8']
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 7.3), subplot_kw={'polar': True})
    handles = {}
    for ax, methods, title in [
        (axes[0], pf.GROUP_SINGLE_TASK, 'Single-task / fine-tuned'),
        (axes[1], pf.GROUP_MULTITASK, 'Frozen multi-task (linear probe)')]:
        ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
        for i, m in enumerate(methods):
            vals = pf.UNI_TABLE[m]
            v = np.array([(pf._raw_r(vals[j]) if vals[j] is not None else np.nan)
                          for j, ds in enumerate(labels)])
            vv = np.r_[v, v[:1]]; aa = np.r_[ang, ang[:1]]
            strong = m in ('Uni-NTFM','CSBrain','LaBraM','CBraMod','EEGPT','EEGConformer')
            h, = ax.plot(aa, np.ma.masked_invalid(vv), color=palette[i % len(palette)],
                         marker=markers[i % len(markers)], markersize=4.2 if strong else 3.4,
                         linewidth=1.7 if strong else 1.1, alpha=.95, label=m,
                         zorder=3)
            handles[m] = h
        ours = np.array([pf._raw_r(pf.OURS[d]) for d in labels])
        vv = np.r_[ours, ours[:1]]; aa = np.r_[ang, ang[:1]]
        h, = ax.plot(aa, vv, color='#ff7f0e', marker='s', markersize=6.5,
                     linewidth=3.0, label='Ours (best setting)', zorder=6)
        ax.fill(aa, vv, color='#ff7f0e', alpha=.10, zorder=0)
        handles['Ours (best setting)'] = h
        ax.set_xticks(ang)
        ax.set_xticklabels([f'{d}' for d in labels], fontsize=13)
        ax.tick_params(axis='x', pad=20)
        ax.set_yticks([.2,.4,.6,.8]); ax.set_yticklabels(['.2','.4','.6','.8'], fontsize=10)
        ax.set_rlabel_position(22)
        for lbl in ax.get_yticklabels():
            lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.0))
        ax.set_ylim(0, pf.RAW_RMAX)
        ax.set_title(title, fontsize=14, pad=18)
    fig.legend(list(handles.values()), list(handles.keys()), loc='lower center',
               ncol=5, frameon=False, fontsize=9.5, handlelength=1.4,
               columnspacing=1.0, handletextpad=.5, bbox_to_anchor=(.5,.118))
    fig.tight_layout(rect=(0,.14,1,1), w_pad=5.0)
    save(fig, 'radar-pair')

# ---------------------------------------------------------------- params
def model_params():
    rows = [
        ('ours (linear/LDA)', (3.82e2, 3.992e3), 'ours', '382–3,992'),
        ('ours (tree ensemble)', (2.2e4, 1.1e5), 'ours2', '2.2e4–1.1e5 nodes'),
        ('EEGNet', 3e3, 'task', '3k'), ('EEGConformer', 5.5e5, 'task', '.55M'),
        ('SPaRCNet', 7.9e5, 'task', '.79M'), ('BIOT', 3.2e6, 'found', '3.2M'),
        ('CBraMod', 4.0e6, 'found', '4.0M'), ('CSBrain', 4.9e6, 'found', '4.9M'),
        ('LaBraM-Base', 5.8e6, 'found', '5.8M'), ('EEGPT', 2.5e7, 'found', '25M'),
        ('LaBraM-Large', 4.6e7, 'found', '46M'), ('REVE', 7.2e7, 'found', '72M'),
        ('Uni-NTFM', 1.9e9, 'found', '1.9B'),
    ]
    cols = {'ours':ORANGE, 'ours2':'#f2b98c', 'task':'#7fa6c9', 'found':'#6c8e7b'}
    rows = sorted(rows, key=lambda r: r[1] if not isinstance(r[1], tuple) else r[1][1])
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for y, (label, p, kind, note) in enumerate(rows):
        if kind in ('ours','ours2'):
            lo, hi = p; ax.hlines(y, lo, hi, color=cols[kind], lw=8, alpha=.95, zorder=3)
            ax.annotate(note, xy=(hi*1.35, y), va='center', fontsize=10, color='#333')
        else:
            ax.plot([p],[y], 'o', ms=8, color=cols[kind], zorder=3)
            ax.annotate(note, xy=(p*1.35, y), va='center', fontsize=10, color='#333')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
    ax.set_xscale('log'); ax.set_xlim(20, 1.2e10)
    ax.set_xlabel('Learned parameters / tree nodes (log scale)')
    ax.grid(axis='x', alpha=.25)
    handles = [Line2D([],[],color=ORANGE,lw=7,label='ours, linear (params)'),
               Line2D([],[],color='#f2b98c',lw=7,label='ours, tree (nodes)'),
               Line2D([],[],marker='o',ls='',color='#7fa6c9',label='task-specific'),
               Line2D([],[],marker='o',ls='',color='#6c8e7b',label='pretrained')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,1.14), ncol=2,
              frameon=False, fontsize=9.5)
    fig.tight_layout()
    save(fig, 'model-params')

# ---------------------------------------------------------------- time
def time_cost():
    ds = [('SEED',0.05),('Zyma',0.25),('ADFTD',0.26),('HMC',1.25),
          ('BCIC-IV-2a',1.77),('TUAB',1.79),('TUEV',2.46)]
    pre = [('ours',0,'0 h'),('LaBraM',2500,'2,500 h'),('CBraMod',9000,'9,000 h'),
           ('CSBrain',9000,'9,000 h'),('Uni-NTFM',28000,'28,000 h'),('REVE',61415,'61,415 h')]
    fig, (a1,a2) = plt.subplots(1,2, figsize=(9.6,3.6), gridspec_kw={'width_ratios':[1.05,1]})
    for y,(name,h) in enumerate(ds):
        a1.plot([h],[y],'o',ms=8,color=ORANGE,zorder=3)
        a1.annotate(f'{h:.2f} h', xy=(h*1.2,y), va='center', fontsize=9.5)
    a1.set_yticks(range(len(ds))); a1.set_yticklabels([d[0] for d in ds], fontsize=10)
    a1.set_xscale('log'); a1.set_xlim(.03,12); a1.set_xticks([.05,.1,.5,1,5])
    a1.set_xticklabels(['.05','.1','.5','1','5'])
    a1.set_xlabel('wall-clock of all runs (h, log)')
    a1.set_title('(a) experiments, single CPU', fontsize=11, pad=5)
    a1.grid(axis='x', alpha=.25)
    for y,(name,h,lab) in enumerate(pre):
        if h==0:
            a2.plot([12],[y],'o',ms=7,color=ORANGE,zorder=3)
            a2.annotate(lab, xy=(16,y), va='center', fontsize=9, color=ORANGE)
        else:
            a2.plot([h],[y],'o',ms=8,color='#4a4a4a',zorder=3)
            a2.annotate(lab, xy=(h*1.25,y), va='center', fontsize=9)
    a2.set_yticks(range(len(pre))); a2.set_yticklabels([p[0] for p in pre], fontsize=10)
    a2.set_xscale('log'); a2.set_xlim(8,3e5)
    a2.set_xlabel('pretraining EEG hours (log)')
    a2.set_title('(b) pretraining scale', fontsize=11, pad=5)
    a2.grid(axis='x', alpha=.25)
    fig.tight_layout(w_pad=2.5)
    save(fig, 'time-cost')

# ---------------------------------------------------------------- ablation
def ablation():
    d = json.loads(ABL.read_text())
    fig, axes = plt.subplots(1,2, figsize=(9.8,3.6), sharey=False)
    for ax, ds in zip(axes, ['SEED','TUSL']):
        c = d[ds]; rows = c['rows']
        x=[r[0] for r in rows]; y=[r[1] for r in rows]; e=[r[2] for r in rows]
        ax.errorbar(x,y,yerr=e,fmt='-o',ms=4,lw=1.4,capsize=2.5,color=BLUE,label='random subset')
        ax.scatter([c['nK']],[c['K']],marker='*',s=180,color=ORANGE,zorder=5,label='K')
        ax.scatter([c['nG']],[c['G']],marker='s',s=70,color='#38a169',zorder=5,label='G')
        ax.scatter([1],[c['Fixed']],marker='D',s=55,color=RED,zorder=5,label='Fixed')
        ax.axhline(c['Oracle'],ls='--',c=GRAY,lw=1,label='Oracle')
        ax.set_xscale('log'); ax.set_xlabel('#plans evaluated (log)')
        ax.set_ylabel('BA (fold mean)'); ax.set_title(ds, fontsize=12)
        ax.set_ylim(.4,1.0)
    axes[0].legend(fontsize=8.5, loc='lower right', frameon=False, ncol=2)
    fig.tight_layout(w_pad=2.0)
    save(fig, 'ablation-cost')

# ---------------------------------------------------------------- audit
def audit():
    src = [('Final results',3,6),('Role objects',2,3),('Sup./void',3,4)]
    cat = [('Role gate',2,3),('Process audit',6,10)]
    root = [('Role gate',2,3),('Process audit',6,7),('Known escape',0,0)]
    fig, axes = plt.subplots(1,3, figsize=(10.6,3.2))
    for ax, data, title in zip(axes, [src,cat,root], ['A. By source','B. By catcher','C. Root causes']):
        labels=[x[0] for x in data]; mi=[x[1] for x in data]; ma=[x[2] for x in data]
        y=np.arange(len(labels))
        ax.barh(y,mi,color='#90cdf4',label='Minor')
        ax.barh(y,ma,left=mi,color=BLUE,label='Major')
        for i,(a,b) in enumerate(zip(mi,ma)):
            ax.text(a+b+.2,i,f'{a+b}',va='center',fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels(labels,fontsize=10); ax.invert_yaxis()
        ax.set_title(title,fontsize=11); ax.set_xlabel('count')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(.5,-.02))
    fig.tight_layout(rect=[0,0.06,1,1], w_pad=1.6)
    save(fig, 'audit-errors')

# ---------------------------------------------------------------- recall/calibration/confusion
DS = [('tuab','TUAB'),('tuev','TUEV'),('seed','SEED'),('tdbrain','TDBrain'),
      ('adftd','ADFTD'),('bcic','BCIC-IV-2a'),('zyma','Workload'),('hmc','HMC'),('tusl','TUSL')]

def load(ds):
    return json.loads((MET/ds/'metrics.json').read_text())

def recall_range():
    rows=[]
    for key,name in DS:
        d=load(key); rec=list(d['per_class_recall'].values())
        cm=d['confusion_matrix']; tot=sum(sum(r) for r in cm)
        maj=max(sum(r) for r in cm)/tot
        rows.append((name,min(rec),max(rec),maj))
    fig, ax = plt.subplots(figsize=(6.2,4.2))
    for y,(name,lo,hi,maj) in enumerate(rows):
        ax.hlines(y,lo,hi,color=BLUE,lw=3,alpha=.75)
        ax.plot([lo,hi],[y,y],'|',color=BLUE,ms=12,mew=2)
        ax.plot([maj],[y],'o',color=ORANGE,ms=5,zorder=4)
        ax.text(1.02,y,f'{lo:.2f}–{hi:.2f}',va='center',fontsize=9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=10)
    ax.set_xlim(0,1.14); ax.set_xlabel('per-class recall')
    ax.axvline(.5,color=GRAY,ls=':',lw=1)
    ax.scatter([],[],color=ORANGE,label='majority fraction')
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.12), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, 'recall-range')

def calibration():
    xs=[]; ys=[]; labs=[]
    for key,name in DS:
        d=load(key); auc=d.get('auc'); ece=d.get('ece')
        if auc is None or ece is None: continue
        xs.append(auc); ys.append(ece); labs.append(name)
    fig, ax = plt.subplots(figsize=(5.2,3.8))
    ax.scatter(xs,ys,s=55,color=BLUE,zorder=3)
    offsets = {'TUAB':(-58,8), 'TUEV':(-58,-14), 'HMC':(10,8), 'SEED':(8,6),
               'TDBrain':(8,6), 'ADFTD':(-52,6), 'Workload':(-58,6), 'BCIC-IV-2a':(-68,6)}
    for x,y,lab in zip(xs,ys,labs):
        dx,dy = offsets.get(lab,(6,6))
        ax.annotate(lab, (x,y), xytext=(dx,dy), textcoords='offset points', fontsize=9,
                    arrowprops=dict(arrowstyle='-', lw=.6, color='#718096', shrinkA=1, shrinkB=2))
    ax.set_xlabel('AUC'); ax.set_ylabel('ECE')
    ax.set_xlim(.78,.95); ax.set_ylim(0,.21)
    fig.tight_layout()
    save(fig, 'calibration')

def confusion():
    fig, axes = plt.subplots(3,3, figsize=(11.2,9.4))
    for ax,(key,name) in zip(axes.flat, DS):
        d=load(key); cm=np.array(d['confusion_matrix'],float)
        cm=cm/cm.sum(axis=1,keepdims=True)
        im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
        ax.set_title(name,fontsize=11)
        labels=[str(c) for c in d['class_names']]
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels,fontsize=9,rotation=30,ha='right')
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels,fontsize=9)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i,j] >= .01:
                    ax.text(j,i,f'{cm[i,j]*100:.0f}',ha='center',va='center',
                            fontsize=8.5,color='white' if cm[i,j]>.55 else '#1a202c')
    fig.tight_layout(rect=[0,0,0.9,1])
    cax=fig.add_axes([0.925,0.25,0.012,0.5])
    fig.colorbar(im,cax=cax,label='row-normalised (%)')
    save(fig, 'confusion')

if __name__ == '__main__':
    radar_pair(); model_params(); time_cost(); ablation(); audit(); recall_range(); calibration(); confusion()
    print('done ->', OUT)
