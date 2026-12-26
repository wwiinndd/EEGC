#!/usr/bin/env python3
"""Double-column figure set with enlarged fonts and tight spacing."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path as P

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.plot_style import resolve_times_font
import tools.paper_figures as pf

OUT = ROOT / 'output/double-column'
OUT.mkdir(parents=True, exist_ok=True)
MET = ROOT / 'data' / 'metrics-full'
ABL = ROOT / 'data' / 'ablation' / 'cost_accuracy.json'
SRC = ROOT / 'output' / 'regen'
FONT = resolve_times_font()
plt.rcParams.update({
    'font.family':'serif','font.serif':[FONT,'DejaVu Serif'],'mathtext.fontset':'stix',
    'font.size':12,'axes.titlesize':13,'axes.labelsize':12,
    'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':10,
    'axes.linewidth':.9,'axes.grid':True,'grid.alpha':.25,'grid.linewidth':.6,
    'axes.spines.top':False,'axes.spines.right':False,
    'savefig.dpi':300,'savefig.bbox':'tight',
})
BLUE='#2b6cb0'; ORANGE='#dd6b20'; GRAY='#718096'; RED='#c53030'
def save(fig,name):
    fig.savefig(OUT/f'{name}.png'); fig.savefig(OUT/f'{name}.pdf'); plt.close(fig); print('wrote',name)

def model_params():
    rows=[('ours (linear/LDA)',(3.82e2,3.992e3),'ours','382–3,992'),
          ('ours (tree ensemble)',(2.2e4,1.1e5),'ours2','2.2e4–1.1e5'),
          ('EEGNet',3e3,'task','3k'),('EEGConformer',5.5e5,'task','.55M'),
          ('SPaRCNet',7.9e5,'task','.79M'),('BIOT',3.2e6,'found','3.2M'),
          ('CBraMod',4.0e6,'found','4.0M'),('CSBrain',4.9e6,'found','4.9M'),
          ('LaBraM-Base',5.8e6,'found','5.8M'),('EEGPT',2.5e7,'found','25M'),
          ('LaBraM-Large',4.6e7,'found','46M'),('REVE',7.2e7,'found','72M'),
          ('Uni-NTFM',1.9e9,'found','1.9B')]
    cols={'ours':ORANGE,'ours2':'#f2b98c','task':'#7fa6c9','found':'#6c8e7b'}
    rows=sorted(rows,key=lambda r:r[1] if not isinstance(r[1],tuple) else r[1][1])
    fig,ax=plt.subplots(figsize=(9.2,4.8))
    for y,(label,p,kind,note) in enumerate(rows):
        if kind in ('ours','ours2'):
            lo,hi=p; ax.hlines(y,lo,hi,color=cols[kind],lw=8,zorder=3)
            ax.annotate(note,xy=(hi,y),xytext=(6,0),textcoords='offset points',va='center',fontsize=10)
        else:
            ax.plot([p],[y],'o',ms=7,color=cols[kind],zorder=3)
            ax.annotate(note,xy=(p,y),xytext=(6,0),textcoords='offset points',va='center',fontsize=10)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=11)
    ax.set_xscale('log'); ax.set_xlim(20,1.2e10)
    ax.set_xlabel('Learned parameters / tree nodes (log)')
    handles=[Line2D([],[],color=ORANGE,lw=7,label='ours, linear'),
             Line2D([],[],color='#f2b98c',lw=7,label='ours, tree'),
             Line2D([],[],marker='o',ls='',color='#7fa6c9',label='task-specific'),
             Line2D([],[],marker='o',ls='',color='#6c8e7b',label='pretrained')]
    ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.14),ncol=4,frameon=False,fontsize=10)
    fig.tight_layout(); save(fig,'model-params')

def time_cost():
    ds=[('SEED',.05),('Zyma',.25),('ADFTD',.26),('HMC',1.25),('BCIC-IV-2a',1.77),('TUAB',1.79),('TUEV',2.46)]
    pre=[('ours',0,'0 h'),('LaBraM',2500,'2,500 h'),('CBraMod',9000,'9,000 h'),('CSBrain',9000,'9,000 h'),('Uni-NTFM',28000,'28,000 h'),('REVE',61415,'61,415 h')]
    fig,(a1,a2)=plt.subplots(1,2,figsize=(10.0,4.0),gridspec_kw={'width_ratios':[1.05,1]})
    for y,(name,h) in enumerate(ds):
        a1.plot([h],[y],'o',ms=6,color=ORANGE); a1.annotate(f'{h:.2f} h',xy=(h*1.22,y),va='center',fontsize=9)
    a1.set_yticks(range(len(ds))); a1.set_yticklabels([d[0] for d in ds],fontsize=10)
    a1.set_xscale('log'); a1.set_xlim(.03,12); a1.set_xticks([.05,.1,.5,1,5]); a1.set_xticklabels(['.05','.1','.5','1','5'])
    a1.set_xlabel('wall-clock of all runs (h, log)'); a1.set_title('(a) experiments, single CPU',fontsize=11); a1.grid(axis='x',alpha=.25)
    for y,(name,h,lab) in enumerate(pre):
        if h==0:
            a2.plot([12],[y],'o',ms=5.5,color=ORANGE); a2.annotate(lab,xy=(16,y),va='center',fontsize=9,color=ORANGE)
        else:
            a2.plot([h],[y],'o',ms=6,color='#4a4a4a'); a2.annotate(lab,xy=(h*1.3,y),va='center',fontsize=9)
    a2.set_yticks(range(len(pre))); a2.set_yticklabels([p[0] for p in pre],fontsize=10)
    a2.set_xscale('log'); a2.set_xlim(8,3e5); a2.set_xlabel('pretraining EEG hours (log)')
    a2.set_title('(b) pretraining scale',fontsize=11); a2.grid(axis='x',alpha=.25)
    fig.tight_layout(w_pad=2.2); save(fig,'time-cost')

def ablation():
    d=json.loads(ABL.read_text()); fig,axes=plt.subplots(1,2,figsize=(10.0,4.0))
    for ax,ds in zip(axes,['SEED','TUSL']):
        c=d[ds]; rows=c['rows']; x=[r[0] for r in rows]; y=[r[1] for r in rows]; e=[r[2] for r in rows]
        ax.errorbar(x,y,yerr=e,fmt='-o',ms=3.2,lw=1.2,capsize=2,color=BLUE,label='random subset')
        ax.scatter([c['nK']],[c['K']],marker='*',s=140,color=ORANGE,zorder=5,label='K')
        ax.scatter([c['nG']],[c['G']],marker='s',s=55,color='#38a169',zorder=5,label='G')
        ax.scatter([1],[c['Fixed']],marker='D',s=45,color=RED,zorder=5,label='Fixed')
        ax.axhline(c['Oracle'],ls='--',c=GRAY,lw=1,label='Oracle')
        ax.set_xscale('log'); ax.set_xlabel('#plans evaluated (log)'); ax.set_ylabel('BA (fold mean)')
        ax.set_title(ds,fontsize=11); ax.set_ylim(.4,1.0)
    axes[0].legend(fontsize=8.5,loc='lower right',frameon=False,ncol=2)
    fig.tight_layout(w_pad=2.2); save(fig,'ablation-cost')

def audit():
    src=[('Final results',3,6),('Role objects',2,3),('Sup./void',3,4)]
    cat=[('Role gate',2,3),('Process audit',6,10)]
    root=[('Role gate',2,3),('Process audit',6,7),('Known escape',0,0)]
    fig,axes=plt.subplots(1,3,figsize=(11.0,3.6))
    for ax,data,title in zip(axes,[src,cat,root],['A. By source','B. By catcher','C. Root causes']):
        labels=[x[0] for x in data]; mi=[x[1] for x in data]; ma=[x[2] for x in data]; y=np.arange(len(labels))
        ax.barh(y,mi,color='#90cdf4',label='Minor'); ax.barh(y,ma,left=mi,color=BLUE,label='Major')
        for i,(a,b) in enumerate(zip(mi,ma)): ax.text(a+b+.2,i,str(a+b),va='center',fontsize=9)
        ax.set_yticks(y); ax.set_yticklabels(labels,fontsize=9.5); ax.invert_yaxis(); ax.set_title(title,fontsize=10.5); ax.set_xlabel('count')
    h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=9.5,bbox_to_anchor=(.5,-.02))
    fig.tight_layout(rect=[0,.05,1,1],w_pad=1.8); save(fig,'audit-errors')

DS=[('tuab','TUAB'),('tuev','TUEV'),('seed','SEED'),('tdbrain','TDBrain'),('adftd','ADFTD'),('bcic','BCIC-IV-2a'),('zyma','Workload'),('hmc','HMC'),('tusl','TUSL')]
def load(ds): return json.loads((MET/ds/'metrics.json').read_text())
def recall():
    rows=[]
    for key,name in DS:
        d=load(key); rec=list(d['per_class_recall'].values()); cm=d['confusion_matrix']; tot=sum(sum(r) for r in cm)
        rows.append((name,min(rec),max(rec),max(sum(r) for r in cm)/tot))
    fig,ax=plt.subplots(figsize=(8.2,4.2))
    for y,(name,lo,hi,maj) in enumerate(rows):
        ax.hlines(y,lo,hi,color=BLUE,lw=2.8); ax.plot([lo,hi],[y,y],'|',color=BLUE,ms=9,mew=1.8)
        ax.plot([maj],[y],'o',color=ORANGE,ms=4); ax.text(1.02,y,f'{lo:.2f}–{hi:.2f}',va='center',fontsize=9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=10)
    ax.set_xlim(0,1.14); ax.set_xlabel('per-class recall'); ax.axvline(.5,color=GRAY,ls=':',lw=.8)
    ax.scatter([],[],color=ORANGE,label='majority fraction'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,fontsize=9,frameon=False)
    fig.tight_layout(); save(fig,'recall-range')

def calibration():
    xs=[];ys=[];labs=[]
    for key,name in DS:
        d=load(key); auc=d.get('auc'); ece=d.get('ece')
        if auc is None or ece is None: continue
        xs.append(auc);ys.append(ece);labs.append(name)
    fig,ax=plt.subplots(figsize=(7.2,4.2)); ax.scatter(xs,ys,s=50,color=BLUE,zorder=3)
    offsets={'TUAB':(-45,7),'TUEV':(-45,-13),'HMC':(8,7),'SEED':(7,5),'TDBrain':(7,5),'ADFTD':(-45,5),'Workload':(-48,5),'BCIC-IV-2a':(-52,5)}
    for x,y,lab in zip(xs,ys,labs):
        dx,dy=offsets.get(lab,(6,5)); ax.annotate(lab,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=9.5,arrowprops=dict(arrowstyle='-',lw=.5,color=GRAY,shrinkA=1,shrinkB=1.5))
    ax.set_xlabel('AUC'); ax.set_ylabel('ECE'); ax.set_xlim(.78,.95); ax.set_ylim(0,.21)
    fig.tight_layout(); save(fig,'calibration')

def copy_masters():
    for name in ('radar-pair','confusion'):
        for ext in ('png','pdf'):
            src=SRC/f'{name}.{ext}'
            if src.exists(): shutil.copy2(src,OUT/f'{name}.{ext}'); print('copied',name,ext)
if __name__=='__main__':
    model_params(); time_cost(); ablation(); audit(); recall(); calibration(); copy_masters()
    print('done ->',OUT)
