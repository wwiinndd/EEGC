#!/usr/bin/env python3
"""Single-column readable set: figures sized for ~3.5in column width."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.plot_style import resolve_times_font
import tools.paper_figures as pf

OUT = ROOT / 'output/single-column'
OUT.mkdir(parents=True, exist_ok=True)
MET = ROOT / 'data' / 'metrics-full'
ABL = ROOT / 'data' / 'ablation' / 'cost_accuracy.json'
FONT = resolve_times_font()
plt.rcParams.update({
    'font.family':'serif','font.serif':[FONT,'DejaVu Serif'],'mathtext.fontset':'stix',
    'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8.5,
    'ytick.labelsize':8.5,'legend.fontsize':7.2,'axes.linewidth':.8,
    'axes.grid':True,'grid.alpha':.25,'grid.linewidth':.5,
    'axes.spines.top':False,'axes.spines.right':False,
    'savefig.dpi':300,'savefig.bbox':'tight',
})
BLUE='#2b6cb0'; ORANGE='#dd6b20'; GRAY='#718096'; RED='#c53030'
def save(fig,name):
    fig.savefig(OUT/f'{name}.png'); fig.savefig(OUT/f'{name}.pdf'); plt.close(fig); print('wrote',name)

# radar: one family per figure, all methods
def radar_single(methods, title, name, figsize, legend_cols=2):
    labels=pf.RADAR_ORDER; n=len(labels); ang=np.linspace(0,2*np.pi,n,endpoint=False)
    palette=['#1f77b4','#2ca02c','#9467bd','#d62728','#8c564b','#e377c2','#7f7f7f',
             '#bcbd22','#17becf','#aec7e8','#98df8a','#c5b0d5','#ffbb78']
    markers=['o','s','^','D','v','p','*','X','<','>','h','P','8']
    fig,ax=plt.subplots(figsize=figsize,subplot_kw={'polar':True})
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    for i,m in enumerate(methods):
        v=np.array([(pf._raw_r(x) if x is not None else np.nan) for x in pf.UNI_TABLE[m]])
        vv=np.r_[v,v[:1]]; aa=np.r_[ang,ang[:1]]
        ax.plot(aa,np.ma.masked_invalid(vv),color=palette[i%len(palette)],
                marker=markers[i%len(markers)],ms=2.8,lw=.9,alpha=.95,label=m,zorder=3)
    ours=np.array([pf._raw_r(pf.OURS[d]) for d in labels])
    vv=np.r_[ours,ours[:1]]; aa=np.r_[ang,ang[:1]]
    ax.plot(aa,vv,color=ORANGE,marker='s',ms=4.5,lw=2.2,label='Ours',zorder=6)
    ax.fill(aa,vv,color=ORANGE,alpha=.08,zorder=0)
    ax.set_xticks(ang); ax.set_xticklabels(labels,fontsize=8.2); ax.tick_params(axis='x',pad=10)
    ax.set_yticks([.2,.4,.6,.8]); ax.set_yticklabels(['.2','.4','.6','.8'],fontsize=7.2)
    ax.set_rlabel_position(22); ax.set_ylim(0,pf.RAW_RMAX)
    ax.set_title(title,fontsize=10,pad=10)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.10),ncol=legend_cols,frameon=False,
              fontsize=6.4,handlelength=.9,columnspacing=.5,handletextpad=.3)
    fig.tight_layout(); save(fig,name)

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
    fig,ax=plt.subplots(figsize=(3.6,5.6))
    for y,(label,p,kind,note) in enumerate(rows):
        if kind in ('ours','ours2'):
            lo,hi=p; ax.hlines(y,lo,hi,color=cols[kind],lw=6,zorder=3)
            ax.annotate(note,xy=(hi,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=7.2)
        else:
            ax.plot([p],[y],'o',ms=5.5,color=cols[kind],zorder=3)
            ax.annotate(note,xy=(p,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=7.2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=8)
    ax.set_xscale('log'); ax.set_xlim(20,1.2e10); ax.set_xlabel('Params / nodes (log)')
    ax.legend(handles=[Line2D([],[],color=ORANGE,lw=6,label='ours, linear'),
                       Line2D([],[],color='#f2b98c',lw=6,label='ours, tree'),
                       Line2D([],[],marker='o',ls='',color='#7fa6c9',label='task-specific'),
                       Line2D([],[],marker='o',ls='',color='#6c8e7b',label='pretrained')],
              loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2,frameon=False,fontsize=6.8)
    fig.tight_layout(); save(fig,'model-params')

def time_cost():
    ds=[('SEED',.05),('Zyma',.25),('ADFTD',.26),('HMC',1.25),('BCIC-IV-2a',1.77),('TUAB',1.79),('TUEV',2.46)]
    pre=[('ours',0,'0 h'),('LaBraM',2500,'2,500 h'),('CBraMod',9000,'9,000 h'),('CSBrain',9000,'9,000 h'),('Uni-NTFM',28000,'28,000 h'),('REVE',61415,'61,415 h')]
    fig,(a1,a2)=plt.subplots(2,1,figsize=(3.6,6.2))
    for y,(name,h) in enumerate(ds):
        a1.plot([h],[y],'o',ms=5,color=ORANGE); a1.annotate(f'{h:.2f}',xy=(h*1.25,y),va='center',fontsize=6.8)
    a1.set_yticks(range(len(ds))); a1.set_yticklabels([d[0] for d in ds],fontsize=7.8)
    a1.set_xscale('log'); a1.set_xlim(.03,12); a1.set_xticks([.05,.1,.5,1,5]); a1.set_xticklabels(['.05','.1','.5','1','5'])
    a1.set_xlabel('wall-clock (h, log)'); a1.set_title('(a) experiments, single CPU',fontsize=8.5); a1.grid(axis='x',alpha=.25)
    for y,(name,h,lab) in enumerate(pre):
        if h==0:
            a2.plot([12],[y],'o',ms=5,color=ORANGE); a2.annotate(lab,xy=(16,y),va='center',fontsize=6.8,color=ORANGE)
        else:
            a2.plot([h],[y],'o',ms=5,color='#4a4a4a'); a2.annotate(lab,xy=(h*1.3,y),va='center',fontsize=6.8)
    a2.set_yticks(range(len(pre))); a2.set_yticklabels([p[0] for p in pre],fontsize=7.8)
    a2.set_xscale('log'); a2.set_xlim(8,3e5); a2.set_xlabel('pretraining hours (log)')
    a2.set_title('(b) pretraining scale',fontsize=8.5); a2.grid(axis='x',alpha=.25)
    fig.tight_layout(h_pad=1.0); save(fig,'time-cost')

def ablation():
    d=json.loads(ABL.read_text()); fig,axes=plt.subplots(2,1,figsize=(3.6,6.2))
    for ax,ds in zip(axes,['SEED','TUSL']):
        c=d[ds]; rows=c['rows']; x=[r[0] for r in rows]; y=[r[1] for r in rows]; e=[r[2] for r in rows]
        ax.errorbar(x,y,yerr=e,fmt='-o',ms=2.8,lw=1,capsize=1.8,color=BLUE,label='random')
        ax.scatter([c['nK']],[c['K']],marker='*',s=100,color=ORANGE,zorder=5,label='K')
        ax.scatter([c['nG']],[c['G']],marker='s',s=40,color='#38a169',zorder=5,label='G')
        ax.scatter([1],[c['Fixed']],marker='D',s=35,color=RED,zorder=5,label='Fixed')
        ax.axhline(c['Oracle'],ls='--',c=GRAY,lw=.8,label='Oracle')
        ax.set_xscale('log'); ax.set_xlabel('#plans (log)'); ax.set_ylabel('BA'); ax.set_title(ds,fontsize=9); ax.set_ylim(.4,1.0)
    axes[0].legend(fontsize=6.2,loc='lower right',frameon=False,ncol=2)
    fig.tight_layout(h_pad=1.0); save(fig,'ablation-cost')

def audit():
    src=[('Final results',3,6),('Role objects',2,3),('Sup./void',3,4)]
    cat=[('Role gate',2,3),('Process audit',6,10)]
    root=[('Role gate',2,3),('Process audit',6,7),('Known escape',0,0)]
    fig,axes=plt.subplots(3,1,figsize=(3.6,6.4))
    for ax,data,title in zip(axes,[src,cat,root],['A. By source','B. By catcher','C. Root causes']):
        labels=[x[0] for x in data]; mi=[x[1] for x in data]; ma=[x[2] for x in data]; y=np.arange(len(labels))
        ax.barh(y,mi,color='#90cdf4',label='Minor'); ax.barh(y,ma,left=mi,color=BLUE,label='Major')
        for i,(a,b) in enumerate(zip(mi,ma)): ax.text(a+b+.2,i,str(a+b),va='center',fontsize=7)
        ax.set_yticks(y); ax.set_yticklabels(labels,fontsize=7.8); ax.invert_yaxis(); ax.set_title(title,fontsize=8.8); ax.set_xlabel('count')
    h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=7,bbox_to_anchor=(.5,.01))
    fig.tight_layout(rect=[0,.05,1,1],h_pad=.8); save(fig,'audit-errors')

DS=[('tuab','TUAB'),('tuev','TUEV'),('seed','SEED'),('tdbrain','TDBrain'),('adftd','ADFTD'),('bcic','BCIC-IV-2a'),('zyma','Workload'),('hmc','HMC'),('tusl','TUSL')]
def load(ds): return json.loads((MET/ds/'metrics.json').read_text())
def recall():
    rows=[]
    for key,name in DS:
        d=load(key); rec=list(d['per_class_recall'].values()); cm=d['confusion_matrix']; tot=sum(sum(r) for r in cm)
        rows.append((name,min(rec),max(rec),max(sum(r) for r in cm)/tot))
    fig,ax=plt.subplots(figsize=(3.6,4.2))
    for y,(name,lo,hi,maj) in enumerate(rows):
        ax.hlines(y,lo,hi,color=BLUE,lw=2.2); ax.plot([lo,hi],[y,y],'|',color=BLUE,ms=7,mew=1.5)
        ax.plot([maj],[y],'o',color=ORANGE,ms=3.2); ax.text(1.02,y,f'{lo:.2f}–{hi:.2f}',va='center',fontsize=6.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=7.5)
    ax.set_xlim(0,1.14); ax.set_xlabel('per-class recall'); ax.axvline(.5,color=GRAY,ls=':',lw=.8)
    ax.scatter([],[],color=ORANGE,label='majority'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,fontsize=7,frameon=False)
    fig.tight_layout(); save(fig,'recall-range')

def calibration():
    xs=[];ys=[];labs=[]
    for key,name in DS:
        d=load(key); auc=d.get('auc'); ece=d.get('ece')
        if auc is None or ece is None: continue
        xs.append(auc);ys.append(ece);labs.append(name)
    fig,ax=plt.subplots(figsize=(3.6,3.8)); ax.scatter(xs,ys,s=35,color=BLUE,zorder=3)
    offsets={'TUAB':(-38,7),'TUEV':(-38,-12),'HMC':(7,7),'SEED':(6,5),'TDBrain':(6,5),'ADFTD':(-40,5),'Workload':(-42,5),'BCIC-IV-2a':(-48,5)}
    for x,y,lab in zip(xs,ys,labs):
        dx,dy=offsets.get(lab,(5,5)); ax.annotate(lab,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=6.8,arrowprops=dict(arrowstyle='-',lw=.5,color=GRAY,shrinkA=1,shrinkB=1.5))
    ax.set_xlabel('AUC'); ax.set_ylabel('ECE'); ax.set_xlim(.78,.95); ax.set_ylim(0,.21)
    fig.tight_layout(); save(fig,'calibration')

def confusion_parts():
    chunks=[DS[:3],DS[3:6],DS[6:]]
    for ci,chunk in enumerate(chunks,1):
        fig,axes=plt.subplots(3,1,figsize=(3.6,7.4))
        for ax,(key,name) in zip(axes,chunk):
            d=load(key); cm=np.array(d['confusion_matrix'],float); cm=cm/cm.sum(axis=1,keepdims=True)
            im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
            ax.set_title(name,fontsize=9)
            labels=[str(c) for c in d['class_names']]
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels,fontsize=6.8,rotation=30,ha='right')
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels,fontsize=6.8)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    if cm[i,j]>=.01: ax.text(j,i,f'{cm[i,j]*100:.0f}',ha='center',va='center',fontsize=6.2,color='white' if cm[i,j]>.55 else '#1a202c')
        fig.tight_layout(rect=[0,0,.90,1])
        cax=fig.add_axes([.925,.25,.012,.5]); cb=fig.colorbar(im,cax=cax); cb.set_label('row norm (%)',fontsize=7); cb.ax.tick_params(labelsize=7)
        save(fig,f'confusion-part{ci}')

if __name__=='__main__':
    radar_single(pf.GROUP_SINGLE_TASK,'Single-task / fine-tuned','radar-single-task',(3.9,5.4),legend_cols=2)
    radar_single(pf.GROUP_MULTITASK,'Frozen linear probe','radar-multitask',(3.9,5.0),legend_cols=2)
    model_params(); time_cost(); ablation(); audit(); recall(); calibration(); confusion_parts()
    print('done ->',OUT)
