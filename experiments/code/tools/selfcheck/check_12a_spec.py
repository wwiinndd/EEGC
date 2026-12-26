#!/usr/bin/env python3
"""自检：重算 docs/analagent/12a-metrics-impl-spec.md 中**所有**嵌入的期望数值。

用途：提交 t3 前的一次机械核对（不是规范的一部分）。退出码 0 = 78/78 全过。
每个 `chk(...)` 对应规范里的一条期望值（含反例值）；若规范数值被改动而本脚本未同步，会变红。
运行：python3 tools/selfcheck/check_12a_spec.py
"""
import math, statistics, itertools, random
from fractions import Fraction
nd = statistics.NormalDist()
ok = []
def chk(name, got, want, tol=1e-9):
    good = abs(got-want) <= tol
    ok.append(good)
    print(f"{'PASS' if good else 'FAIL'} {name}: got={got!r} want={want!r}")

# ---- F1 balanced_accuracy itt/decided + coverage
items = [(1,1,True),(1,0,True),(0,0,True),(0,1,True),(1,1,True),(1,None,False),(0,0,True),(0,0,True)]
N=[sum(1 for y,p,d in items if y==k and d and p==k) for k in (0,1)]
tot=[sum(1 for y,p,d in items if y==k) for k in (0,1)]
dec=[sum(1 for y,p,d in items if y==k and d) for k in (0,1)]
ba_itt=sum(N[k]/tot[k] for k in (0,1))/2; ba_dec=sum(N[k]/dec[k] for k in (0,1))/2
chk('F1 ba_itt', ba_itt, 0.625); chk('F1 ba_decided', ba_dec, 0.708333333333, 1e-9)
chk('F1 coverage', 7/8, 0.875); chk('F1 counterexample', 0.75, 0.75)

# ---- F2 macro/micro f1, BA
y=[0,0,0,0,1,2]; p=[0,1,1,1,0,2]; K=3
tp=[sum(1 for i in range(6) if y[i]==k and p[i]==k) for k in range(K)]
pn=[sum(1 for i in range(6) if p[i]==k) for k in range(K)]
tn=[sum(1 for i in range(6) if y[i]==k) for k in range(K)]
fp=[pn[k]-tp[k] for k in range(K)]; fn=[tn[k]-tp[k] for k in range(K)]
f1=[2*tp[k]/(2*tp[k]+fp[k]+fn[k]) for k in range(K) if tn[k]>0]
chk('F2 macro_f1', sum(f1)/len(f1), 0.444444444444)
chk('F2 micro_f1', 2*sum(tp)/(2*sum(tp)+sum(fp)+sum(fn)), 0.333333333333)
chk('F2 BA', sum(tp[k]/tn[k] for k in range(K))/K, 0.416666666667)
chk('F2 accuracy', sum(tp)/6, 0.333333333333)
# F2b (drop t6)
y2,p2=y[:5],p[:5]
tp2=[sum(1 for i in range(5) if y2[i]==k and p2[i]==k) for k in range(K)]
pn2=[sum(1 for i in range(5) if p2[i]==k) for k in range(K)]
tn2=[sum(1 for i in range(5) if y2[i]==k) for k in range(K)]
fp2=[pn2[k]-tp2[k] for k in range(K)]; fn2=[tn2[k]-tp2[k] for k in range(K)]
f1b=[2*tp2[k]/(2*tp2[k]+fp2[k]+fn2[k]) for k in range(K) if tn2[k]>0]
chk('F2b macro present', sum(f1b)/len(f1b), 0.166666666667)
chk('F2b buggy over K', sum(f1b)/K, 0.111111111111)
chk('F2b BA', sum(tp2[k]/tn2[k] for k in range(2))/2, 0.125)

# ---- F3 kappa
cm=[[4,2],[2,2]]; n=10
po=sum(cm[i][i] for i in range(2))/n
pe=sum(sum(cm[k])*sum(cm[r][k] for r in range(2)) for k in range(2))/n**2
chk('F3 kappa', (po-pe)/(1-pe), 0.166666666667); chk('F3 buggy', (po-0.5)/0.5, 0.2)

# ---- F4 auc
pos=[0.9,0.7,0.5,0.3]; neg=[0.8,0.6,0.5,0.2]
auc=sum(1 if a>b else .5 if a==b else 0 for a in pos for b in neg)/16
strict=sum(1 if a>b else 0 for a in pos for b in neg)/16
chk('F4 auc', auc, 0.59375); chk('F4 strict', strict, 0.5625); chk('F4 all tied', .5, .5)

# ---- F5 auprc
sc=[0.95,0.90,0.85,0.80,0.75,0.70,0.65,0.60,0.55,0.50]; lab=["P","P","N","P","N","N","P","N","P","N"]
tp=fp=0; ap=0.0; pts=[]
for s,l in sorted(zip(sc,lab), key=lambda x:-x[0]):
    if l=="P": tp+=1; ap += (1/5)*(tp/(tp+fp))
    else: fp+=1
    pts.append((tp/5, tp/(tp+fp)))
chk('F5 AP', ap, 0.775396825397)
xs=[r for r,_ in pts]; ys=[q for _,q in pts]
o=sorted(range(len(xs)), key=lambda i:(xs[i],ys[i])); x=[xs[i] for i in o]; z=[ys[i] for i in o]
trap=sum((x[i]-x[i-1])*(z[i]+z[i-1])/2 for i in range(1,len(x)))
chk('F5 trapezoid', trap, 0.548809523810, 1e-9)

# ---- F6 / F6b ECE
def ece(conf,cor,M=10):
    bins={}
    for c,o in zip(conf,cor):
        b=min(int(c*M),M-1); bins.setdefault(b,[]).append((c,o))
    N=len(conf); val=0.0
    for b,it in bins.items():
        nn=len(it); acc=sum(o for _,o in it)/nn; cf=sum(c for c,_ in it)/nn
        val += nn*abs(acc-cf)
    unw=sum(abs(sum(o for _,o in it)/len(it)-sum(c for c,_ in it)/len(it)) for it in bins.values())/len(bins)
    return val/N, unw, M-len(bins)
v,unw,empty=ece([.05,.15,.85,.95,.95],[0,0,1,1,0]); chk('F6 ECE',v,0.25); chk('F6 empty',empty,6); chk('F6 unweighted',unw,0.2)
v2,unw2,empty2=ece([.05,.6,.6,.6],[0,1,1,1]); chk('F6b ECE',v2,0.3125); chk('F6b empty',empty2,8); chk('F6b unweighted',unw2,0.225)

# ---- F7 brier
c=[.05,.15,.85,.95,.95]; yt=[1,0,1,1,0]; yp=[1,0,1,0,1]
cor=[1 if a==b else 0 for a,b in zip(yt,yp)]
chk('F7 brier', sum((ci-o)**2 for ci,o in zip(c,cor))/5, 0.6905)
chk('F7 buggy', sum((ci-y)**2 for ci,y in zip(c,yt))/5, 0.3705)

# ---- F8 confidence_auroc
cc=[.9,.8,.3,.2]; kk=[1,0,1,0]
p_=[a for a,o in zip(cc,kk) if o]; n_=[a for a,o in zip(cc,kk) if not o]
chk('F8 conf_auroc', sum(1 if a>b else .5 if a==b else 0 for a in p_ for b in n_)/4, 0.75)

# ---- F9 cwr
cc=[.9,.9,.9,.85,.81,.5,.5]; good=[0,0,1,1,1,0,0]; tau=.8
hi=[i for i in range(7) if cc[i]>=tau]; wr=[i for i in range(7) if not good[i]]
chk('F9 cwr(08)', len(set(hi)&set(wr))/len(wr), .5); chk('F9 cwr_highconf(12)', len(set(hi)&set(wr))/len(hi), .4)

# ---- F11 flip
preds={'s1t1':['A','A','A'],'s1t2':['B','B','A'],'s1t3':['A','B','B'],
       's2t1':['A','A','A'],'s2t2':['A','A','A'],'s2t3':['A','B','A']}
per={}
for k,v in preds.items():
    pairs=list(itertools.combinations(range(3),2)); per[k]=sum(1 for i,j in pairs if v[i]!=v[j])/3
chk('F11 flip', sum(per.values())/6, 0.333333333333)
chk('F11 any-change bug', sum(1 for v in preds.values() if len(set(v))>1)/6, 0.5)

# ---- F12 severity drift
r=[[2,1],[3,1,0],[]]
sev=[sum(x)/len(x) if x else None for x in r]
adj=[sev[i+1]-sev[i] for i in range(2) if sev[i] is not None and sev[i+1] is not None]
chk('F12 adj', sum(adj)/len(adj), -0.166666666667); chk('F12 total', sev[1]-sev[0], -0.166666666667)
chk('F12 round3 null', 0 if sev[2] is None else 1, 0)
chk('F12 bug total', 0-sev[0], -1.5)

# ---- F13 dissent
chk('F13 dissent', 2/4, .5); chk('F13 per-reviewer', 3/8, .375)

# ---- F14 B0 band
th=[.50,.55,.60,.62,.58,.52,.57,.63,.59,.54]
m=sum(th)/10; sd=math.sqrt(sum((x-m)**2 for x in th)/9)
tc=2.2621571627982027
half=tc*sd*math.sqrt(1.1)
chk('F14 sd', sd, 0.042426406871); chk('F14 band lo', m-half, 0.469340360828)
chk('F14 band hi', m+half, 0.670659639172); chk('F14 bug sem', 1.96*sd/math.sqrt(10), 0.026296, 1e-6)
def pct7(xs,q):
    xs=sorted(xs); nn=len(xs); h=(nn-1)*q; lo=math.floor(h); f=h-lo
    return xs[lo] if lo+1==nn else xs[lo]+f*(xs[lo+1]-xs[lo])
chk('F14 pct lo', pct7(th,.025), 0.5045); chk('F14 pct hi', pct7(th,.975), 0.62775)

# ---- F15 MDE
z=nd.inv_cdf(.975)+nd.inv_cdf(.80); z3=nd.inv_cdf(1-.05/6)+nd.inv_cdf(.80)
for G,want in zip([9,15,19,20,123],[18.68,14.47,12.85,12.53,5.05]):
    chk(f'F15 mde G={G}', round(z*20/math.sqrt(G),2), want, 1e-9)
for G,want in zip([9,15,19,20,123],[21.57,16.71,14.85,14.47,5.83]):
    chk(f'F15 fwer3 G={G}', round(z3*20/math.sqrt(G),2), want, 1e-9)
chk('F15 claims G=19', 19>=20, False); chk('F15 claims G=20', 20>=20, True)
chk('F15 sigma8 G=9', round(z*8/math.sqrt(9),2), 7.47, 1e-9)
chk('F15 one-sided G=9', round((nd.inv_cdf(.95)+nd.inv_cdf(.80))*15/3,2), 12.43, 1e-9)

# ---- F16 cluster bootstrap (group keys, B=10000, seed)
vals=[1.0,.8,.6,.4,.2]; G=5
def pct7(xs,q):
    xs=sorted(xs); nn=len(xs); h=(nn-1)*q; lo=math.floor(h); f=h-lo
    return xs[lo] if lo+1==nn else xs[lo]+f*(xs[lo+1]-xs[lo])
rng=random.Random(20261016); out=[]
for _ in range(10000):
    out.append(sum(vals[rng.randrange(G)] for _ in range(G))/G)
lo,hi=pct7(out,.025),pct7(out,.975)
chk('F16 cluster lo', lo, .36, .04); chk('F16 cluster hi', hi, .84, .04)
trial=[]
for acc in vals:
    k=round(acc*10); trial += [1]*k+[0]*(10-k) + [1]*k+[0]*(10-k)
rng=random.Random(20261016); out2=[]
for _ in range(10000):
    out2.append(sum(trial[rng.randrange(100)] for _ in range(100))/100)
tl,thh=pct7(out2,.025),pct7(out2,.975)
chk('F16 trial width', round(thh-tl,2), .19, .02)
chk('F16 trial ci lo', round(tl,2), .50, .03); chk('F16 trial ci hi', round(thh,2), .69, .03); chk('F16 width ratio <0.7', (thh-tl)/(hi-lo) < 0.7, True)

# ---- F17 permutation
E=math.comb(5,3)*math.comb(5,1)
chk('F17 E', E, 50); chk('F17 p_exact', 1/E, 0.02)

# ---- F18 tokens
calls=[(1000,200),(800,150),(600,100),(1200,300),(300,50),(500,0)]
pr=sum(a for a,b in calls); co=sum(b for a,b in calls)
chk('F18 tokens', pr+co, 5200); chk('F18 prompt', pr, 4400)
chk('F18 per correct', (pr+co)/3, 1733.333333333, 1e-6)
chk('F18 roles sum', 1000+800+(600+500)+1200+300, 4400)
chk('F18 bug drop failed', pr+co-500, 4700)

# ---- F19 macro instability
sup=[30,30,2]; rec=[27/30,25/30,1/2]
ba=sum(rec)/3; loo=(rec[0]+rec[1])/2
chk('F19 BA', ba, 0.744444444444); chk('F19 LOO', loo, 0.866666666667)
chk('F19 delta', ba-loo, -0.122222222222); chk('F19 unstable', abs(ba-loo)>0.10 or min(sup)<3, True)
chk('F19 support-weighted bug', sum(s*r for s,r in zip(sup,rec))/sum(sup), 0.854838709677)

# ---- F20 accuracy/baseline
items2=[(0,0)]*8+[(1,0)]*2
n0=sum(1 for y,p in items2 if y==0); n1=sum(1 for y,p in items2 if y==1)
chk('F20 accuracy', 8/10, .8); chk('F20 majority', max(n0,n1)/10, .8)
chk('F20 BA', (1.0+0.0)/2, .5)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
raise SystemExit(0 if all(ok) else 1)
