#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_morph.py — TUEV 官方 refine：形态/时序特征提取（一次读 pkl，缓存 npz）。

动机：exp099/exp100 的 80 维 log bandpower 对 spsw/pled（棘慢波/周期性放电）recall 只有
.095/.156；bandpower 把 2 s 内的形态平均掉了。本脚本直接读 processed_{train,eval} 的 pkl，
抽每通道形态特征 + 两个时间尺度的低/高频能量代理，缓存供后续建模（不重复读 113k pkl）。

每窗口 16ch × 1000 样本；每通道 11 维 + 跨通道聚合 12 维 + 多尺度能量 6×16 维。
输出 schema：tuev_morph/v1。
"""
from __future__ import annotations
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BASE = Path('/home/argonaut/DataDisk/Event/TUEV/v2.0.1/TUEV_refine'); FS = 500.0
MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}


def box_smooth(x, w):
    """沿最后一维的移动平均（用 cumsum 实现，边缘用累积均值）。"""
    c = np.cumsum(x, axis=-1)
    c = np.concatenate([np.zeros_like(c[..., :1]), c], axis=-1)
    out = (c[..., w:] - c[..., :-w]) / w
    pad = np.repeat(out[..., :1], w - 1, axis=-1)
    return np.concatenate([pad, out], axis=-1)


def chan_feats(x):
    """x: (n, ch, T) -> (n, ch, 11)"""
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc ** 2).mean(-1)
    rms = np.sqrt(var + 1e-20)
    ptp = x.max(-1) - x.min(-1)
    kurt = (xc ** 4).mean(-1) / (var ** 2 + 1e-20)
    skew = (xc ** 3).mean(-1) / (var ** 1.5 + 1e-20)
    sign = np.signbit(xc)
    zcr = (sign[..., 1:] != sign[..., :-1]).mean(-1)
    d1 = np.diff(x, axis=-1)
    v1 = (d1 ** 2).mean(-1)
    mob = np.sqrt(v1 / (var + 1e-20))
    d2 = np.diff(d1, axis=-1)
    v2 = (d2 ** 2).mean(-1)
    mob2 = np.sqrt(v2 / (v1 + 1e-20))
    cplx = mob2 / (mob + 1e-20)
    ll = np.abs(d1).sum(-1)
    maxd = np.abs(d1).max(-1)
    crest = np.abs(xc).max(-1) / (rms + 1e-20)
    # 局部极值率（去 1 点抖动：用 ±2 邻域比较）
    loc = ((xc[..., 2:-2] > xc[..., 1:-3]) & (xc[..., 2:-2] > xc[..., 3:-1])).mean(-1)
    feats = np.stack([np.log10(rms + 1e-12), np.log10(ptp + 1e-12), np.log10(kurt + 1e-12),
                      skew, zcr, np.log10(ll + 1e-12), mob, cplx, np.log10(maxd + 1e-12), crest, loc], axis=-1)
    return feats, var


def win_feats(sig):
    """sig: (ch, T) -> 1D 特征"""
    x = np.asarray(sig, dtype=np.float64)[None]
    f, var = chan_feats(x)
    f = f[0]  # (ch, 11)
    agg = [f[:, 2].mean(), f[:, 2].std(), f[:, 9].mean(), f[:, 9].std(), f[:, 6].mean(), f[:, 6].std(),
           f[:, 7].mean(), f[:, 7].std(), f[:, 4].mean(), f[:, 4].std(), f[:, 10].mean(), f[:, 10].std()]
    # 多尺度能量：低频（平滑后的方差）+ 高频（残差方差），3 个尺度
    extra = []
    for w in (5, 25, 100):
        s = box_smooth(x, w)[0]
        lo = s.var(-1)
        hi = (x[0] - s).var(-1)
        extra.append(np.log10(lo + 1e-12)); extra.append(np.log10(hi + 1e-12))
    return np.concatenate([f.reshape(-1), np.asarray(agg), np.concatenate(extra)]).astype(np.float32)


def load(split):
    X, y, g = [], [], []
    files = sorted((BASE / split).glob('*.pkl'))
    for i, p in enumerate(files):
        with open(p, 'rb') as fh:
            o = pickle.load(fh)
        lab = int(np.atleast_1d(o['label'])[0])
        X.append(win_feats(o['signal'])); y.append(MAP.get(lab, -1)); g.append(p.name.split('_')[0])
        if (i + 1) % 5000 == 0:
            print(split, i + 1, flush=True)
    X = np.stack(X); y = np.asarray(y); g = np.asarray(g)
    m = y >= 0
    return X[m], y[m], g[m]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print('train', flush=True); Xtr, ytr, gtr = load('processed_train')
    print('eval', flush=True); Xte, yte, gte = load('processed_eval')
    np.savez_compressed(out / 'morph.npz', Xtr=Xtr, ytr=ytr, gtr=gtr, Xte=Xte, yte=yte, gte=gte)
    meta = {'schema': 'tuev_morph/v1', 'train': int(len(ytr)), 'eval': int(len(yte)), 'dim': int(Xtr.shape[1]),
            'note': 'per-channel morphology (11) + cross-channel agg (12) + 3-scale lo/hi energy (6*ch)'}
    (out / 'morph.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(meta, flush=True); return 0


if __name__ == '__main__':
    raise SystemExit(main())
