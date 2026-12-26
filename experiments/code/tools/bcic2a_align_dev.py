#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_align_dev.py — BCIC-IV-2a 部署协议上的**转导对齐**（非 DL，dev-only，第二轮）。

第 1 轮（`bcic2a_regcsp_dev.py`）已证伪「协方差估计噪声是主因」：LW/RCSP/FBCSP 全不高于 .3800。
本轮按理论诊断的结论（被试位移 ≫ 类间差异；λ* 不小 → 条件位移）在**切空间**上做对齐，
因为 exp156 显示 EA+切空间能到 .4763–.4781，而 EA+CSP 只有 .299–.304。

固定配置（各报一次，不做挑选）：
  - `tan_zero_lda` / `tan_zero_logreg`：8–30 切空间，**零样本**（无对齐）——对照；
  - `tan_ea_lda` / `tan_ea_logreg`：EA（按 subject_session 白化，transductive）→ 切空间；
  - `tan_ea_rpa`：在协方差空间做 Riemannian 重中心（目标被试平均协方差 → 源参考，M^{1/2} 白化）
    → 切空间 + LDA（transductive）；
  - `tan_ea_coral`：切空间特征上的 CORAL（目标协方差对齐到源，shrinkage 版）→ LDA（transductive）；
  - `tan_ea_proto`：EA 切空间 + 目标**类原型平移**（源分类器给伪标签，一轮）→ 重训（transductive）；
  - `tan_ea_self_train`：EA 切空间 + 置信度 .8 自训练（2 轮，按类平衡采样）（transductive）；
  - `tan_ea_prior_em`：EA 切空间 + Saerens EM 先验校正（transductive）。

口径（跑之前写死）：
  - 协议：CSBrain/CBraMod（train A01–05 / val A06–07，[2,6] s→800 @200 Hz，删 A04T 96）；test A08–09 不加载；
  - 评估：train 内 LOSO（5 折）pooled BA + 逐被试；val 用全 train 拟合后只报不选；
  - EA/RPA/CORAL/伪标签/自训练/EM 都用了目标域**无标签**数据 → 全部标 transductive，单列；
  - 零样本数字只来自前三行，不与 transductive 并列。

用法：`.venv/bin/python tools/bcic2a_align_dev.py --out runs/<rid>/align.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.bcic2a_csbrain_protocol import load, preprocess, TRAIN, VAL, TEST  # noqa: E402
from tools.bcic2a_kernel_dev import band  # noqa: E402

WIDE = (8.0, 30.0)


def covs(x: np.ndarray) -> np.ndarray:
    z = x - x.mean(axis=-1, keepdims=True)
    T = x.shape[-1]
    C = np.einsum('nct,ndt->ncd', z, z) / (T - 1)
    return C + 1e-6 * np.eye(x.shape[1])[None]


def tangent(C: np.ndarray) -> np.ndarray:
    n, ch, _ = C.shape
    iu = np.triu_indices(ch)
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        ev, V = np.linalg.eigh(C[i])
        ev = np.maximum(ev, 1e-12)
        out[i] = ((V * np.log(ev)) @ V.T)[iu]
    return out


def ea_whiten(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = x.copy()
    for g in sorted(set(groups.tolist())):
        idx = np.where(groups == g)[0]
        C = np.zeros((x.shape[1], x.shape[1]))
        for i in idx:
            z = x[i] - x[i].mean(axis=-1, keepdims=True)
            C += z @ z.T / z.shape[-1]
        C /= len(idx)
        C += 1e-6 * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        W = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum('ck,nkt->nct', W, x[idx])
    return out


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    if kind == 'svm':
        from sklearn.svm import SVC
        return make_pipeline(StandardScaler(),
                             SVC(kernel='rbf', C=2.0, gamma='scale', class_weight='balanced',
                                 probability=True, random_state=20261113))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))


def met(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted'))}


def sqrtm_psd(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return V @ np.diag(np.sqrt(np.maximum(w, 1e-12))) @ V.T


def invsqrtm_psd(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-12))) @ V.T


def rpa_align(C: np.ndarray, C_ref: np.ndarray) -> np.ndarray:
    """把目标协方差批量重中心到参考：C' = M C M^T，M = C_ref^{1/2} C_t^{-1/2}（AIRM 重中心）。"""
    Ct = C.mean(0) + 1e-6 * np.eye(C.shape[1])
    M = sqrtm_psd(C_ref) @ invsqrtm_psd(Ct)
    return np.einsum('cd,ndx,ex->nce', M, C, M)


def coral_features(Zs: np.ndarray, Zt: np.ndarray, lam: float = 0.1,
                   direction: str = 'target_to_source') -> np.ndarray:
    """特征空间 CORAL（收缩版）。

    direction='target_to_source'（默认，= 预注册口径）：A = Ct^{-1/2} Cs^{1/2}，
        使 cov((Zt-mt)A) ≈ Cs（目标协方差对齐到源）；
    direction='inverse'：A = Cs^{-1/2} Ct^{1/2}（CORAL 论文的 source→target 矩阵）——
        注意：把它作用于 target 并不是「目标对齐到源」，exp192 的无效运行用的就是这个方向。
    """
    ms, mt = Zs.mean(0), Zt.mean(0)
    Cs = np.cov(Zs, rowvar=False) + lam * np.eye(Zs.shape[1])
    Ct = np.cov(Zt, rowvar=False) + lam * np.eye(Zs.shape[1])
    if direction == 'target_to_source':
        A = invsqrtm_psd(Ct) @ sqrtm_psd(Cs)
    elif direction == 'inverse':
        A = invsqrtm_psd(Cs) @ sqrtm_psd(Ct)
    else:
        raise ValueError(direction)
    return (Zt - mt) @ A + ms


def prior_em(prob: np.ndarray, pi_src: np.ndarray, iters: int = 50) -> np.ndarray:
    """Saerens et al. (2002) EM 先验校正（transductive，无标签）。"""
    pi = pi_src.copy()
    out = prob.copy()
    for _ in range(iters):
        w = pi / np.maximum(pi_src, 1e-12)
        q = prob * w[None, :]
        q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
        new = q.mean(0)
        if np.max(np.abs(new - pi)) < 1e-6:
            pi = new
            break
        pi = new
    w = pi / np.maximum(pi_src, 1e-12)
    q = prob * w[None, :]
    return q / np.maximum(q.sum(1, keepdims=True), 1e-12)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    X, y, subj, sess, _ = load()
    assert not set(subj.tolist()) & set(TEST)
    Xp = preprocess(X)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])
    wide = band(Xp, *WIDE).astype(np.float32)
    # EA 必须作用在**宽带**信号上再带通（与 exp156 的 ea_whiten(Xp)+band 一致）；
    # 对窄带信号直接白化会把类判别方差也一并抹掉（本轮 v1 的错误，已修正）
    wide_ea = band(ea_whiten(Xp, groups), *WIDE).astype(np.float32)
    Cref = covs(wide_ea).mean(0)                        # EA 后全体平均协方差（参考）

    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)
    tr_all = np.where(tr_mask)[0]
    va_all = np.where(va_mask)[0]
    Z_zero = tangent(covs(wide))
    Z_ea = tangent(covs(wide_ea))
    res = {'scope': 'CSBrain protocol dev: train A01-A05 LOSO, val A06-A07 reported; '
                    'test A08-A09 NOT loaded',
           'feature': '8-30 Hz tangent space (253 dims)',
           'configs': {}, 'elapsed_s': None}

    def evaluate(name, kind, mode, transductive):
        prob = np.zeros((len(y), 4))
        for s in TRAIN:
            te = np.where((subj == s) & tr_mask)[0]
            fit = np.where(tr_mask & (subj != s))[0]
            if mode == 'zero':
                Zs, Zt = Z_zero[fit], Z_zero[te]
            elif mode in ('ea', 'prior', 'proto', 'self'):
                Zs, Zt = Z_ea[fit], Z_ea[te]
            elif mode == 'rpa':
                C = covs(wide_ea)
                C[te] = rpa_align(C[te], Cref)
                Zall = tangent(C)
                Zs, Zt = Zall[fit], Zall[te]
            elif mode == 'coral':
                Zs, Zt = Z_ea[fit], coral_features(Z_ea[fit], Z_ea[te])
            elif mode == 'coral_self':
                Zs, Zt = Z_ea[fit], coral_features(Z_ea[fit], Z_ea[te])
                Xs, ys = [Zs], [y[fit]]
                for _ in range(2):
                    m2 = clf(kind).fit(np.vstack(Xs), np.concatenate(ys))
                    p2 = m2.predict_proba(Zt); conf = p2.max(1) >= 0.8
                    if conf.sum() == 0:
                        break
                    Xs.append(Zt[conf]); ys.append(p2.argmax(1)[conf])
                prob[te] = clf(kind).fit(np.vstack(Xs), np.concatenate(ys)).predict_proba(Zt)
                continue
            else:
                raise ValueError(mode)
            m = clf(kind).fit(Zs, y[fit])
            p = m.predict_proba(Zt)
            if mode == 'prior':
                pi_src = np.bincount(y[fit], minlength=4) / len(fit)
                p = prior_em(p, pi_src)
            elif mode == 'proto':
                ps = p.argmax(1)
                Zt2 = Zt.copy()
                for c in range(4):
                    if (ps == c).sum() >= 3:
                        Zt2[ps == c] += Zs[y[fit] == c].mean(0) - Zt[ps == c].mean(0)
                m2 = clf(kind).fit(Zs, y[fit])
                p = m2.predict_proba(Zt2)
            elif mode == 'self':
                Xs, ys = [Zs], [y[fit]]
                Zt_cur = Zt
                for _ in range(2):
                    m2 = clf(kind).fit(np.vstack(Xs), np.concatenate(ys))
                    p2 = m2.predict_proba(Zt_cur)
                    conf = p2.max(1) >= 0.8
                    if conf.sum() == 0:
                        break
                    Xs.append(Zt_cur[conf]); ys.append(p2.argmax(1)[conf])
                p = clf(kind).fit(np.vstack(Xs), np.concatenate(ys)).predict_proba(Zt)
            prob[te] = p
        pred = prob[tr_mask].argmax(1)
        r = met(y[tr_mask], pred)
        r['per_subject_ba'] = {str(s): float(balanced_accuracy_score(
            y[(subj == s) & tr_mask], prob[(subj == s) & tr_mask].argmax(1))) for s in TRAIN}
        # val：source = 全 train，target = A06+A07（transductive 方法与 dev 同规则）
        if mode == 'zero':
            Zs, Zt = Z_zero[tr_all], Z_zero[va_all]
        elif mode in ('ea', 'prior', 'proto', 'self'):
            Zs, Zt = Z_ea[tr_all], Z_ea[va_all]
        elif mode == 'rpa':
            C = covs(wide_ea); C[va_all] = rpa_align(C[va_all], Cref); Zall = tangent(C)
            Zs, Zt = Zall[tr_all], Zall[va_all]
        elif mode in ('coral', 'coral_self'):
            Zs, Zt = Z_ea[tr_all], coral_features(Z_ea[tr_all], Z_ea[va_all])
        m = clf(kind).fit(Zs, y[tr_all])
        p = m.predict_proba(Zt)
        if mode == 'coral_self':
            Xs, ys = [Zs], [y[tr_all]]
            for _ in range(2):
                m2 = clf(kind).fit(np.vstack(Xs), np.concatenate(ys))
                p2 = m2.predict_proba(Zt); conf = p2.max(1) >= 0.8
                if conf.sum() == 0:
                    break
                Xs.append(Zt[conf]); ys.append(p2.argmax(1)[conf])
            p = clf(kind).fit(np.vstack(Xs), np.concatenate(ys)).predict_proba(Zt)
        elif mode == 'prior':
            p = prior_em(p, np.bincount(y[tr_all], minlength=4) / len(tr_all))
        elif mode == 'proto':
            ps = p.argmax(1); Zt2 = Zt.copy()
            for c in range(4):
                if (ps == c).sum() >= 3:
                    Zt2[ps == c] += Zs[y[tr_all] == c].mean(0) - Zt[ps == c].mean(0)
            p = clf(kind).fit(Zs, y[tr_all]).predict_proba(Zt2)
        elif mode == 'self':
            Xs, ys = [Zs], [y[tr_all]]
            for _ in range(2):
                m2 = clf(kind).fit(np.vstack(Xs), np.concatenate(ys))
                p2 = m2.predict_proba(Zt); conf = p2.max(1) >= 0.8
                if conf.sum() == 0:
                    break
                Xs.append(Zt[conf]); ys.append(p2.argmax(1)[conf])
            p = clf(kind).fit(np.vstack(Xs), np.concatenate(ys)).predict_proba(Zt)
        r['val_ba'] = float(balanced_accuracy_score(y[va_mask], p.argmax(1)))
        r['transductive'] = transductive
        res['configs'][name] = r
        print(f'{name}: LOSO {r["ba"]:.4f} | val {r["val_ba"]:.4f}', flush=True)

    configs = [
        ('tan_zero_lda', 'lda', 'zero', False),
        ('tan_zero_logreg', 'logreg', 'zero', False),
        ('tan_zero_svm', 'svm', 'zero', False),
        ('tan_ea_lda', 'lda', 'ea', True),
        ('tan_ea_svm', 'svm', 'ea', True),
        ('tan_ea_logreg', 'logreg', 'ea', True),
        ('tan_ea_rpa_lda', 'lda', 'rpa', True),
        ('tan_ea_coral_lda', 'lda', 'coral', True),
        ('tan_ea_proto_lda', 'lda', 'proto', True),
        ('tan_ea_self_train_lda', 'lda', 'self', True),
        ('tan_ea_prior_em_lda', 'lda', 'prior', True),
        ('tan_ea_coral_self_train_lda', 'lda', 'coral_self', True),
    ]
    for name, kind, mode, trans in configs:
        evaluate(name, kind, mode, trans)
    res['elapsed_s'] = round(time.time() - t0, 1)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', p, '| elapsed', res['elapsed_s'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
