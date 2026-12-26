#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_theory_diag.py — BCIC-IV-2a 跨被试失败的**经典理论诊断**（dev-only：sub01–06）。

只读 dev 被试 01–06（3,456 trial），**绝不读 07–09**。诊断不训练任何对外模型，也不产出新 BA 主数字；
目的是把「跨被试为什么崩」从叙述变成可量化的量。四个诊断，全部是教科书工具（非 DL）：

D1 被试可识别性（subject identifiability）
   - 用 5 频带 × 22 导对数功率（110 维），在 **session 0 训练 / session 1 测试**上做 6 类被试分类；
     chance = 1/6 ≈ .167。跨 session 仍能认人 ⇒ 特征里的「被试指纹」压过任务信息。
   - 同/跨被试的欧氏距离比（标准化功率空间），给出「被试位移 / 被试内 session 位移」的粗尺度。

D2 CSP 空间滤波器的可迁移性（子空间主角度）
   - 每个被试、每个类（OvR）、mu/beta 两带各拟合 CSP（n_components=2 → 4 个滤波器），QR 取正交基，
     算两两**主角度**（cos 越小 = 子空间越不一致）。
   - 对照：同被试跨 session（噪声地板）、跨被试同类、同被试跨类（类判别是否真的分开）。

D3 域位移与 Ben-David 分解（H-divergence 代理）
   - 以留一 dev 被试为 target、其余 5 人为 source，标准化后训练**域判别器**（logreg, 5 折 CV）：
     ε_marg → 代理 A-distance = 2(1−2ε)。
   - 类条件版本：在每个类内部再做 source/target 判别（dev 有标签，故可算）→ ε_cond；
     两者之差即「协变量位移 vs 条件位移」的经验分解。
   - 同时报：source 内 LOSO 误差、target 迁移误差、用 target 一半标签训练的「联合最优」代理 λ，
     以及 Ben-David 三项 η = err_S + sqrt(λ) 之类的松散界（只作方向，不作严格界）。

D4 协方差几何（Riemannian）
   - 8–30 Hz 每 trial 协方差；被试平均协方差之间的 AIRM 距离（source↔target vs source 内）；
   - 类条件平均协方差：**跨被试同类**距离 vs **同被试跨类**距离，直接检验
     「被试间协方差位移 > 类间协方差差异」。

用法：`.venv/bin/python tools/bcic2a_theory_diag.py --out runs/<rid>/diag.json`
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pipelines'))
from tools.bcic2a_rf import load, bandpower_trials  # noqa: E402
from pipelines.primitives import bandpass_epochs  # noqa: E402

FS = 250.0
DEV = [1, 2, 3, 4, 5, 6]
BANDS = {'mu': (8.0, 13.0), 'beta': (13.0, 30.0), 'wide': (8.0, 30.0)}


def logreg(C: float = 1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C, class_weight='balanced'))


def airm(A: np.ndarray, B: np.ndarray) -> float:
    """仿射不变 Riemannian 距离（协方差矩阵）。"""
    w = np.linalg.eigvalsh(np.linalg.solve(A, B))
    return float(np.sqrt(np.sum(np.log(np.maximum(w, 1e-12)) ** 2)))


def orth(W: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(W)
    return q


def cov_of(seg: np.ndarray) -> np.ndarray:
    z = seg - seg.mean(-1, keepdims=True)
    return np.einsum('nct,ndt->ncd', z, z) / (seg.shape[-1] - 1)


def csp_ovr(seg: np.ndarray, yv: np.ndarray, c: int, n_comp: int = 2) -> np.ndarray:
    """一类 vs 其余 的 CSP（不用 csp_fit，因为这里需要显式的‘其余类’）。"""
    Ca = cov_of(seg[yv == c]).mean(0)
    Cr = cov_of(seg[yv != c]).mean(0)
    C = Ca + Cr + 1e-6 * np.eye(Ca.shape[0])
    vals, vecs = eigh(Ca, C)
    order = np.argsort(vals)[::-1]
    return vecs[:, np.concatenate([order[:n_comp], order[-n_comp:]])]


def subspace_cos(W1: np.ndarray, W2: np.ndarray) -> float:
    """两个子空间的主角度均值 cos（1 = 完全一致，0 = 正交）。"""
    s = np.linalg.svd(orth(W1).T @ orth(W2), compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0)))


def domain_eps(F: np.ndarray, z: np.ndarray, seed: int = 0) -> float:
    """source/target 判别器的 5 折 CV 错误率。"""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    errs = []
    for tr, te in skf.split(F, z):
        m = logreg(0.5).fit(F[tr], z[tr])
        errs.append(1.0 - balanced_accuracy_score(z[te], m.predict(F[te])))
    return float(np.mean(errs))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    X, y, subj = load()
    m = np.isin(subj, DEV)
    X, y, subj = X[m], y[m], subj[m]
    meta = list(csv.DictReader(open('/home/argonaut/DataDisk/Action/BNCI2014_001/meta.csv',
                                    encoding='utf-8')))
    sess = np.array([r['session'] for r in meta])[m]
    assert subj.max() <= 6 and len(X) == 3456, (subj.max(), len(X))
    print('dev loaded', X.shape, 'subjects', sorted(set(subj.tolist())), flush=True)

    bp = bandpower_trials(X)                       # (n,5,22) log10
    F = bp.reshape(len(X), -1).astype(np.float64)  # 110 维
    wide_raw = bandpass_epochs(X.astype(np.float64), FS, BANDS['wide']).astype(np.float64)

    out = {
        'scope': 'BCIC-IV-2a dev sub01-06 only; test 07-09 never loaded',
        'n': int(len(X)), 'd1_subject_id': {}, 'd2_csp_angles': {},
        'd3_divergence': {}, 'd4_covariance': {},
    }

    # ---------------- D1 被试可识别性 ----------------
    s0, s1 = sess == '0train', sess == '1test'
    mu0, sd0 = F[s0].mean(0), F[s0].std(0) + 1e-9
    Z = (F - mu0) / sd0
    m_id = logreg(1.0).fit(Z[s0], subj[s0])
    p_id = m_id.predict(Z[s1])
    ba_sess = float(balanced_accuracy_score(subj[s1], p_id))
    # 参考：同 session 内 5 折（上限，含同一天的状态相似性）
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    acc_same = []
    for tr, te in skf.split(Z[s0], subj[s0]):
        mm = logreg(1.0).fit(Z[s0][tr], subj[s0][tr])
        acc_same.append(balanced_accuracy_score(subj[s0][te], mm.predict(Z[s0][te])))
    rng = np.random.default_rng(0)
    def sub(idx, k=80):
        return rng.choice(idx, size=min(k, len(idx)), replace=False)
    within = []
    for s in DEV:
        a, b = np.where((subj == s) & s0)[0], np.where((subj == s) & s1)[0]
        within.append(np.mean(np.linalg.norm(Z[sub(a)] - Z[sub(b)], axis=1)))
    between = []
    for s, t in combinations(DEV, 2):
        a, b = np.where((subj == s) & s0)[0], np.where((subj == t) & s0)[0]
        between.append(np.mean(np.linalg.norm(Z[sub(a)] - Z[sub(b)], axis=1)))
    out['d1_subject_id'] = {
        'chance': 1 / 6, 'ba_train_sess0_test_sess1': ba_sess,
        'ba_same_session_5fold': float(np.mean(acc_same)),
        'dist_within_subject_cross_session': float(np.mean(within)),
        'dist_between_subject': float(np.mean(between)),
        'ratio_within_over_between': float(np.mean(within) / np.mean(between)),
        'note': '110 维对数功率；标准化用 session0 统计；被试分类不涉及 MI 标签',
    }

    # ---------------- D2 CSP 子空间可迁移性 ----------------
    bandsig = {b: bandpass_epochs(X.astype(np.float64), FS, BANDS[b]).astype(np.float64)
               for b in ('mu', 'beta')}
    res2 = {}
    for band in ('mu', 'beta'):
        B = bandsig[band]
        W = {(s, c): csp_ovr(B[(subj == s) & s0], y[(subj == s) & s0], c)
             for s in DEV for c in range(4)}
        W1 = {(s, c): csp_ovr(B[(subj == s) & s1], y[(subj == s) & s1], c)
              for s in DEV for c in range(4)}
        cross_sess = [subspace_cos(W[(s, c)], W1[(s, c)]) for s in DEV for c in range(4)]
        cross_subj = [subspace_cos(W[(a, c)], W[(b, c)])
                      for a, b in combinations(DEV, 2) for c in range(4)]
        cross_class = [subspace_cos(W[(s, c1)], W[(s, c2)])
                       for s in DEV for c1, c2 in combinations(range(4), 2)]
        res2[band] = {
            'cos_within_subject_cross_session': float(np.mean(cross_sess)),
            'cos_across_subject_same_class': float(np.mean(cross_subj)),
            'cos_within_subject_cross_class': float(np.mean(cross_class)),
            'transfer_ratio_crosssubj_over_within': float(np.mean(cross_subj) / np.mean(cross_sess)),
            'note': 'cos=1 表示子空间一致；跨被试 cos 低而同被试跨 session 高 ⇒ 滤波器不可迁移',
        }
    out['d2_csp_angles'] = res2

    # ---------------- D3 域位移 / Ben-David 分解 ----------------
    d3 = {}
    src_err_by_fold = {}
    for t in DEV:
        src, tgt = subj != t, subj == t
        mu_s, sd_s = F[src].mean(0), F[src].std(0) + 1e-9
        Zs = (F - mu_s) / sd_s
        # 边际域判别
        pooled = np.vstack([Zs[src], Zs[tgt]])
        zdom = np.r_[np.zeros(src.sum(), int), np.ones(tgt.sum(), int)]
        eps_marg = domain_eps(pooled, zdom)
        # 类条件域判别（dev 有标签）
        eps_c = []
        for c in range(4):
            a, b = src & (y == c), tgt & (y == c)
            P = np.vstack([Zs[a], Zs[b]]); zc = np.r_[np.zeros(a.sum(), int), np.ones(b.sum(), int)]
            eps_c.append(domain_eps(P, zc))
        # source 内 LOSO 误差（按被试分组）
        errs = []
        for s2 in DEV:
            if s2 == t:
                continue
            tr = src & (subj != s2); te = src & (subj == s2)
            mm = logreg(1.0).fit(Zs[tr], y[tr])
            errs.append(1.0 - balanced_accuracy_score(y[te], mm.predict(Zs[te])))
        # 迁移误差
        mm = logreg(1.0).fit(Zs[src], y[src])
        ba_t = float(balanced_accuracy_score(y[tgt], mm.predict(Zs[tgt])))
        # λ 代理：source + 一半 target 训练，另一半 target 评估
        rng = np.random.default_rng(1)
        ti = np.where(tgt)[0]; rng.shuffle(ti)
        half = ti[:len(ti) // 2]; rest = ti[len(ti) // 2:]
        mj = logreg(1.0).fit(Zs[np.r_[np.where(src)[0], half]], y[np.r_[np.where(src)[0], half]])
        lam = 1.0 - balanced_accuracy_score(y[rest], mj.predict(Zs[rest]))
        d3[str(t)] = {
            'eps_marginal': eps_marg, 'proxy_A_marginal': 2 * (1 - 2 * eps_marg),
            'eps_conditional_mean': float(np.mean(eps_c)),
            'proxy_A_conditional': 2 * (1 - 2 * float(np.mean(eps_c))),
            'eps_per_class': [float(v) for v in eps_c],
            'source_loso_err': float(np.mean(errs)),
            'target_err': 1.0 - ba_t, 'target_ba': ba_t,
            'lambda_proxy_err': float(lam),
            'ben_david_gap_target_minus_source': float((1.0 - ba_t) - np.mean(errs)),
            'ben_david_div_term_sqrt_A_over_2': float(np.sqrt(max(2 * (1 - 2 * eps_marg), 0.0) / 2)),
        }
        src_err_by_fold[str(t)] = float(np.mean(errs))
        print(f'D3 subj{t}: eps_marg {eps_marg:.3f} eps_cond {np.mean(eps_c):.3f} '
              f'src_err {np.mean(errs):.3f} tgt_err {1-ba_t:.3f} lam {lam:.3f}', flush=True)
    d3['mean_over_targets'] = {
        k: float(np.mean([d3[str(t)][k] for t in DEV]))
        for k in ('eps_marginal', 'proxy_A_marginal', 'eps_conditional_mean',
                  'proxy_A_conditional', 'source_loso_err', 'target_err',
                  'lambda_proxy_err', 'ben_david_gap_target_minus_source')
    }
    out['d3_divergence'] = d3

    # ---------------- D4 协方差几何 ----------------
    T = wide_raw.shape[-1]
    z = wide_raw - wide_raw.mean(-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', z, z) / (T - 1)
    covs += 1e-6 * np.eye(22)[None]
    mean_cov = {s: covs[subj == s].mean(0) for s in DEV}
    within_d = [airm(mean_cov[a], mean_cov[b]) for a, b in combinations(DEV, 2)]
    class_cov = {(s, c): covs[(subj == s) & (y == c)].mean(0) for s in DEV for c in range(4)}
    across_same = [airm(class_cov[(a, c)], class_cov[(b, c)])
                   for a, b in combinations(DEV, 2) for c in range(4)]
    within_cross = [airm(class_cov[(s, c1)], class_cov[(s, c2)])
                    for s in DEV for c1, c2 in combinations(range(4), 2)]
    # 条件均值（功率）位移：同类跨被试 vs 同被试跨类
    Zc = (bp - bp.mean((0, 1), keepdims=True)) / (bp.std((0, 1), keepdims=True) + 1e-9)
    Zf = Zc.reshape(len(X), -1)
    cls_mean = {(s, c): Zf[(subj == s) & (y == c)].mean(0) for s in DEV for c in range(4)}
    d_across_same = [np.linalg.norm(cls_mean[(a, c)] - cls_mean[(b, c)])
                     for a, b in combinations(DEV, 2) for c in range(4)]
    d_within_cross = [np.linalg.norm(cls_mean[(s, c1)] - cls_mean[(s, c2)])
                      for s in DEV for c1, c2 in combinations(range(4), 2)]
    out['d4_covariance'] = {
        'airm_mean_cov_between_subjects': float(np.mean(within_d)),
        'airm_class_cov_across_subject_same_class': float(np.mean(across_same)),
        'airm_class_cov_within_subject_cross_class': float(np.mean(within_cross)),
        'ratio_across_subject_over_within_class': float(np.mean(across_same) / np.mean(within_cross)),
        'bp_shift_same_class_across_subject': float(np.mean(d_across_same)),
        'bp_shift_within_subject_cross_class': float(np.mean(d_within_cross)),
        'ratio_bp_shift_across_over_within': float(np.mean(d_across_same) / np.mean(d_within_cross)),
        'note': 'ratio>1 ⇒ 跨被试位移大于类间差异（CSP 的广义特征向量被 subject covariance 主导）',
    }

    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('d1_subject_id', 'd4_covariance')}, indent=1,
                     ensure_ascii=False))
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
