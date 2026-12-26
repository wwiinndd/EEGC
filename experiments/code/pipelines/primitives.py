#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""primitives — 臂 F 的最小冻结原语集（F-ref 用，2026-10-29）

只包含：
  - bandpass（3 个枚举带）
  - bandpower（每通道 log 方差）
  - covariance（trace-normalized 协方差：log 对角 + 相关）
  - CSP（二分类、训练折内 fit）
  - LDA（shrinkage）/ logistic regression（L2）

所有 fit 都在调用方给定的训练集上完成；本模块不做划分、不读测试集。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = {
    "mu": (7.0, 12.0),
    "beta": (13.0, 30.0),
    "broad": (7.0, 30.0),
}
FEATURE_FAMILIES = ("bandpower", "covariance", "csp")
CLASSIFIERS = ("lda", "logreg")


def bandpass_epochs(X: np.ndarray, sfreq: float, band: tuple[float, float], order: int = 4) -> np.ndarray:
    sos = butter(order, band, btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def bandpower_features(X: np.ndarray) -> np.ndarray:
    """(n, C, T) -> (n, C): 每通道 log 方差。"""
    return np.log(np.var(X, axis=-1) + 1e-12)


MULTIBAND = (
    ("delta", (1.0, 4.0)),
    ("theta", (4.0, 8.0)),
    ("alpha", (8.0, 13.0)),
    ("beta", (13.0, 30.0)),
    ("gamma", (30.0, 45.0)),
)


def bandpower_multiband_features(X: np.ndarray, sfreq: float) -> np.ndarray:
    """(n, C, T) -> (n, C*5)：5 个频带各自带通后的每通道 log 方差，按频带顺序拼接。

    与 `bandpower_features` 的区别：后者只对**已带通**的信号算一个频带；本族需要原始信号
    与采样率，自己按 MULTIBAND 做 5 次带通（等价于“多频带谱型”表示）。
    """
    parts = [np.log(np.var(bandpass_epochs(X, sfreq, band), axis=-1) + 1e-12)
             for _, band in MULTIBAND]
    return np.concatenate(parts, axis=1)


def fit_predict_features(F_train: np.ndarray, y_train: np.ndarray, F_test: np.ndarray, classifier: str):
    """在已提好的特征上 fit 分类器并预测（供多频带缓存与诊断复用）。"""
    model = make_classifier(classifier)
    model.fit(F_train, y_train)
    proba = model.predict_proba(F_test)
    classes = model.classes_
    idx = np.argmax(proba, axis=1)
    return classes[idx], proba[np.arange(len(idx)), idx]


def covariance_features(X: np.ndarray) -> np.ndarray:
    """(n, C, T) -> (n, C + C(C-1)/2): log 对角 + 相关（trace-normalized）。"""
    n, C, T = X.shape
    n_off = C * (C - 1) // 2
    out = np.zeros((n, C + n_off), dtype=np.float64)
    for i in range(n):
        x = X[i] - X[i].mean(axis=1, keepdims=True)
        cov = x @ x.T / max(T - 1, 1)
        cov = cov / (np.trace(cov) + 1e-12)
        d = np.diag(cov)
        out[i, :C] = np.log(d + 1e-12)
        k = C
        for a in range(C):
            for b in range(a + 1, C):
                out[i, k] = cov[a, b] / np.sqrt(d[a] * d[b] + 1e-12)
                k += 1
    return out


def _class_cov(X: np.ndarray) -> np.ndarray:
    C = X.shape[1]
    cov = np.zeros((C, C), dtype=np.float64)
    for x in X:
        x = x - x.mean(axis=1, keepdims=True)
        cov += x @ x.T
    cov /= max(len(X), 1)
    cov /= np.trace(cov) + 1e-12
    return cov


def csp_fit(X: np.ndarray, y: np.ndarray, n_components: int = 1) -> np.ndarray:
    """二分类 CSP；返回空间滤波器 W (C, 2*n_components)。"""
    C1 = _class_cov(X[y == 0])
    C2 = _class_cov(X[y == 1])
    C = C1 + C2 + 1e-6 * np.eye(C1.shape[0])
    vals, vecs = eigh(C1, C)
    order = np.argsort(vals)[::-1]
    m = max(1, min(n_components, C1.shape[0] // 2))
    sel = np.concatenate([order[:m], order[-m:]])
    return vecs[:, sel]


def csp_transform(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    Z = np.einsum("ck,nct->nkt", W, X)
    return np.log(np.var(Z, axis=-1) + 1e-12)


def make_classifier(kind: str):
    if kind == "lda":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif kind == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    else:
        raise ValueError(f"未知分类器：{kind}")
    return make_pipeline(StandardScaler(), clf)


def _subject_rng(seed: int, subject: str) -> "np.random.Generator":
    """逐被试派生 RNG：同一 seed 下每个被试的抽样固定，且与主体遍历顺序无关。"""
    import hashlib

    digest = hashlib.sha256(f"{seed}|{subject}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def zscore_by_subject(F: np.ndarray, subject_ids: np.ndarray, *, calib_n: int | None = None,
                      seed: int | None = None) -> np.ndarray:
    """对每个被试的特征行做 z-score（无标签；只用于 F-adapt 条件）。

    calib_n=None：用该被试全部 trial 估计 μ/σ（§8.1.2 正式条件）。
    calib_n=N>0：只用该被试随机抽出的 N 条 trial 估计 μ/σ，再应用到全部 trial
    （§8.1.3 fixed-N 条件；抽样与标签无关，seed 必填）。
    calib_n<=0 或 N>=该被试 trial 数：退化为全 trial。
    """
    out = np.array(F, dtype=np.float64, copy=True)
    ids = np.asarray([str(x) for x in subject_ids])
    for s in sorted(set(ids.tolist())):
        m = ids == s
        idx = np.where(m)[0]
        if not len(idx):
            continue
        if calib_n is None or calib_n <= 0 or calib_n >= len(idx):
            calib = idx
        else:
            if seed is None:
                raise ValueError("calib_n 需要 seed（抽样不得依赖标签或外部顺序）")
            rng = _subject_rng(int(seed), s)
            calib = np.sort(rng.choice(idx, size=int(calib_n), replace=False))
        mu = F[calib].mean(axis=0)
        sd = F[calib].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        out[m] = (out[m] - mu) / sd
    return out


def fit_predict(family: str, classifier: str, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                *, subject_ids_train: np.ndarray | None = None, subject_ids_test: np.ndarray | None = None,
                subject_zscore: bool = False, calib_n_test: int | None = None,
                calib_seed: int | None = None, sfreq: float | None = None):
    """在 X_train 上 fit，返回 test 的 (y_pred, confidence)。

    subject_zscore=True 时，在特征提取之后、分类器之前，对训练/测试分别按被试做
    z-score（F-adapt 条件；使用测试被试的无标签特征，是 transductive）。
    calib_n_test=N 时，只有**测试被试**的 μ/σ 用 N 条无标签 trial 估计（§8.1.3）；
    训练被试始终用全部 trial。calib_n_test<=0 等价于全 trial（退化对照）。
    """
    if family == "bandpower5":
        if sfreq is None:
            raise ValueError("bandpower5 需要 sfreq（它自己按 5 个频带做带通）")
        F_train = bandpower_multiband_features(X_train, sfreq)
        F_test = bandpower_multiband_features(X_test, sfreq)
    elif family == "csp":
        W = csp_fit(X_train, y_train)
        F_train = csp_transform(X_train, W)
        F_test = csp_transform(X_test, W)
    elif family == "bandpower":
        F_train = bandpower_features(X_train)
        F_test = bandpower_features(X_test)
    elif family == "covariance":
        F_train = covariance_features(X_train)
        F_test = covariance_features(X_test)
    else:
        raise ValueError(f"未知特征族：{family}")
    if subject_zscore:
        if subject_ids_train is None or subject_ids_test is None:
            raise ValueError("subject_zscore=True 需要 subject_ids_train / subject_ids_test")
        F_train = zscore_by_subject(F_train, subject_ids_train)
        F_test = zscore_by_subject(F_test, subject_ids_test, calib_n=calib_n_test, seed=calib_seed)
    model = make_classifier(classifier)
    model.fit(F_train, y_train)
    proba = model.predict_proba(F_test)
    classes = model.classes_
    idx = np.argmax(proba, axis=1)
    y_pred = classes[idx]
    confidence = proba[np.arange(len(idx)), idx]
    return y_pred, confidence
