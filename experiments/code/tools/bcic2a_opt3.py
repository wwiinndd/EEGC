#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_opt3.py — BCIC dev-only：subject-EA vs session-EA（test 7–9 不读）。"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs, csp_fit, csp_transform  # noqa: E402
from tools.bcic2a_rf import load  # noqa: E402
FS = 250.0; DEV = [1, 2, 3, 4, 5, 6]


def ea(X, groups):
    out = X.copy()
    for g in sorted(set(groups.tolist())):
        idx = np.where(groups == g)[0]
        C = np.zeros((X.shape[1], X.shape[1]))
        for i in idx:
            z = X[i]; C += z @ z.T / z.shape[1]
        C /= len(idx); C += 1e-6 * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C); W = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum("ck,nkt->nct", W, X[idx])
    return out


def csp_band(band, tr, te, y, comps=1):
    a, b = [], []
    for c in range(4):
        W = csp_fit(band[tr], (y[tr] == c).astype(int), n_components=comps)
        a.append(csp_transform(band[tr], W)); b.append(csp_transform(band[te], W))
    return np.concatenate(a, 1), np.concatenate(b, 1)


def clf(kind="logreg"):
    if kind == "lda": return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args(argv)
    X, y, subj = load()
    m = np.isin(subj, DEV); X, y, subj = X[m], y[m], subj[m]
    rows = list(csv.DictReader(open('/home/argonaut/DataDisk/Action/BNCI2014_001/meta.csv', encoding='utf-8')))
    sess = np.array([r['session'] for r in rows])[m]
    mu0 = bandpass_epochs(X.astype(np.float64), FS, (8.0, 13.0)).astype(np.float32)
    be0 = bandpass_epochs(X.astype(np.float64), FS, (13.0, 30.0)).astype(np.float32)
    out = {}
    for name, groups in (("subject_ea", subj), ("session_ea", np.array([f"{s}_{t}" for s, t in zip(subj, sess)]))):
        mu, be = ea(mu0, groups), ea(be0, groups)
        pred = np.empty(len(y), dtype=int); bas = []
        for s in DEV:
            tr = np.where(subj != s)[0]; te = np.where(subj == s)[0]
            A, B = csp_band(mu, tr, te, y); C, D = csp_band(be, tr, te, y)
            mdl = clf("logreg"); mdl.fit(np.concatenate([A, C], 1), y[tr]); pred[te] = mdl.predict(np.concatenate([B, D], 1))
            bas.append(balanced_accuracy_score(y[te], pred[te]))
        out[name] = {"ba": float(np.mean(bas)), "kappa": float(cohen_kappa_score(y, pred)),
                     "weighted_f1": float(f1_score(y, pred, average="weighted"))}
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "bcic2a_opt3.json").write_text(json.dumps({"dev_subjects": DEV, "plans": out, "note": "dev-only; test 7-9 not read"}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(out); return 0


if __name__ == "__main__": raise SystemExit(main())
