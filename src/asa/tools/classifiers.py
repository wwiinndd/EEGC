from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


CLASSIFIERS = ("hgb", "logreg", "lda", "svm_rbf", "random_forest")


def make_classifier(name: str, params: dict | None = None):
    params = dict(params or {})
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=params.pop("random_state", 0), **params)
    if name == "logreg":
        return LogisticRegression(max_iter=2000, **params)
    if name == "lda":
        return LinearDiscriminantAnalysis(**params)
    if name == "svm_rbf":
        return SVC(probability=True, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=params.pop("random_state", 0), **params)
    raise ValueError(f"unknown classifier: {name}")
