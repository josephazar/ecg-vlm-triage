"""
Frozen-embedding linear probe (the diagnostic rung of the ladder).

The backbone is never updated. We mean-pool its last hidden state for each image
(:func:`vlm.embed_image`), then fit an L2-regularised logistic regression on the
training split only. If the probe reaches a high AUC while zero-shot is near
chance, the discriminative signal is already in the representation, and the
zero-shot failure lies in the generative readout.
"""
from __future__ import annotations
import numpy as np

from . import vlm


def extract_embeddings(model, processor, records_with_segments, leads="all"):
    """Embed one rendered segment per record.

    ``records_with_segments`` is an iterable of ``(record, seg)`` pairs. Returns
    ``(X, y)`` with X of shape (n, hidden) and y the binary labels.
    """
    from .rendering import render_segment
    X, y = [], []
    for rec, seg in records_with_segments:
        img = render_segment(rec, seg, leads=leads)
        X.append(vlm.embed_image(model, processor, img))
        y.append(int(rec.label))
    return np.asarray(X), np.asarray(y)


def fit_probe(X_train, y_train, X_test, y_test, C: float = 1.0, seed: int = 0):
    """Standardise (fit on train only) + L2 logistic regression. Returns a dict
    with the fitted objects and held-out AUC. No test statistics touch the fit."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                             random_state=seed).fit(Xtr, y_train)
    proba = clf.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else float("nan")
    return {"scaler": scaler, "clf": clf, "test_proba": proba, "test_auc": auc}
