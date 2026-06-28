"""
Patient-level evaluation helpers shared by the scripts and notebooks.

Score convention everywhere: a per-patient *normality* score in [1, 10] (higher =
more normal). A patient is predicted ABNORMAL iff score < tau, where tau is tuned
on train+val and applied once to the held-out test patients. AUC is computed for
abnormal detection (abnormality proxy = 10 - normality), so it is threshold-free.
"""
from __future__ import annotations
import numpy as np


def assign_split(records, seed: int = 42, test_frac: float = 0.5):
    """Use a dataset's own split if every record carries one (PTB-XL official
    folds); otherwise assign a stratified, patient-level train/test split."""
    if all(r.split for r in records):
        return
    rng = np.random.default_rng(seed)
    by_label = {}
    for r in records:
        by_label.setdefault(r.label, []).append(r)
    for _, group in by_label.items():
        order = rng.permutation(len(group))
        n_test = max(1, int(round(test_frac * len(group))))
        for j, k in enumerate(order):
            group[k].split = "test" if j < n_test else "train"


def confusion(scores, labels, tau):
    pred = [1 if s < tau else 0 for s in scores]
    tp = sum(p == 1 and y == 1 for p, y in zip(pred, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(pred, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(pred, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(pred, labels))
    return tp, tn, fp, fn


def metrics(scores, labels, tau):
    tp, tn, fp, fn = confusion(scores, labels, tau)
    n = tp + tn + fp + fn
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    acc = (tp + tn) / n if n else float("nan")
    return {"acc": acc, "sens": sens, "spec": spec,
            "bal_acc": float(np.nanmean([sens, spec])),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def auc(scores, labels) -> float:
    """Rank AUC for abnormal detection from normality scores."""
    pos = [10 - s for s, y in zip(scores, labels) if y == 1]
    neg = [10 - s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def best_tau(scores, labels) -> float:
    """tau in [1,10] maximising balanced accuracy on the given (train) data."""
    best, bt = -1.0, 6.5
    for t in np.round(np.arange(1.0, 10.01, 0.1), 2):
        m = metrics(scores, labels, t)
        if not np.isnan(m["bal_acc"]) and m["bal_acc"] > best:
            best, bt = m["bal_acc"], t
    return bt


def evaluate_normality(scores_by_split: dict) -> dict:
    """Tune tau on train, evaluate on test. ``scores_by_split`` maps
    'train'/'test' -> ``(scores, labels)``. Returns a metrics dict including AUC."""
    tr_s, tr_y = scores_by_split["train"]
    te_s, te_y = scores_by_split["test"]
    tau = best_tau(tr_s, tr_y)
    m = metrics(te_s, te_y, tau)
    m["auc"] = auc(te_s, te_y)
    m["tau"] = tau
    m["n_test"] = len(te_y)
    return m
