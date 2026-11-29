"""Recording-weighted estimates and percentile intervals under patient resampling."""
import numpy as np
import pandas as pd

MEASURES = ("auc", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv")


class WeightedMetrics:
    def __init__(self, labels, scores, predictions):
        self.y = np.asarray(labels, dtype=int)
        self.rank = np.unique(scores, return_inverse=True)[1]
        self.pred = np.asarray(predictions, dtype=int)
        self.bins = self.rank.max() + 1

    def __call__(self, weight):
        positives = weight * self.y
        negatives = weight * (1 - self.y)
        pw = np.bincount(self.rank, weights=positives, minlength=self.bins)
        nw = np.bincount(self.rank, weights=negatives, minlength=self.bins)
        tp, fp = np.sum(positives * self.pred), np.sum(negatives * self.pred)
        pos, neg = positives.sum(), negatives.sum()
        tn, fn = neg - fp, pos - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            auc = (pw * (np.cumsum(nw) - .5 * nw)).sum() / (pos * neg)
            sens, spec = tp / pos, tn / neg
            return np.array([auc, (sens + spec) / 2, sens, spec, tp / (tp + fp), tn / (tn + fn)])


def estimates(frame, draws=2000):
    metric = WeightedMetrics(frame.label, frame.abnormality_score, frame.prediction)
    groups = pd.factorize(frame.patient_id, sort=True)[0]
    n = groups.max() + 1
    rng = np.random.default_rng(27)
    points = metric(np.ones(len(groups)))
    samples = np.empty((draws, len(MEASURES)))
    for b in range(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        samples[b] = metric(weights[groups])
    ci = np.full((2, len(MEASURES)), np.nan)
    for j in range(len(MEASURES)):
        valid = samples[:, j][np.isfinite(samples[:, j])]
        if len(valid):
            ci[:, j] = np.quantile(valid, [.025, .975])
    row = {"records": len(frame), "patients": n, "abnormal": int(frame.label.sum())}
    for j, key in enumerate(MEASURES):
        row[key], row[key + "_lo"], row[key + "_hi"] = points[j], ci[0, j], ci[1, j]
    return row


def paired(left, right, draws=2000):
    both = left.merge(right, on="record_id", suffixes=("_a", "_b"), validate="one_to_one")
    assert len(both) and (both.label_a == both.label_b).all() and (both.patient_id_a == both.patient_id_b).all()
    a = WeightedMetrics(both.label_a, both.abnormality_score_a, both.prediction_a)
    b = WeightedMetrics(both.label_b, both.abnormality_score_b, both.prediction_b)
    groups = pd.factorize(both.patient_id_a, sort=True)[0]
    n = groups.max() + 1
    weight = np.ones(len(both))
    va, vb = a(weight)[0], b(weight)[0]
    rng = np.random.default_rng(27)
    values = []
    for _ in range(draws):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[groups]
        values.append(a(w)[0] - b(w)[0])
    lo, hi = np.nanquantile(values, [.025, .975])
    return {"records": len(both), "patients": n, "auc_a": va, "auc_b": vb, "difference": va-vb,
            "lo": lo, "hi": hi}


def holm(values):
    p = np.array(values)
    order = p.argsort()
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result

