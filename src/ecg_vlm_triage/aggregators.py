"""
Plugin aggregators: fuse K per-segment normality scores (1-10, higher = more
normal) into ONE patient-level normality score (1-10). A single threshold tau is
applied downstream: score >= tau -> Normal, else Abnormal.

This is the paper's centerpiece. The existing MIT-BIH run already shows the
phenomenon: on identical segment scores, MIN -> 8.3% normal specificity vs
MEAN -> 75%. Every operator below returns a normality score so the threshold
sweep / AUC is comparable across operators.

Signature: aggregate(scores: list[float], feats: list[dict] | None) -> float
"""
from __future__ import annotations
import numpy as np

# per-segment cut used only by vote (and as the reference point for top_k intuition)
SEG_TAU = 6.5


def agg_min(scores, feats=None):
    """Most conservative: the single most-abnormal segment decides. 1-(1-p)^K
    false-positive blow-up -> destroys specificity as K grows."""
    return float(np.min(scores))


def agg_mean(scores, feats=None):
    return float(np.mean(scores))


def agg_max(scores, feats=None):
    """Most lenient: one clearly-normal segment clears the patient."""
    return float(np.max(scores))


def make_top_k(k: int):
    """k-th most-abnormal segment's score. Patient flagged abnormal iff at least
    k segments are below tau  <=>  the k-th smallest score is below tau.
    k=1 reduces to MIN; larger k is a softened, noise-robust MIN."""
    def agg(scores, feats=None):
        s = np.sort(scores)
        return float(s[min(k, len(s)) - 1])
    agg.__name__ = f"top{k}"
    return agg


def agg_hrv_weighted(scores, feats):
    """Weighted mean, weighting each segment by how anomalous its HRV is
    (z-ish anomaly from rr_std, rmssd, cv). Anomalous segments pull the patient
    score harder, without the brittleness of a hard MIN."""
    if not feats:
        return float(np.mean(scores))
    anom = []
    for f in feats:
        a = (max(0.0, (f.get("rr_std_ms", 0) - 60) / 60)
             + max(0.0, (f.get("rmssd", 0) - 40) / 40)
             + max(0.0, (f.get("cv", 0) - 8) / 8))
        anom.append(a)
    w = np.array(anom) + 0.1            # floor so all segments count a little
    return float(np.average(scores, weights=w))


def agg_vote(scores, feats=None):
    """Majority vote: patient normality = 10 * (fraction of normal segments).
    Use tau=5.0 downstream for a true majority rule."""
    normal_frac = np.mean([1.0 if s >= SEG_TAU else 0.0 for s in scores])
    return float(10.0 * normal_frac)


AGGREGATORS = {
    "min": agg_min,
    "mean": agg_mean,
    "max": agg_max,
    "top3": make_top_k(3),
    "top5": make_top_k(5),
    "hrv_weighted": agg_hrv_weighted,
    "vote": agg_vote,
}
