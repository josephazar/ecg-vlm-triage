"""
Plugin samplers: given a per-segment feature table and a budget K, return the
indices of the K segments to send to the (expensive) per-segment scorer.

Add a new strategy = add one function + one SAMPLERS entry. Every sampler has
the signature  sample(table, K, rng) -> list[int].

On a short ECG the table has ~1 row, so every sampler returns that single index
(K collapses to 1) -- the degenerate control case, handled uniformly.
"""
from __future__ import annotations
import numpy as np


def _valid(table):
    return [r for r in table if r.get("valid")]


def random_sampler(table, K, rng):
    rows = _valid(table) or table
    if len(rows) <= K:
        return [r["idx"] for r in rows]
    pick = rng.choice(len(rows), size=K, replace=False)
    return sorted(rows[i]["idx"] for i in pick)


def uniform_sampler(table, K, rng):
    """K evenly spaced segments across the recording (covers the whole timeline)."""
    rows = _valid(table) or table
    if len(rows) <= K:
        return [r["idx"] for r in rows]
    pos = np.linspace(0, len(rows) - 1, K).round().astype(int)
    return sorted({rows[i]["idx"] for i in pos})


def variance_sampler(table, K, rng):
    """K highest-variance segments (cheap 'something is happening here' heuristic)."""
    rows = _valid(table) or table
    if len(rows) <= K:
        return [r["idx"] for r in rows]
    rows = sorted(rows, key=lambda r: r["variance"], reverse=True)[:K]
    return sorted(r["idx"] for r in rows)


def hrv_kmeans_sampler(table, K, rng, seed: int = 42):
    """HRV-guided K-means: cluster segments in standardized HRV space, take the
    segment nearest each centroid (diverse coverage incl. anomalous segments).
    Uses StandardScaler instead of the old magic /100,/200,/100,/20 divisors so
    cluster geometry transfers across datasets."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    rows = _valid(table)
    if len(rows) <= K:
        return [r["idx"] for r in rows] or [t["idx"] for t in table[:K]]

    feats = np.array([[r["hr_mean"], r["rr_std_ms"], r["rmssd"], r["cv"]] for r in rows])
    feats = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=K, random_state=seed, n_init=10).fit(feats)

    chosen = []
    for c in range(K):
        members = np.where(km.labels_ == c)[0]
        if len(members) == 0:
            continue
        d = np.linalg.norm(feats[members] - km.cluster_centers_[c], axis=1)
        chosen.append(rows[members[int(np.argmin(d))]]["idx"])
    return sorted(set(chosen))


def repr_kmeans_sampler(table, K, rng):  # placeholder for Ke's image-representation clustering
    raise NotImplementedError(
        "Image-representation (CWT/MTF) clustering is Ke's contribution and is "
        "intentionally not implemented here (see review: overlaps paper_v2)."
    )


SAMPLERS = {
    "random": random_sampler,
    "uniform": uniform_sampler,
    "variance": variance_sampler,
    "hrv_kmeans": hrv_kmeans_sampler,
    # "repr_kmeans": repr_kmeans_sampler,   # Ke's side
}
