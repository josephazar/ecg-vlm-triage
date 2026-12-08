#!/usr/bin/env python3
"""
Fast DeLong test for the difference between two correlated ROC AUCs, i.e. two scorers
evaluated on the same test patients (for example the VLM and a trained baseline).
Implements the fast DeLong algorithm of Sun & Xu (2014). Returns both AUCs and the
two-sided p-value.

CLI: compare a scorer's per-patient scores against a baseline's, on the shared test set.
The files are grids (several sampler,K,aggregator rows per patient), so both --a-cell
and --b-cell are required. Each must select exactly one row per record_id; duplicate
or misaligned rows would corrupt the paired test.
From the repository root:
  python src/ecg_vlm_triage/stats.py \
    --a results/results_r2_ptbxl_qwen_k1_per_patient.csv --a-cell hrv_kmeans,1,mean \
    --b results/results_r3_ptbxl_baseline_per_patient.csv --b-cell hrv_gbm,0,proba
Score convention (must match across files): patient_score is a normality score
(higher = normal); it is converted to an abnormality score (10 - patient_score), so
higher = more likely abnormal.
"""
from __future__ import annotations
import numpy as np


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = _midrank(pos[r, :]); ty[r, :] = _midrank(neg[r, :])
        tz[r, :] = _midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01); sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true, score_a, score_b):
    """Returns (auc_a, auc_b, p_value) for H0: AUC_a == AUC_b on the same samples."""
    from scipy import stats
    y_true = np.asarray(y_true); order = (-y_true).argsort(kind="mergesort")
    label_1_count = int(y_true.sum())
    preds = np.vstack((np.asarray(score_a, float), np.asarray(score_b, float)))[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    l = np.array([[1, -1]])
    var = l.dot(cov).dot(l.T)[0, 0]
    if not np.isfinite(var) or var <= 0:
        # degenerate (e.g. only one positive or one negative in the shared test set)
        p = 1.0 if aucs[0] == aucs[1] else float("nan")
    else:
        z = (aucs[0] - aucs[1]) / np.sqrt(var)
        p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(p)


if __name__ == "__main__":
    import argparse, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--a-cell", required=True, help="sampler,K,aggregator that selects one row per patient in file A")
    ap.add_argument("--b-cell", required=True, help="sampler,K,aggregator that selects one row per patient in file B")
    args = ap.parse_args()

    def pick(f, cell):
        d = pd.read_csv(f); d = d[d.split == "test"]
        s, k, a = cell.split(","); d = d[(d.sampler == s) & (d.K == int(k)) & (d.aggregator == a)]
        di = d.set_index("record_id")
        assert not di.index.has_duplicates, (
            f"{f}: cell {cell} leaves >1 row per record_id -- pick a single (sampler,K,aggregator).")
        # abnormality score = 10 - normality (higher = more likely abnormal)
        return di["patient_score"].apply(lambda v: 10 - v), di["label"]

    sa, ya = pick(args.a, args.a_cell); sb, yb = pick(args.b, args.b_cell)
    common = sa.index.intersection(sb.index)            # align on shared test patients
    if len(common) == 0:
        raise SystemExit(f"no shared test record_ids (A had {len(sa)}, B had {len(sb)}); "
                         f"check that both files come from the same cohort and format")
    dropped = (len(sa) - len(common)) + (len(sb) - len(common))
    y = ya.loc[common].values
    auc_a, auc_b, p = delong_roc_test(y, sa.loc[common].values, sb.loc[common].values)
    print(f"n={len(common)} (dropped {dropped} non-shared)  AUC_a={auc_a:.3f}  AUC_b={auc_b:.3f}  "
          f"diff={auc_a-auc_b:+.3f}  p={p:.4g}")
