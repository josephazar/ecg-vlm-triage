"""HRV features with gradient boosting, refitted under the matched PTB-XL protocol.

In the original experiments this baseline was scored on its own 903-recording test set. Here it
gets the same 2,000 training patients, the same fold-9 threshold rule and the same fold-10
recordings as every other matched arm. Features and classifier are those of the original
train_baseline.py: time-domain HRV from lead I at 100 Hz (a 10-s record is one window), median
imputation fitted on the training patients, and HistGradientBoostingClassifier(max_iter=300,
learning_rate=0.05, max_depth=4, random_state=42).

    sbatch --partition=smp --cpus-per-task=2 --mem=6G -J rev-hrv code/job.sh hrv_gbm.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

from ecg_features import build_segment_table
from protocol import RESULTS, asset, manifest, operating_point, save_json, save_predictions, split
from statistics_ecg import estimates, paired

KEYS = ["hr_mean", "rr_std_ms", "rmssd", "cv"]
NAMES = [f"{k}_{s}" for k in KEYS for s in ("mean", "std", "max", "p90")] + [
    "frac_rrstd_gt120", "frac_rmssd_gt90", "frac_valid"]
COMPARATORS = ("prompt_capped", "prompt_shots2s7", "probe", "lora_2000_s42", "cnn_wave", "cnn_image")


def hrv_vector(signal, fs=100.0):
    """train_baseline.patient_hrv_features on one record (60-s windows, lead 0)."""
    table = build_segment_table(signal, fs, 60.0)
    valid = [s for s in table if s["valid"]]
    if not valid:
        return [np.nan] * len(NAMES)
    values = []
    for key in KEYS:
        v = np.array([s[key] for s in valid], dtype=float)
        values += [v.mean(), v.std(), v.max(), float(np.percentile(v, 90))]
    values.append(float(np.mean([s["rr_std_ms"] > 120 for s in valid])))
    values.append(float(np.mean([s["rmssd"] > 90 for s in valid])))
    values.append(len(valid) / max(1, len(table)))
    return values


def features(frame):
    # Assets hold the 12 leads as rows (I first); the original loader passed samples x leads.
    return np.array([hrv_vector(np.load(asset(rid, ".npy")).T.astype(np.float64)) for rid in frame.record_id])


def main():
    df = manifest()
    tr, va, te = (split(df, part) for part in ("train", "validation", "test"))
    X = {name: features(frame) for name, frame in (("tr", tr), ("va", va), ("te", te))}
    imputer = SimpleImputer(strategy="median").fit(X["tr"])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=42)
    model.fit(imputer.transform(X["tr"]), tr.label)
    p_va, p_te = (model.predict_proba(imputer.transform(X[k]))[:, 1] for k in ("va", "te"))
    threshold = operating_point(va.label, p_va)
    out = RESULTS / "hrv_gbm"
    save_predictions(out, va, p_va, threshold, "validation")
    save_predictions(out, te, p_te, threshold, "test")
    test = pd.read_csv(out / "test.csv")
    row = {"validation_auc": float(roc_auc_score(va.label, p_va)), "threshold": threshold,
           "invalid_records": {k: int(np.isnan(v).all(1).sum()) for k, v in X.items()}}
    row.update({k: v.item() if isinstance(v, np.generic) else v for k, v in estimates(test).items()})
    for name in COMPARATORS:
        contrast = paired(test, pd.read_csv(RESULTS / name / "test.csv"))
        row[f"minus_{name}"] = {key: float(contrast[key]) for key in ("difference", "lo", "hi")}
    save_json(out / "complete.json", {"features": NAMES, **row})
    print({k: v for k, v in row.items() if not isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
