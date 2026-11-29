"""Shared split, threshold and prediction-output conventions for the revision."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RUN = Path(os.environ["REVISION_RUN"])
RESULTS = RUN / "results"


def manifest(cohort="ptbxl"):
    df = pd.read_csv(RUN / f"{cohort}_manifest.csv")
    assert df.record_id.is_unique
    return df


def split(df, part, budget=2000):
    subset = df.loc[df.split.eq(part)].copy()
    if part == "train":
        subset = subset[subset.draw_order.lt(budget)]
        assert len(subset) == budget and subset.patient_id.is_unique
    return subset.reset_index(drop=True)


def asset(rid, extension):
    return (RUN / "assets" / rid).with_suffix(extension)


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def operating_point(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


def save_predictions(outdir, subset, scores, threshold, name, **extra):
    outdir.mkdir(parents=True, exist_ok=True)
    scores = np.asarray(scores, dtype=float)
    assert len(subset) == len(scores) and np.isfinite(scores).all()
    df = subset[["record_id", "patient_id", "label", "split"]].copy()
    df["abnormality_score"] = scores
    df["threshold"] = threshold
    df["prediction"] = (scores >= threshold).astype(int)
    for key, value in extra.items():
        df[key] = value
    tmp = outdir / (name + ".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(outdir / (name + ".csv"))
    print(name, len(df), "AUC", round(roc_auc_score(df.label, scores), 5), flush=True)

