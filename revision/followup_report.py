"""Validate the two Hélios follow-ups and compute their supplementary tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from protocol import operating_point
from statistics_ecg import estimates, paired
from summarize import prompt_diagnostics, verified_predictions


def readout(evidence, output):
    root = evidence / "predictions/readout_sensitivity"
    info = json.loads((root / "complete.json").read_text())
    history = pd.read_csv(root / "history.csv")
    keys = ["arm", "rate", "epoch"]
    grid = pd.MultiIndex.from_product([["linear", "rank_one"], [1e-4, 3e-4, 1e-3], range(1, 31)])
    assert set(history.set_index(keys).index) == set(grid) and len(history) == len(grid)
    assert info["train_records"] == 2000 and info["validation_records"] == 2146
    assert info["test_scored"] is False and np.isfinite(history.validation_auc).all()
    rows = []
    for arm, block in history.groupby("arm"):
        for cap in (3, 10, 30):
            allowed = block[block.epoch.le(cap)].sort_values(["rate", "epoch"])
            best = allowed.loc[allowed.validation_auc.idxmax()]
            rows.append(dict(arm=arm, epoch_cap=cap, rate=best.rate, epoch=best.epoch,
                             validation_auc=best.validation_auc))
        winner = next(w for w in info["winners"] if w["arm"] == arm)
        for field in ("rate", "epoch", "validation_auc"):
            assert np.isclose(rows[-1][field], winner[field])
    pd.DataFrame(rows).to_csv(output / "readout_validation_best.csv", index=False)


def confusion_counts(evidence, output):
    tables = []
    for filename in ("controlled_operating_points.csv", "structured_prompt_operating_point.csv"):
        table = pd.read_csv(output / filename)
        if "cohort" not in table:
            table["cohort"] = "test"
        for row in table.itertuples():
            frame = pd.read_csv(evidence / "predictions" / row.arm / (row.cohort + ".csv"))
            counts = pd.crosstab(frame.label, frame.prediction).reindex(index=[0, 1], columns=[0, 1],
                                                                        fill_value=0)
            tn, fp, fn, tp = counts.to_numpy().ravel()
            assert len(frame) == row.records and tp + fn == row.abnormal
            assert np.isclose(tp / (tp + fn), row.sensitivity) and np.isclose(tn / (tn + fp), row.specificity)
            tables.append(dict(arm=row.arm, split=row.cohort, records=len(frame), threshold=row.threshold,
                               true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp))
    pd.DataFrame(tables).to_csv(output / "confusion_counts.csv", index=False)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("revision_dir", type=Path)
    root = arg.parse_args().revision_dir
    evidence, output = root / "run_evidence", root / "results"
    readout(evidence, output)
    manifest = pd.read_csv(evidence / "ptbxl_manifest.csv")
    parent = evidence / "predictions"
    arm = "prompt_structured"
    def verified(name, split):
        info = json.loads((parent / name / "complete.json").read_text())
        return verified_predictions(parent / name / f"{split}.csv", manifest[manifest.split.eq(split)],
                                    info["threshold"])
    val, test = (verified(arm, split) for split in ("validation", "test"))
    threshold = operating_point(val.label, val.abnormality_score)
    assert threshold == test.threshold.iloc[0] and threshold == val.threshold.iloc[0]
    assert set(val.patient_id).isdisjoint(test.patient_id)
    diag = prompt_diagnostics(test)
    model = LogisticRegression(C=1e4, max_iter=3000).fit(val[["abnormality_score"]], val.label)
    brier = brier_score_loss(test.label, model.predict_proba(test[["abnormality_score"]])[:, 1])
    row = {"arm": arm, "threshold": threshold, "validation_calibrated_brier": brier,
           **estimates(test), **diag}
    pd.DataFrame([row]).to_csv(output / "structured_prompt_operating_point.csv", index=False)
    rows = []
    for other in ("prompt_capped", "prompt_short"):
        rows.append(dict(arm_a=arm, arm_b=other, **paired(test, verified(other, "test"))))
    pd.DataFrame(rows).to_csv(output / "structured_prompt_paired.csv", index=False)
    confusion_counts(evidence, output)


if __name__ == "__main__":
    main()
