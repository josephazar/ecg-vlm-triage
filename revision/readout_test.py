"""Score the validation-selected readouts of the readout sweep once on the test fold.

readout_sensitivity.py tuned a linear head and the rank-one readout on frozen features
(folds 1-8 for fitting, fold 9 for selection) and saved the best weights without touching
fold 10. This script loads exactly those weights, checks that they reproduce the recorded
validation AUC, locks a fold-9 threshold with the usual rule, scores fold 10 once, and
reports patient-cluster intervals and paired differences against LoRA, the logistic probe
and capped zero-shot.

    sbatch ... code/job.sh readout_test.py
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch import nn

from protocol import RESULTS, RUN, manifest, operating_point, save_json, save_predictions, split
from statistics_ecg import estimates, paired
from train_vlm import RankOneReadout

COMPARATORS = (("lora", "lora_2000_s42"), ("probe", "probe"), ("zero_shot_capped", "prompt_capped"),
               ("linear_head_3ep", "head_2000_s42"))


def cached_features():
    ids, parts = [], []
    for path in sorted((RUN / "feature_cache").glob("*.npz")):
        with np.load(path) as chunk:
            ids.extend(chunk["ids"].tolist())
            parts.append(chunk["features"])
    index = pd.Index(ids)
    assert index.is_unique
    return torch.from_numpy(np.concatenate(parts)).float(), index


def rows_of(values, index, frame):
    positions = index.get_indexer(frame.record_id)
    assert (positions >= 0).all(), "record missing from the feature cache"
    return values[positions]


def main():
    torch.set_num_threads(1)
    df = manifest()
    values, index = cached_features()
    sweep_dir = RESULTS / "readout_sensitivity"
    sweep = json.loads((sweep_dir / "complete.json").read_text())
    assert sweep["test_scored"] is False
    va, te = split(df, "validation"), split(df, "test")
    xv, xt = rows_of(values, index, va), rows_of(values, index, te)
    others = {name: pd.read_csv(RESULTS / folder / "test.csv") for name, folder in COMPARATORS}
    out_root = RESULTS / "readout_tuned"
    summary = []
    for winner in sweep["winners"]:
        arm = winner["arm"]
        width = values.shape[1]
        head = nn.Linear(width, 1) if arm == "linear" else RankOneReadout(width)
        head.load_state_dict(torch.load(sweep_dir / f"{arm}.pt", weights_only=True), strict=True)
        head.eval()
        with torch.no_grad():
            val_logits = head(xv).flatten().numpy()
            test_logits = head(xt).flatten().numpy()
        val_auc = float(roc_auc_score(va.label, val_logits))
        assert abs(val_auc - winner["validation_auc"]) < 1e-6, (arm, val_auc, winner["validation_auc"])
        threshold = operating_point(va.label, expit(val_logits))
        out = out_root / arm
        save_predictions(out, va, expit(val_logits), threshold, "validation", logit=val_logits)
        save_predictions(out, te, expit(test_logits), threshold, "test", logit=test_logits)
        test = pd.read_csv(out / "test.csv")
        row = {"arm": arm, "rate": winner["rate"], "epoch": winner["epoch"],
               "validation_auc": val_auc, "threshold": threshold}
        row.update(estimates(test))
        for name, other in others.items():
            contrast = paired(test, other)
            row[f"minus_{name}"] = contrast["difference"]
            row[f"minus_{name}_lo"] = contrast["lo"]
            row[f"minus_{name}_hi"] = contrast["hi"]
        summary.append(row)
        save_json(out / "complete.json", {"arm": arm, "rate": winner["rate"], "epoch": winner["epoch"],
                  "validation_auc": val_auc, "threshold": threshold, "test_scored_once": True,
                  "selection": sweep["selection"]})
        print(arm, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    pd.DataFrame(summary).to_csv(out_root / "summary.csv", index=False)


if __name__ == "__main__":
    main()
