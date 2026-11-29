"""Fit the matched frozen-probe recipe on every cached layer and pooling; select on fold 9.

For each (layer, pooling) from layer_features.py: standardiser + L2 logistic regression
(C=0.05), fitted on the 2,000 training patients, threshold chosen on fold 9 with the usual
rule, fold 10 scored once. The configuration with the highest fold-9 AUC is reported as the
validation-selected probe; the full grid is an exploratory depth profile. Paired differences
use the same patient-cluster bootstrap as the other matched contrasts.

    sbatch ... code/job.sh layer_probe.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from protocol import RESULTS, RUN, manifest, operating_point, save_json, save_predictions, split
from statistics_ecg import estimates, paired

COMPARATORS = (("lora", "lora_2000_s42"), ("probe", "probe"), ("zero_shot_capped", "prompt_capped"))


def load_cache():
    ids, parts, layers, pools = [], [], None, None
    for path in sorted((RUN / "layer_cache").glob("*.npz")):
        with np.load(path) as chunk:
            ids.extend(chunk["ids"].tolist())
            parts.append(chunk["features"])
            if layers is None:
                layers, pools = chunk["layers"].tolist(), chunk["pools"].tolist()
            assert chunk["layers"].tolist() == layers and chunk["pools"].tolist() == pools
    index = pd.Index(ids)
    assert index.is_unique
    return np.concatenate(parts), index, layers, pools


def main():
    df = manifest()
    features, index, layers, pools = load_cache()
    assert set(index) == set(df.record_id), "layer cache does not cover the matched cohort"
    tr, va, te = (split(df, part) for part in ("train", "validation", "test"))
    pos = {name: index.get_indexer(frame.record_id) for name, frame in (("tr", tr), ("va", va), ("te", te))}
    others = {name: pd.read_csv(RESULTS / folder / "test.csv") for name, folder in COMPARATORS}
    reference = pd.read_csv(RESULTS / "probe" / "test.csv")
    root = RESULTS / "layer_probe"
    rows = []
    for j, layer in enumerate(layers):
        for k, pool in enumerate(pools):
            X = features[:, j, k]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=5000, random_state=42))
            model.fit(X[pos["tr"]], tr.label)
            p_va = model.predict_proba(X[pos["va"]])[:, 1]
            p_te = model.predict_proba(X[pos["te"]])[:, 1]
            threshold = operating_point(va.label, p_va)
            out = root / f"L{layer:02d}_{pool}"
            save_predictions(out, va, p_va, threshold, "validation")
            save_predictions(out, te, p_te, threshold, "test")
            test = pd.read_csv(out / "test.csv")
            row = {"layer": layer, "pooling": pool, "validation_auc": float(roc_auc_score(va.label, p_va)),
                   "threshold": threshold}
            row.update(estimates(test))
            for name, other in others.items():
                contrast = paired(test, other)
                row[f"minus_{name}"] = contrast["difference"]
                row[f"minus_{name}_lo"] = contrast["lo"]
                row[f"minus_{name}_hi"] = contrast["hi"]
            rows.append(row)
            print(layer, pool, round(row["validation_auc"], 4), round(row["auc"], 4), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(root / "summary.csv", index=False)
    # The final-layer, all-token cell re-fits the matched probe on re-extracted features.
    final = table[(table.layer == max(layers)) & (table.pooling == "all")].iloc[0]
    reference_auc = float(roc_auc_score(reference.label, reference.abnormality_score))
    best = table.loc[table.validation_auc.idxmax()]
    save_json(root / "complete.json", {
        "layers": layers, "pools": pools, "selection": "highest fold-9 AUC, first maximum",
        "selected": {"layer": int(best.layer), "pooling": best.pooling, "validation_auc": float(best.validation_auc),
                     "test_auc": float(best.auc), "test_auc_lo": float(best.auc_lo), "test_auc_hi": float(best.auc_hi),
                     "minus_lora": float(best.minus_lora), "minus_lora_lo": float(best.minus_lora_lo),
                     "minus_lora_hi": float(best.minus_lora_hi)},
        "reproduction_of_matched_probe": {"refit_test_auc": float(final.auc), "original_test_auc": reference_auc,
                                          "difference": float(final.auc - reference_auc)}})
    print("selected on validation:", dict(best), flush=True)
    print("matched-probe reproduction:", float(final.auc), "vs", reference_auc, flush=True)


if __name__ == "__main__":
    main()
