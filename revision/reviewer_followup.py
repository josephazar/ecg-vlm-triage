"""Post-hoc reviewer analyses on the saved primary model and prompt predictions."""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_ecg import paired


def join_predictions(predictions, manifest, split):
    expected = manifest.loc[manifest.split.eq(split)]
    keys = ["record_id", "patient_id", "label", "split"]
    result = expected.merge(predictions, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not result["_merge"].eq("both").all():
        raise ValueError(f"Prediction and manifest IDs or labels differ for {split}")
    if not np.array_equal(result.prediction, result.abnormality_score.ge(result.threshold)):
        raise ValueError(f"Threshold and saved predictions differ for {split}")
    return result.drop(columns="_merge")


def subgroup(cohort, kind, code, description, sample):
    abnormal = sample.label.eq(1)
    flagged = sample.prediction.eq(1)
    normal_count, abnormal_count = int((~abnormal).sum()), int(abnormal.sum())
    fp, fn = int((~abnormal & flagged).sum()), int((abnormal & ~flagged).sum())
    return dict(cohort=cohort, group_type=kind, code=code, description=description,
                records=len(sample), reference_normal=normal_count, reference_abnormal=abnormal_count,
                false_positives=fp, false_negatives=fn,
                false_positive_rate=fp / normal_count if normal_count else np.nan,
                false_negative_rate=fn / abnormal_count if abnormal_count else np.nan)


def ptb_groups(sample, data):
    db = pd.read_csv(data / "ptb-xl" / "ptbxl_database.csv").set_index("ecg_id")
    codes = pd.read_csv(data / "ptb-xl" / "scp_statements.csv", index_col=0)
    indexed = db.loc[sample.record_id.str.split("/").str[-1].astype(int)].reset_index()
    statements = indexed.scp_codes.map(ast.literal_eval)
    diagnostics = codes[codes.diagnostic.eq(1)].diagnostic_class.dropna().to_dict()
    superclasses = statements.map(lambda entries: {diagnostics[c] for c in entries if c in diagnostics})
    assert superclasses.map(bool).all()
    assert np.array_equal(sample.label, superclasses.map(lambda s: int(s != {"NORM"})))
    rows = [subgroup("PTB-XL", "cohort", "all", "All held-out recordings", sample)]
    for name in sorted(set(diagnostics.values())):
        rows.append(subgroup("PTB-XL", "diagnostic_superclass", name, name,
                             sample.loc[superclasses.map(lambda s: name in s).to_numpy()]))
    rhythm = codes.loc[codes.rhythm.eq(1), "description"].to_dict()
    for code, description in rhythm.items():
        mask = statements.map(lambda s: code in s).to_numpy()
        if mask.any():
            rows.append(subgroup("PTB-XL", "rhythm_statement", code, description, sample.loc[mask]))
    missing = statements.map(lambda s: rhythm.keys().isdisjoint(s)).to_numpy()
    rows.append(subgroup("PTB-XL", "rhythm_annotation", "none_documented",
                         "No rhythm statement present", sample.loc[missing]))
    for flag in ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems"):
        documented = indexed[flag].fillna("").str.strip().ne("").to_numpy()
        for name, mask in [("documented", documented), ("not_documented", ~documented)]:
            rows.append(subgroup("PTB-XL", "quality_flag", flag + "_" + name,
                                 flag + " " + name.replace("_", " "), sample.loc[mask]))
    return rows


def chapman_groups(sample, data):
    sources = set((data / relpath).parents[3] for relpath in sample.path)
    if len(sources) != 1:
        raise ValueError("Expected a single Chapman release directory")
    dictionary = pd.read_csv(sources.pop() / "ConditionNames_SNOMED-CT.csv", dtype=str)
    descriptions = dict(zip(dictionary["Snomed_CT"], dictionary["Full Name"]))
    diagnoses = []
    for relpath in sample.path:
        header = (data / relpath).with_suffix(".hea").read_text()
        lines = [line.split(":", 1)[1] for line in header.splitlines() if line.startswith("#Dx:")]
        if len(lines) != 1:
            raise ValueError(f"Missing or ambiguous diagnoses for {relpath}")
        diagnoses.append({code.strip() for code in lines[0].split(",") if code.strip()})
    assert all(diagnoses)
    assert np.array_equal(sample.label, [int(codes != {"426783006"}) for codes in diagnoses])
    rows = [subgroup("Chapman", "cohort", "all", "All screened external recordings", sample)]
    for code in sorted(set.union(*diagnoses)):
        mask = [code in codes for codes in diagnoses]
        rows.append(subgroup("Chapman", "SNOMED_CT", code, descriptions.get(code, "Unmapped code"),
                             sample.loc[mask]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision_dir", type=Path)
    parser.add_argument("datasets_dir", type=Path)
    args = parser.parse_args()
    evidence = args.revision_dir / "run_evidence"
    predictions = evidence / "predictions"
    output = args.revision_dir / "results"
    manifest = pd.read_csv(evidence / "ptbxl_manifest.csv")
    def read(arm, filename="test.csv"):
        return pd.read_csv(predictions / arm / filename, float_precision="round_trip")

    primary = "lora_2000_s42"
    ptb = join_predictions(read(primary), manifest, "test")
    ext = join_predictions(read(primary, "external.csv"), pd.read_csv(evidence / "chapman_manifest.csv"),
                           "external")
    groups = ptb_groups(ptb, args.datasets_dir) + chapman_groups(ext, args.datasets_dir)
    pd.DataFrame(groups).to_csv(output / "heldout_diagnosis_errors.csv", index=False)
    arms = ["prompt_default", "prompt_capped", "prompt_short", "prompt_four42", "prompt_four7"]
    frames = {arm: join_predictions(read(arm), manifest, "test") for arm in arms}
    contrasts = [("prompt_capped", "prompt_default"), ("prompt_short", "prompt_capped"),
                 ("prompt_four42", "prompt_capped"), ("prompt_four7", "prompt_capped"),
                 ("prompt_four7", "prompt_four42")]
    rows = [dict(arm_a=a, arm_b=b, **paired(frames[a], frames[b])) for a, b in contrasts]
    probe = join_predictions(read("probe"), manifest, "test")
    rows.append(dict(arm_a=primary, arm_b="probe", **paired(ptb, probe)))
    pd.DataFrame(rows).to_csv(output / "reviewer_paired_auc.csv", index=False)


if __name__ == "__main__":
    main()
