"""Split the PTB-XL model's Chapman misses by what makes each recording abnormal.

Chapman calls a recording normal only if its single diagnosis is sinus rhythm, so sinus
bradycardia, sinus tachycardia and sinus irregularity make it abnormal. The PTB-XL label is
built from diagnostic statements and ignores these rhythm statements. Abnormal Chapman
recordings therefore fall into three groups:

  rate_only     every diagnosis besides sinus rhythm is one of the three sinus statements,
  rate_plus     one of the three sinus statements together with at least one other diagnosis,
  other         none of the three sinus statements.

For each group the script counts the misses of the locked PTB-XL model and gives the AUC
against all normal recordings, and it lists the other diagnoses of the missed rate_plus
recordings. It then rescores the same predictions under a label closer to PTB-XL's, with
rate_only recordings counted as normal, and with them left out.

    python chapman_strata.py <revision_dir> <datasets_dir>
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from reviewer_followup import join_predictions
from statistics_ecg import estimates

SINUS = "426783006"
BRADY = "426177001"
RATE = {BRADY: "bradycardia", "427084000": "tachycardia", "427393009": "irregularity"}


def diagnoses(paths, data):
    found = []
    for relpath in paths:
        header = (data / relpath).with_suffix(".hea").read_text()
        lines = [line.split(":", 1)[1] for line in header.splitlines() if line.startswith("#Dx:")]
        if len(lines) != 1:
            raise ValueError(f"Missing or ambiguous diagnoses for {relpath}")
        found.append({code.strip() for code in lines[0].split(",") if code.strip()})
    return found


def group(codes):
    if codes == {SINUS}:
        return "normal"
    rest = codes - {SINUS}
    if rest <= RATE.keys():
        return "rate_only"
    return "rate_plus" if rest & RATE.keys() else "other"


def scored(name, frame):
    out = {"analysis": name}
    out.update({k: v.item() if isinstance(v, np.generic) else v for k, v in estimates(frame).items()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision_dir", type=Path)
    parser.add_argument("datasets_dir", type=Path)
    args = parser.parse_args()
    evidence = args.revision_dir / "run_evidence"
    predictions = pd.read_csv(evidence / "predictions" / "lora_2000_s42" / "external.csv",
                              float_precision="round_trip")
    ext = join_predictions(predictions, pd.read_csv(evidence / "chapman_manifest.csv"), "external")
    ext["codes"] = diagnoses(ext.path, args.datasets_dir)
    ext["group"] = ext.codes.map(group)
    assert np.array_equal(ext.label, ext.group.ne("normal").astype(int))
    release = (args.datasets_dir / ext.path.iloc[0]).parents[3]
    names = pd.read_csv(release / "ConditionNames_SNOMED-CT.csv", dtype=str)
    names = dict(zip(names["Snomed_CT"], names["Full Name"]))
    # Frequent in the headers but missing from the release's list; named as in the
    # PhysioNet/CinC Challenge 2021 mapping (dx_mapping_unscored.csv, LVHV).
    names.setdefault("55827005", "left ventricular high voltage")

    missed = ext.label.eq(1) & ext.prediction.eq(0)
    normal = ext[ext.group.eq("normal")]
    rows = []
    for name in ("rate_only", "rate_plus", "other"):
        part = ext[ext.group.eq(name)]
        versus = scored(name, pd.concat([normal, part]))
        rows.append({"group": name, "records": len(part), "missed": int(missed[part.index].sum()),
                     "miss_rate": float(missed[part.index].mean()),
                     "missed_with_bradycardia": int((missed[part.index] & part.codes.map(lambda c: BRADY in c)).sum()),
                     "auc_vs_normal": versus["auc"], "auc_vs_normal_lo": versus["auc_lo"],
                     "auc_vs_normal_hi": versus["auc_hi"],
                     **{f"with_{label}": int(part.codes.map(lambda c: code in c).sum()) for code, label in RATE.items()}})
    output = args.revision_dir / "results"
    pd.DataFrame(rows).to_csv(output / "chapman_label_strata.csv", index=False)

    plus = ext[missed & ext.group.eq("rate_plus")]
    other = Counter(code for codes in plus.codes for code in codes - {SINUS} - RATE.keys())
    pd.DataFrame([{"code": code, "description": names.get(code, "Unmapped code"), "missed_rate_plus_records": n,
                   "share": n / len(plus)} for code, n in other.most_common()]).to_csv(
        output / "chapman_rate_plus_other_diagnoses.csv", index=False)

    relabelled = ext.copy()
    relabelled["label"] = relabelled.group.isin(["rate_plus", "other"]).astype(int)
    harmonized = [scored("chapman_label", ext), scored("rate_only_as_normal", relabelled),
                  scored("rate_only_left_out", ext[ext.group.ne("rate_only")])]
    pd.DataFrame(harmonized).to_csv(output / "chapman_harmonized.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.read_csv(output / "chapman_rate_plus_other_diagnoses.csv").head(12).to_string(index=False))
    print(pd.DataFrame(harmonized)[["analysis", "records", "abnormal", "auc", "auc_lo", "auc_hi",
                                    "sensitivity", "specificity"]].to_string(index=False))


if __name__ == "__main__":
    main()
