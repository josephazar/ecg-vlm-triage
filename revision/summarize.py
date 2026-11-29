"""Validate every planned run before emitting publication tables and predictions summaries."""
import json
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from protocol import RESULTS, RUN, manifest, operating_point
from statistics_ecg import estimates, paired


def interval(row, name):
    return f"{row[name]:.3f} [{row[name+'_lo']:.3f}, {row[name+'_hi']:.3f}]"


def verified_predictions(path, expected, threshold):
    frame = pd.read_csv(path, float_precision="round_trip")
    matched = frame.merge(expected, on="record_id", how="outer", validate="one_to_one", indicator=True)
    assert matched._merge.eq("both").all(), path
    for key in ("patient_id", "label", "split"):
        assert matched[key+"_x"].equals(matched[key+"_y"]), (path, key)
    assert np.isfinite(frame.abnormality_score).all()
    assert (frame.threshold == threshold).all(), path
    assert np.array_equal(frame.prediction, (frame.abnormality_score >= threshold).astype(int)), path
    return frame


def prompt_diagnostics(frame):
    # Compare the historical last-integer rule with an explicit score or a numerical reply.
    def explicit(reply):
        clean = str(reply).replace("*", "").replace("\x60", "").strip()
        match = re.search(r"\b(?:normality\s+)?score\s*[:=]\s*(10|[1-9])\b", clean, flags=re.I)
        if match is None:
            match = re.fullmatch(r"(10|[1-9])(?:\s*/\s*10)?[.!]?", clean)
        return float(match.group(1)) if match else np.nan

    score = frame.response.map(explicit)
    recognised = score.notna()
    disagreement = (10 - score[recognised] != frame.loc[recognised, "abnormality_score"])
    return {"records": len(frame), "fallbacks_last_integer": int((~frame.parse_ok).sum()),
            "explicit_scores": int(recognised.sum()), "disagreements_on_explicit": int(disagreement.sum()),
            "explicit_parser_auc_with_midpoint_fallback": roc_auc_score(frame.label, 10 - score.fillna(5)),
            "median_grid_h": frame.grid_h.median(), "median_grid_w": frame.grid_w.median()}


def main():
    arms = {"prompt_default": "Zero-shot, default resolution", "prompt_capped": "Zero-shot, capped",
            "prompt_short": "Zero-shot, shorter prompt", "prompt_four42": "Four-shot, set A",
            "prompt_four7": "Four-shot, set B", "probe": "Frozen logistic probe",
            "cnn_wave": "12-lead waveform CNN", "cnn_image": "Rendered-image CNN",
            "readout_lora_2000_s42": "Readout-only LoRA", "code_probe": "CODE waveform probe"}
    for arm, title in [("head", "Classifier only"), ("lora", "Attention LoRA")]:
        for size, seed in [(2000, 42), (500, 42), (1000, 42), (2000, 0), (2000, 7)]:
            arms[f"{arm}_{size}_s{seed}"] = f"{title}, {size:,}, seed {seed}"
    ptb, ext = manifest(), manifest("chapman")
    summaries, predictions = [], {}
    output = RUN / "publication"
    output.mkdir(exist_ok=True)
    for folder, name in arms.items():
        path = RESULTS / folder
        completion = json.loads((path / "complete.json").read_text())
        development = verified_predictions(path / "validation.csv", ptb[ptb.split.eq("validation")],
                                           completion["threshold"])
        assert operating_point(development.label, development.abnormality_score) == completion["threshold"]
        # Fit a score-to-risk mapping once on validation, including for ordinal ratings.
        calibration = LogisticRegression(C=1e4, max_iter=3000).fit(
            development[["abnormality_score"]], development.label)
        for part in (["test", "external"] if folder == "lora_2000_s42" else ["test"]):
            expected = ptb[ptb.split.eq("test")] if part == "test" else ext
            frame = verified_predictions(path / (part + ".csv"), expected, completion["threshold"])
            row = estimates(frame)
            risk = calibration.predict_proba(frame[["abnormality_score"]])[:, 1]
            summaries.append({"arm": folder, "method": name, "cohort": part,
                              "threshold": completion["threshold"],
                              "validation_calibrated_brier": brier_score_loss(frame.label, risk), **row})
            predictions[folder, part] = frame
    out = pd.DataFrame(summaries)
    out.to_csv(output / "controlled_operating_points.csv", index=False)
    parsing = {arm: prompt_diagnostics(predictions[arm, "test"]) for arm in arms if arm.startswith("prompt_")}
    pd.DataFrame.from_dict(parsing, orient="index").rename_axis("arm").to_csv(output / "prompt_diagnostics.csv")
    comparator = "lora_2000_s42"
    contrasts = []
    for other in ("prompt_capped", "head_2000_s42", "readout_lora_2000_s42", "cnn_wave", "cnn_image", "code_probe"):
        diff = paired(predictions[comparator, "test"], predictions[other, "test"])
        contrasts.append({"comparator": other, **diff})
    pd.DataFrame(contrasts).to_csv(output / "controlled_paired.csv", index=False)
    profile = pd.read_csv(RESULTS / "holter_profile.csv")
    assert len(profile) == 24 and not profile.duplicated(["record_id", "sampler", "K"]).any()
    assert (profile.K == profile.calls).all() and (profile.end_to_end_s > 0).all()
    timing = profile.groupby(["sampler", "K"]).median(numeric_only=True)
    timing.to_csv(output / "sampling_time.csv")
    clinical = out.loc[out.cohort.eq("test")].set_index("arm")
    rows = []
    for folder in ("prompt_default", "prompt_capped", "prompt_short", "prompt_four42", "prompt_four7",
                   "probe", "head_2000_s42", "readout_lora_2000_s42", "cnn_wave", "cnn_image", "code_probe", comparator):
        r = clinical.loc[folder]
        measures = ("auc", "balanced_accuracy", "sensitivity", "specificity")
        name = r.method.split(", 2,000")[0]
        rows.append(" & ".join([name] + [f"{r[key]:.3f}" for key in measures]) + r"\\")
        bounds = [f"[{r[key+'_lo']:.3f}, {r[key+'_hi']:.3f}]" for key in measures]
        rows.append(" & ".join([""] + bounds) + r"\\")
    table = "\n".join(rows)
    budget_rows = []
    for size, seed in [(500, 42), (1000, 42), (2000, 42), (2000, 0), (2000, 7)]:
        a = clinical.loc[f"head_{size}_s{seed}"]; b = clinical.loc[f"lora_{size}_s{seed}"]
        budget_rows.append(f"{size:,} & {seed} & {a.auc:.3f} & {b.auc:.3f} " + r"\\")
    p = contrasts[0]
    transfer = out.loc[out.cohort.eq("external")].iloc[0]
    effects = {r["comparator"]: r for r in contrasts}
    def paired_interval(arm):
        r = effects[arm]
        return f"{r['difference']:+.3f} (95\\% CI {r['lo']:+.3f} to {r['hi']:+.3f})"

    head_effect = effects["head_2000_s42"]
    if head_effect["lo"] > 0:
        head_interpretation = "Attention adaptation improved discrimination over the trained linear readout on this test cohort."
    elif head_effect["hi"] < 0:
        head_interpretation = "The trained linear readout ranked this cohort more accurately than attention adaptation."
    else:
        head_interpretation = "The interval includes zero and leaves the incremental contribution of attention adaptation uncertain."
    text = r"""\subsection{Controlled experiments on a common held-out cohort}\label{sec:matchedresults}
All methods in Table~\ref{tab:controlled} scored the same NTEST test recordings from NPAT patients.
The primary paired AUC difference for attention LoRA versus capped zero-shot scoring was DELTA
(95\% patient-cluster bootstrap interval LO to HI). The classifier-only and LoRA models used the same
training recordings, prompt, pooling operation, loss and validation criterion.
The median image grids for the default and capped original prompts were GRIDDEFAULT and GRIDCAPPED
patches. Under the capped prompt, the historical last-integer parser used its fallback on FALLBACK
records. A secondary parser restricted to explicit scores or numerical replies gave AUC PARSERAUC
with a midpoint fallback. The accompanying file reports coverage and disagreements for each prompt.
\begin{table}[htbp]\centering\scriptsize
\caption{PTB-XL controls. Supervised models in this table use 2,000 training ECGs and seed 42.
Fold 9 determines thresholds. Brackets give 95\% patient-cluster intervals for all four measures.}
\label{tab:controlled}\setlength{\tabcolsep}{2pt}\begin{tabular}{lcccc}\toprule
Method & AUC & Balanced acc. & Sensitivity & Specificity\\ \midrule
TABLE
\bottomrule\end{tabular}\end{table}
\paragraph{Contribution of attention adaptation.} On the same test ECGs, attention LoRA minus
the trained linear readout gave an AUC difference of HEADEFFECT. HEADINTERPRET
The difference against a rank-one update confined to the readout was RANKEFFECT. The differences
against the waveform CNN, image CNN and pretrained CODE probe were WAVEEFFECT, IMAGEEFFECT and
CODEEFFECT, respectively. These are secondary paired comparisons using the same patient resamples.
\begin{table}[htbp]\centering\small
\caption{Test AUC by nested training budget and training seed on PTB-XL. At 2,000 ECGs the patient draw is fixed across seeds.}
\label{tab:budget}\begin{tabular}{rrcc}\toprule Training ECGs & Seed & Classifier-only AUC & LoRA AUC\\ \midrule
BUDGET
\bottomrule\end{tabular}\end{table}
\paragraph{External evaluation.} The frozen seed-42 PTB-XL adapter and classifier ranked NEXT Chapman
recordings with AUC EXT. At the locked PTB-XL threshold of OPTTHRESH, sensitivity was ESEN and
specificity was ESPE. The validation-calibrated Brier score was BRIER. This evaluation uses
the Chapman label definition and its observed prevalence.
"""
    values = {"NTEST": p["records"], "NPAT": p["patients"], "DELTA": f"{p['difference']:+.3f}",
              " LO ": f" {p['lo']:+.3f} ", " HI)": f" {p['hi']:+.3f})", "TABLE": table,
              "BUDGET": "\n".join(budget_rows), "NEXT": transfer.records, "EXT": interval(transfer, "auc"),
              "OPTTHRESH": f"{transfer.threshold:.4f}", "ESEN": f"{transfer.sensitivity:.3f}", "ESPE": f"{transfer.specificity:.3f}",
              "BRIER": f"{transfer.validation_calibrated_brier:.3f}"}
    for key, arm in [("GRIDDEFAULT", "prompt_default"), ("GRIDCAPPED", "prompt_capped")]:
        values[key] = f"{parsing[arm]['median_grid_h']:g} by {parsing[arm]['median_grid_w']:g}"
    values["FALLBACK"] = parsing["prompt_capped"]["fallbacks_last_integer"]
    values["PARSERAUC"] = f"{parsing['prompt_capped']['explicit_parser_auc_with_midpoint_fallback']:.3f}"
    values.update(HEADEFFECT=paired_interval("head_2000_s42"), HEADINTERPRET=head_interpretation,
                  RANKEFFECT=paired_interval("readout_lora_2000_s42"), WAVEEFFECT=paired_interval("cnn_wave"),
                  IMAGEEFFECT=paired_interval("cnn_image"), CODEEFFECT=paired_interval("code_probe"))
    for key, value in values.items():
        text = text.replace(key, str(value))
    def digits(x):
        return f"{x:.3f}"
    response_values = {
        "newtestn": str(p["records"]), "newpatients": str(p["patients"]),
        "newlora": digits(clinical.loc[comparator,"auc"]),
        "newhead": digits(clinical.loc["head_2000_s42","auc"]),
        "newreadout": digits(clinical.loc["readout_lora_2000_s42","auc"]),
        "newnative": digits(clinical.loc["prompt_default","auc"]),
        "newcapped": digits(clinical.loc["prompt_capped","auc"]),
        "newwave": digits(clinical.loc["cnn_wave","auc"]),
        "newimage": digits(clinical.loc["cnn_image","auc"]),
        "newspecialist": digits(clinical.loc["code_probe","auc"]),
        "newext": digits(transfer.auc), "newextn": str(transfer.records),
        "newsmall": digits(clinical.loc["lora_500_s42","auc"]),
        "newmid": digits(clinical.loc["lora_1000_s42","auc"]),
        "newshort": digits(clinical.loc["prompt_short","auc"]),
        "newfoura": digits(clinical.loc["prompt_four42","auc"]),
        "newfourb": digits(clinical.loc["prompt_four7","auc"])}
    (output / "reviewer_numbers.tex").write_text("".join(
        "\\newcommand{\\" + key + "}{" + val + "}\n" for key, val in response_values.items()))
    temp = output / "controlled_results.tmp"
    temp.write_text(text)
    temp.replace(output / "controlled_results.tex")
    manuscript = RUN / "manuscript"
    if manuscript.is_dir():
        for name in ("controlled_results.tex", "reviewer_numbers.tex"):
            shutil.copyfile(output / name, manuscript / "results" / name)
        sources = ["paper_sn_revised.tex", "controlled_methods.tex", "references.bib", "sn-basic.bst",
                   "sn-jnl.cls", "results/icentia_qwen_sampling.pdf", "results/historical_table.tex",
                   "results/paired_table.tex", "results/controlled_results.tex", "results/reviewer_numbers.tex"]
        if (manuscript / "results/followup_results.tex").is_file():
            sources.append("results/followup_results.tex")
        draft = RUN / "editable_manuscript.tmp"
        with ZipFile(draft, "w", compression=ZIP_DEFLATED) as zipfile:
            for name in sources:
                zipfile.write(manuscript / name, name)
        draft.replace(RUN / "editable_manuscript.zip")
    print("Verified all predictions, fixed thresholds, patient IDs and profile cells.")


if __name__ == "__main__":
    main()

