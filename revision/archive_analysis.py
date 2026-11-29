"""Regenerate the historical clinical tables and Icentia figure from archived scores."""
import argparse
import ast
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from statistics_ecg import estimates, holm, paired
from sampling_figure import make_sampling_figure, sampling_curves


def write_tables(measures, pairs, output):
    labels = {"ptbxl": "PTB-XL", "chapman": "Chapman"}
    columns = ["auc", "balanced_accuracy", "sensitivity", "specificity"]
    lines = [r"\begin{table}[htbp]\centering\scriptsize",
             r"\caption{Historical performance on each method's test cohort. Brackets give 95\% bootstrap intervals. PTB-XL resamples patients with all their ECGs. Chapman resamples recording IDs, which the supplementary CSV counts in its \texttt{patients} column. The file also gives thresholds and predictive values.}",
             r"\label{tab:historical}\setlength{\tabcolsep}{2pt}\begin{tabular}{lrcccc}\toprule",
             r"Method & Test ECGs & AUC & Balanced acc. & Sensitivity & Specificity\\\midrule"]
    for cohort, group in measures.groupby("cohort", sort=False):
        lines.append(r"\multicolumn{6}{l}{\textit{" + labels[cohort] + r"}}\\")
        for _, row in group.iterrows():
            left = [row.method.replace(" (seed 42)", " (42)"), f"{row.records:,}"]
            lines.append(" & ".join(left + [f"{row[k]:.3f}" for k in columns]) + r"\\")
            bounds = [f"[{row[k+'_lo']:.3f}, {row[k+'_hi']:.3f}]" for k in columns]
            lines.append(" & ".join(["", ""] + bounds) + r"\\")
    end = r"\bottomrule\end{tabular}\end{table}"
    (output / "historical_table.tex").write_text("\n".join(lines + [end, ""]))
    names = {"Single-lead CNN": "CNN", "Frozen probe": "Probe", "LoRA (seed 42)": "LoRA"}
    lines = [r"\begin{table}[htbp]\centering\scriptsize",
             r"\caption{Historical clinical comparisons on each pair's shared test recordings. Differences are A minus B. Paired intervals resample patients on PTB-XL and recording IDs on Chapman. The $p$ column gives Holm-adjusted record-level DeLong tests for these seven contrasts.}",
             r"\label{tab:pairs}\setlength{\tabcolsep}{2pt}\begin{tabular}{llrrrrr}\toprule",
             r"Cohort & A / B & ECGs & AUC$_A$ & AUC$_B$ & Diff. [95\% CI] & $p$\\\midrule"]
    for row in pairs.itertuples():
        contrast = f"{names.get(row.A, row.A)} / {names.get(row.B, row.B)}"
        diff = f"{row.difference:+.3f} [{row.lo:+.3f}, {row.hi:+.3f}]"
        p = r"$<10^{-6}$" if row.holm_p < 1e-6 else f"{row.holm_p:.3f}"
        lines.append(" & ".join([labels[row.cohort], contrast, f"{row.records:,}", f"{row.auc_a:.3f}",
                                f"{row.auc_b:.3f}", diff, p]) + r"\\")
    (output / "paired_table.tex").write_text("\n".join(lines + [end, ""]))


def paired_comparison(left, right, fast_delong):
    report = paired(left, right)
    both = left.merge(right, on="record_id", suffixes=("_a", "_b"), validate="one_to_one")
    both = both.sort_values("label_a", ascending=False)
    auc, cov = fast_delong(both[["abnormality_score_a", "abnormality_score_b"]].to_numpy().T,
                           int(both.label_a.sum()))
    variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    report["record_delong_p"] = 2 * norm.sf(abs(auc[0] - auc[1]) / np.sqrt(variance))
    return report


def training_multiplicity(meta, statements):
    """Replay the historical class-wise draw in its original metadata order."""
    mapping = statements.loc[statements.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    prefix = meta.iloc[:12000]
    classes = prefix.scp_codes.map(lambda s: {mapping[c] for c in ast.literal_eval(s) if c in mapping})
    pool = prefix.loc[prefix.strat_fold.lt(10) & classes.astype(bool)]
    abnormal = classes.loc[pool.index].map(lambda s: s != {"NORM"})
    rows = []
    for seed in (42, 0, 7):
        rng = np.random.default_rng(seed)
        selected = []
        for group in (pool.loc[abnormal], pool.loc[~abnormal]):
            selected.append(group.iloc[rng.permutation(len(group))[:1000]])
        draw = pd.concat(selected)
        assert len(draw) == 2000 and draw.index.is_unique
        assert not set(draw.patient_id) & set(prefix.loc[prefix.strat_fold.eq(10), "patient_id"])
        counts = draw.patient_id.value_counts().value_counts().sort_index()
        for ecgs, people in counts.items():
            rows.append({"seed": seed, "ecgs_per_patient": ecgs, "patients": people})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = args.datasets / "cluster_results"
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.datasets.resolve()))
    from delong import _fast_delong
    meta = pd.read_csv(args.datasets / "ptb-xl/ptbxl_database.csv").set_index("ecg_id")
    methods = {"Zero-shot": ("qwen_k1", "hrv_kmeans"), "Four-shot": ("fewshot", None),
               "HRV+GBM": ("baseline", "hrv_gbm"), "Single-lead CNN": ("baseline", "cnn1d"),
               "Frozen probe": ("probe", None), "LoRA (seed 42)": ("lora", None)}
    cells, summary = {}, []
    for ds in ("ptbxl", "chapman"):
        for name, (suffix, sampler) in methods.items():
            version = "r2" if suffix == "qwen_k1" else "r3"
            df = pd.read_csv(archive / f"results_{version}_{ds}_{suffix}_per_patient.csv")
            df = df[df.split.eq("test")]
            if sampler:
                df = df[df.sampler.eq(sampler)]
            if version == "r2":
                df = df[df.K.eq(1) & df.aggregator.eq("mean")]
            assert df.record_id.is_unique
            df["patient_id"] = (df.record_id.str.split("/").str[-1].astype(int).map(meta.patient_id)
                                if ds == "ptbxl" else df.record_id)
            assert df.patient_id.notna().all()
            df["abnormality_score"] = 10 - df.patient_score
            cells[ds, name] = df
            summary.append({"cohort": ds, "method": name, "normality_threshold": df.tau.iloc[0], **estimates(df)})
    measures = pd.DataFrame(summary)
    measures.to_csv(args.output / "historical_operating_points.csv", index=False)
    contrasts = [("ptbxl", "Four-shot", "Zero-shot"), ("ptbxl", "Single-lead CNN", "Zero-shot"),
                 ("ptbxl", "Frozen probe", "Zero-shot"), ("ptbxl", "LoRA (seed 42)", "Four-shot"),
                 ("ptbxl", "LoRA (seed 42)", "Zero-shot"), ("ptbxl", "LoRA (seed 42)", "Single-lead CNN"),
                 ("chapman", "LoRA (seed 42)", "Zero-shot")]
    results = []
    for ds, a, b in contrasts:
        report = paired_comparison(cells[ds, a], cells[ds, b], _fast_delong)
        results.append({"cohort": ds, "A": a, "B": b, **report})
    comparisons = pd.DataFrame(results)
    comparisons["holm_p"] = holm(comparisons.record_delong_p)
    comparisons.to_csv(args.output / "historical_paired.csv", index=False)
    write_tables(measures, comparisons, args.output)

    arms = []
    for suffix in ("multiseg", "v2"):
        scores = pd.read_csv(archive / f"results_r3_icentia_lora_{suffix}_per_patient.csv")
        test = scores.loc[scores.split.eq("test")].copy()
        test["patient_id"] = test.record_id
        test["abnormality_score"] = 10 - test.patient_score
        arms.append(test)
    icentia = paired_comparison(*arms, _fast_delong)
    pd.DataFrame([{"A": "fixed-six LoRA", "B": "larger LoRA", **icentia,
                   "multiplicity": "exploratory, unadjusted"}]).to_csv(
        args.output / "icentia_lora_paired.csv", index=False)
    statements = pd.read_csv(args.datasets / "ptb-xl/scp_statements.csv", index_col=0)
    training_multiplicity(meta, statements).to_csv(
        args.output / "historical_ptbxl_training_multiplicity.csv", index=False)

    curves = sampling_curves(archive / "results_r3_icentia_qwen_per_patient.csv")
    curves.to_csv(args.output / "icentia_sampling.csv", index=False)
    fig = make_sampling_figure(curves)
    fig.savefig(args.output / "icentia_qwen_sampling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

