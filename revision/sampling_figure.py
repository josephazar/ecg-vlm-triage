"""Archived Qwen segment-selection results on held-out Icentia recordings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from statistics_ecg import estimates


def sampling_curves(path):
    grid = pd.read_csv(path)
    grid = grid[grid.split.eq("test")].copy()
    grid["patient_id"] = grid.record_id
    grid["abnormality_score"] = 10 - grid.patient_score
    curves = []
    for (sampler, k, agg), df in grid[grid.aggregator.isin(["mean", "min"])].groupby(["sampler", "K", "aggregator"]):
        curves.append({"sampler": sampler, "K": k, "aggregator": agg, **estimates(df)})
    curves = pd.DataFrame(curves)
    return curves


def make_sampling_figure(curves):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for method, name, color in [("uniform", "Uniform", "#17745b"), ("hrv_kmeans", "HRV clustering", "#84365a")]:
        sel = curves[(curves.sampler == method) & (curves.aggregator == "mean")]
        ax.plot(sel.K, sel.auc, "o-", color=color, label=name)
        ax.fill_between(sel.K, sel.auc_lo, sel.auc_hi, color=color, alpha=.13)
    ax.axhline(.5, color="gray", linewidth=.8, linestyle=":")
    ax.set(ylabel="AUC with mean pooling", ylim=(0, 1))
    ax.legend(frameon=False)
    sel = curves[(curves.sampler == "hrv_kmeans") & (curves.aggregator == "min")]
    for key, name, color in [("sensitivity", "Sensitivity", "#214c88"), ("specificity", "Specificity", "#ab5525")]:
        bx.plot(sel.K, sel[key], "o-", color=color, label=name)
        bx.fill_between(sel.K, sel[key+"_lo"], sel[key+"_hi"], color=color, alpha=.13)
    bx.set(ylabel="Catch-any operating point", ylim=(-.03, 1.03))
    bx.legend(frameon=False, loc="center right")
    for axis in (ax, bx):
        axis.set(xlabel="Segments per recording", xticks=[5, 10, 15, 25, 50])
        axis.spines[["top", "right"]].set_visible(False)
    return fig
