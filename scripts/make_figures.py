#!/usr/bin/env python3
"""
Regenerate the cost-efficiency frontier figure from the committed results, and
print the adaptation-ladder AUCs recomputed from the released per-patient scores.

    python scripts/make_figures.py

The polished paper figures (ladder, clustering illustration, 12-lead-vs-Holter)
are shipped as PDFs/PNGs in results/figures/.
"""
import json
import os
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGDIR = os.path.join(RESULTS, "figures")


def frontier():
    """Cost-efficiency frontier: best AUC vs segment budget K, per sampler."""
    path = os.path.join(RESULTS, "results_r3_icentia_mock.json")
    if not os.path.exists(path):
        print("frontier: results_r3_icentia_mock.json missing, skipping")
        return
    rows = pd.DataFrame(json.load(open(path))["rows"])
    front = rows.groupby(["sampler", "K"]).auc.max().reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    styles = {"hrv_kmeans": ("HRV-guided clustering", "-o"), "uniform": ("uniform", "-s"),
              "random": ("random", "-^"), "variance": ("variance", "-d")}
    for s, (label, mk) in styles.items():
        d = front[front.sampler == s].sort_values("K")
        if len(d):
            ax.plot(d.K, d.auc, mk, label=label, markersize=6)
    ax.axhline(front.auc.max(), ls=":", c="gray", lw=1)
    ax.text(front.K.max() * 0.6, front.auc.max() + 0.01, "full-budget best",
            color="gray", fontsize=8, va="bottom")
    ax.set_xlabel("VLM calls per patient (K segments)")
    ax.set_ylabel("Best patient-level AUC (Icentia)")
    ax.set_title("Clustering as the efficiency front-end")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3); ax.set_ylim(0.5, 1.0)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "frontier_regenerated.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


def ladder_aucs():
    """Recompute held-out AUC for each rung from the released per-patient scores."""
    from ecg_vlm_triage.evaluation import auc

    print("\nAdaptation-ladder AUC recomputed from results/*_per_patient.csv:")
    for tag in ["fewshot", "probe", "lora", "baseline"]:
        for f in sorted(glob.glob(os.path.join(RESULTS, f"results_r3_ptbxl_{tag}_per_patient.csv"))):
            d = pd.read_csv(f)
            d = d[d["split"] == "test"] if "split" in d.columns else d
            for sampler, g in d.groupby(d.get("sampler", "all")):
                a = auc(g["patient_score"].tolist(), g["label"].tolist())
                print(f"  {os.path.basename(f):45s} [{sampler}]  AUC={a:.3f}  (n={len(g)})")


if __name__ == "__main__":
    frontier()
    ladder_aucs()
