#!/usr/bin/env python3
"""
Regenerate the cost-efficiency frontier figure from the committed results, and
print the adaptation-ladder AUCs recomputed from the released per-patient scores.

    python scripts/make_figures.py

The polished paper figures (ladder, clustering illustration, 12-lead-vs-Holter)
are shipped as PDFs/PNGs in results/figures/.
"""
import sys
from pathlib import Path
import os
import glob


import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "revision"))
from sampling_figure import make_sampling_figure, sampling_curves

RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGDIR = os.path.join(RESULTS, "figures")


def frontier():
    """Draw the manuscript figure from the real Qwen test scores."""
    curves = sampling_curves(Path(RESULTS) / "results_r3_icentia_qwen_per_patient.csv")
    fig = make_sampling_figure(curves)
    directory = Path(FIGDIR)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("F_clustering_frontier.pdf", "F_clustering_frontier.png", "frontier_regenerated.png"):
        fig.savefig(directory / name, dpi=150)
    plt.close(fig)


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
