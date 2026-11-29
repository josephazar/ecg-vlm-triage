#!/usr/bin/env python3
"""
Trained signal-processing baselines: the HRV+GBM floor and the single-lead 1-D CNN
reference that the VLM ladder is measured against (all fit on the training split
only, evaluated on the held-out test patients).

    python scripts/run_baselines.py --dataset ptbxl --limit 3000
"""
import argparse
import json
import os

from ecg_vlm_triage import config, data, baselines
from ecg_vlm_triage.evaluation import assign_split

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-cnn", action="store_true", help="skip the 1-D CNN reference")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    records = [r for r in data.load_records(args.dataset, limit=args.limit) if r.label is not None]
    assign_split(records, seed=args.seed)
    splits = [r.split for r in records]
    print(f"{len(records)} records ({sum(s=='test' for s in splits)} test)")

    res = {"dataset": args.dataset}
    _, auc_gbm = baselines.train_hrv_gbm(records, splits, seed=args.seed)
    res["hrv_gbm_auc"] = auc_gbm
    print(f"HRV+GBM  test AUC = {auc_gbm:.3f}")

    if not args.no_cnn:
        _, auc_cnn = baselines.train_cnn(records, splits, seed=args.seed)
        res["cnn_auc"] = auc_cnn
        print(f"1-D CNN  test AUC = {auc_cnn:.3f}")

    out = args.out or os.path.join(RESULTS, f"baselines_{args.dataset}.json")
    json.dump(res, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
