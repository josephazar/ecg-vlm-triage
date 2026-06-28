#!/usr/bin/env python3
"""
Frozen-probe rung: mean-pool the frozen backbone's last hidden state for each
patient's rendered ECG, fit an L2 logistic probe on the training split only, and
report held-out AUC. If the probe is strong while zero-shot is at chance, the
signal is in the representation (readout failure, not perception).

    python scripts/run_probe.py --dataset ptbxl --limit 3000
"""
import argparse
import json
import os

from ecg_vlm_triage import config, data, features, vlm, probe
from ecg_vlm_triage.evaluation import assign_split

DEFAULT_LEADS = {"ptbxl": "all", "chapman": "all", "afdb": (0, 1), "nsrdb": (0, 1), "icentia": (0,)}
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=list(DEFAULT_LEADS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seg-seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    leads = DEFAULT_LEADS[args.dataset]
    records = [r for r in data.load_records(args.dataset, limit=args.limit) if r.label is not None]
    assign_split(records, seed=args.seed)
    model, processor = vlm.load_vlm()

    def pairs(split):
        out = []
        for r in records:
            if (r.split == "test") != (split == "test"):
                continue
            seg = features.build_segment_table(r.signal, r.fs, args.seg_seconds)
            out.append((r, seg[len(seg) // 2]))
        return out

    print("extracting train embeddings ...")
    Xtr, ytr = probe.extract_embeddings(model, processor, pairs("train"), leads=leads)
    print("extracting test embeddings ...")
    Xte, yte = probe.extract_embeddings(model, processor, pairs("test"), leads=leads)

    res = probe.fit_probe(Xtr, ytr, Xte, yte, seed=args.seed)
    print(f"\nprobe {args.dataset}: test AUC = {res['test_auc']:.3f}  (n_test={len(yte)})")
    out = args.out or os.path.join(RESULTS, f"probe_{args.dataset}_{config.MODEL_ID.split('/')[-1]}.json")
    json.dump({"rung": "probe", "dataset": args.dataset, "model": config.MODEL_ID,
               "test_auc": res["test_auc"], "n_test": int(len(yte))}, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
