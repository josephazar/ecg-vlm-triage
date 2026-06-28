#!/usr/bin/env python3
"""
Few-shot rung: prepend k balanced labelled exemplars (in context, no weight
update) before each query image, then evaluate at the patient level.

    python scripts/run_fewshot.py --dataset ptbxl --shots 4 --limit 3000
"""
import argparse
import json
import os

import numpy as np

from ecg_vlm_triage import config, data, features, rendering, vlm
from ecg_vlm_triage.evaluation import assign_split, evaluate_normality

DEFAULT_LEADS = {"ptbxl": "all", "chapman": "all", "afdb": (0, 1), "nsrdb": (0, 1), "icentia": (0,)}
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def repr_image(rec, seg_seconds, leads):
    table = features.build_segment_table(rec.signal, rec.fs, seg_seconds)
    return rendering.render_segment(rec, table[len(table) // 2], leads=leads)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=list(DEFAULT_LEADS))
    ap.add_argument("--shots", type=int, default=4, help="balanced in-context exemplars (even)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seg-seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    leads = DEFAULT_LEADS[args.dataset]
    records = [r for r in data.load_records(args.dataset, limit=args.limit) if r.label is not None]
    assign_split(records, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    # exemplars come from the TRAIN split only (balanced)
    train = [r for r in records if r.split != "test"]
    pos = [r for r in train if r.label == 1]
    neg = [r for r in train if r.label == 0]
    half = args.shots // 2
    ex_recs = [neg[i] for i in rng.permutation(len(neg))[:half]] + \
              [pos[i] for i in rng.permutation(len(pos))[:half]]
    exemplars = [(repr_image(r, args.seg_seconds, leads),
                  "normal" if r.label == 0 else "abnormal") for r in ex_recs]
    print(f"{len(records)} records | {len(exemplars)}-shot | model={config.MODEL_ID}")

    model, processor = vlm.load_vlm()
    by = {"train": ([], []), "test": ([], [])}
    for i, rec in enumerate(records):
        img = repr_image(rec, args.seg_seconds, leads)
        s = vlm.score_image(model, processor, img, prompt=vlm.FEWSHOT_QUERY, exemplars=exemplars)
        key = "test" if rec.split == "test" else "train"
        by[key][0].append(s); by[key][1].append(int(rec.label))
        if (i + 1) % 25 == 0:
            print(f"  scored {i + 1}/{len(records)}")

    res = evaluate_normality(by)
    print(f"\n{args.shots}-shot {args.dataset}: test AUC = {res['auc']:.3f}")
    out = args.out or os.path.join(RESULTS, f"fewshot_{args.dataset}_{config.MODEL_ID.split('/')[-1]}.json")
    json.dump({"rung": "fewshot", "dataset": args.dataset, "shots": args.shots,
               "model": config.MODEL_ID, **res}, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
