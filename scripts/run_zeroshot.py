#!/usr/bin/env python3
"""
Zero-shot rung: score each patient's rendered ECG with an off-the-shelf VLM and
evaluate at the patient level.

    python scripts/run_zeroshot.py --dataset ptbxl --limit 3000
    ECG_VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct python scripts/run_zeroshot.py --dataset ptbxl

The default model is the small laptop surrogate; set ECG_VLM_MODEL for the paper
configuration. Datasets are resolved under ECG_DATA_ROOT.
"""
import argparse
import json
import os

from ecg_vlm_triage import config, data, features, rendering, vlm
from ecg_vlm_triage.evaluation import assign_split, evaluate_normality

DEFAULT_LEADS = {"ptbxl": "all", "chapman": "all", "afdb": (0, 1), "nsrdb": (0, 1), "icentia": (0,)}
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def representative_image(rec, seg_seconds, leads):
    """Render one representative segment (the middle window) for a record."""
    table = features.build_segment_table(rec.signal, rec.fs, seg_seconds)
    seg = table[len(table) // 2]
    return rendering.render_segment(rec, seg, leads=leads)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=list(DEFAULT_LEADS))
    ap.add_argument("--limit", type=int, default=None, help="cap number of records")
    ap.add_argument("--seg-seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    leads = DEFAULT_LEADS[args.dataset]
    print(f"config: {json.dumps(config.summary())}")
    records = data.load_records(args.dataset, limit=args.limit)
    records = [r for r in records if r.label is not None]
    assign_split(records, seed=args.seed)
    print(f"{len(records)} records | model={config.MODEL_ID}")

    model, processor = vlm.load_vlm()

    scores, labels, splits = [], [], []
    for i, rec in enumerate(records):
        img = representative_image(rec, args.seg_seconds, leads)
        scores.append(vlm.score_image(model, processor, img))
        labels.append(int(rec.label))
        splits.append(rec.split)
        if (i + 1) % 25 == 0:
            print(f"  scored {i + 1}/{len(records)}")

    by = {"train": ([], []), "test": ([], [])}
    for s, y, sp in zip(scores, labels, splits):
        key = "test" if sp == "test" else "train"
        by[key][0].append(s); by[key][1].append(y)
    res = evaluate_normality(by)
    print(f"\nzero-shot {args.dataset}: test AUC = {res['auc']:.3f}  "
          f"(bal_acc {res['bal_acc']:.3f}, n_test {res['n_test']})")

    out = args.out or os.path.join(RESULTS, f"zeroshot_{args.dataset}_{config.MODEL_ID.split('/')[-1]}.json")
    json.dump({"rung": "zeroshot", "dataset": args.dataset, "model": config.MODEL_ID, **res},
              open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
