#!/usr/bin/env python3
"""
LoRA rung: insert rank-r adapters on the attention q/k/v/o projections, train a
linear head on the mean-pooled hidden state under class-weighted BCE, and report
held-out AUC (mean +/- std over seeds). The paper updates 0.17% of an 8.78B model
and gets within 0.03 AUC of 12-lead CNNs trained on the same patients.

    ECG_VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct \
    python scripts/run_lora.py --dataset ptbxl --train-limit 2000 --epochs 3 --seeds 0 7 42
"""
import argparse
import json
import os

import numpy as np

from ecg_vlm_triage import config, data, features, rendering, vlm, lora
from ecg_vlm_triage.evaluation import assign_split

DEFAULT_LEADS = {"ptbxl": "all", "chapman": "all", "afdb": (0, 1), "nsrdb": (0, 1), "icentia": (0,)}
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def repr_image(rec, seg_seconds, leads):
    table = features.build_segment_table(rec.signal, rec.fs, seg_seconds)
    return rendering.render_segment(rec, table[len(table) // 2], leads=leads)


def run_one(records, leads, args, seed):
    rng = np.random.default_rng(seed)
    train = [r for r in records if r.split != "test"]
    test = [r for r in records if r.split == "test"]
    pos = [r for r in train if r.label == 1]
    neg = [r for r in train if r.label == 0]
    half = (args.train_limit or len(train)) // 2
    pick = lambda lst, n: [lst[i] for i in rng.permutation(len(lst))[:n]]
    train = pick(pos, min(half, len(pos))) + pick(neg, min(half, len(neg)))
    assert sum(r.label for r in train) and sum(1 - r.label for r in train), "single-class train subsample"

    tr_imgs = [repr_image(r, args.seg_seconds, leads) for r in train]
    tr_lbls = [int(r.label) for r in train]
    te_imgs = [repr_image(r, args.seg_seconds, leads) for r in test]
    te_lbls = [int(r.label) for r in test]

    model, processor = vlm.load_vlm()
    model, n_trainable = lora.attach_lora(model, rank=args.lora_rank)
    total = sum(p.numel() for p in model.parameters())
    print(f"  seed {seed}: trainable {n_trainable:,}/{total:,} ({100*n_trainable/total:.2f}%)")
    head = lora.make_head(model, model.device)
    lora.train_lora(model, processor, head, tr_imgs, tr_lbls,
                    epochs=args.epochs, batch=args.batch, lr=args.lr, seed=seed)
    return lora.evaluate_auc(model, processor, head, te_imgs, te_lbls)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=list(DEFAULT_LEADS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--seg-seconds", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    leads = DEFAULT_LEADS[args.dataset]
    records = [r for r in data.load_records(args.dataset, limit=args.limit) if r.label is not None]
    assign_split(records, seed=args.seeds[0])
    print(f"{len(records)} records | model={config.MODEL_ID} | seeds={args.seeds}")

    aucs = [run_one(records, leads, args, s) for s in args.seeds]
    mean, std = float(np.mean(aucs)), float(np.std(aucs))
    print(f"\nLoRA {args.dataset}: test AUC = {mean:.3f} +/- {std:.3f}  over seeds {args.seeds}")
    out = args.out or os.path.join(RESULTS, f"lora_{args.dataset}_{config.MODEL_ID.split('/')[-1]}.json")
    json.dump({"rung": "lora", "dataset": args.dataset, "model": config.MODEL_ID,
               "lora_rank": args.lora_rank, "seeds": args.seeds, "aucs": aucs,
               "auc_mean": mean, "auc_std": std}, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
