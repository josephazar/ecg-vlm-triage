"""Fit and save matched Qwen classifier-only and attention-LoRA models."""
import argparse
import os
import time

import numpy as np
import torch
from peft import PeftModel
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from protocol import RESULTS, RUN, manifest, operating_point, save_json, save_predictions, split
from qwen import SNAPSHOT, add_adapters, batches, inputs, pooled, setup


class RankOneReadout(nn.Module):
    """A frozen scalar projection plus a rank-one weight update and a fitted bias."""
    def __init__(self, width):
        super().__init__()
        self.base = nn.Linear(width, 1)
        self.base.weight.requires_grad_(False)
        self.down = nn.Linear(width, 1, bias=False)
        self.up = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


@torch.no_grad()
def features(processor, model, ids):
    model.eval()
    return torch.cat([pooled(model, inputs(processor, group)).cpu()
                      for group in batches(list(ids), 4)])


@torch.no_grad()
def infer(processor, model, head, ids):
    model.eval()
    return np.concatenate([head(pooled(model, inputs(processor, group))).flatten().cpu().numpy()
                           for group in batches(list(ids), 4)])


def cache_features(processor, model, df):
    directory = RUN / "feature_cache"
    directory.mkdir(exist_ok=True)
    parts = []
    for i, ids in enumerate(batches(df.record_id.tolist(), 128)):
        path = directory / f"{i:04d}.npz"
        if not path.exists():
            array = features(processor, model, ids).numpy()
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as handle:
                np.savez(handle, ids=ids, features=array)
            temp.replace(path)
        with np.load(path) as chunk:
            assert chunk["ids"].tolist() == ids
            parts.append(chunk["features"])
    return torch.from_numpy(np.concatenate(parts))


def fit(arm, budget, seed, processor, base, df, cached=None):
    out = RESULTS / f"{arm}_{budget}_s{seed}"
    if (out / "complete.json").exists():
        return
    out.mkdir(exist_ok=True)
    tr, va, te = (split(df, part, budget) for part in ("train", "validation", "test"))
    model = add_adapters(base) if arm == "lora" else base
    torch.manual_seed(seed)
    width = base.config.text_config.hidden_size
    head = (RankOneReadout(width) if arm == "readout_lora" else nn.Linear(width, 1)).cuda()
    parameters = [p for module in (head, model) for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    lookup = dict(zip(df.record_id, range(len(df))))

    def embedded(ids):
        return cached[[lookup[rid] for rid in ids]].cuda()

    def predict(frame):
        if cached is not None:
            with torch.no_grad():
                return head(embedded(frame.record_id)).flatten().cpu().numpy()
        return infer(processor, model, head, frame.record_id)

    history, best = [], -1
    for epoch in range(1, 4):
        if arm == "lora":
            model.train()
        start = time.monotonic()
        running_loss = 0.
        for positions in batches(rng.permutation(len(tr)), 2):
            rows = tr.iloc[positions]
            ids = rows.record_id.tolist()
            vector = embedded(ids) if cached is not None else pooled(model, inputs(processor, ids))
            logits = head(vector).flatten()
            y = torch.as_tensor(rows.label.to_numpy(), dtype=torch.float32, device="cuda")
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.detach().item() * len(rows)
        seconds = time.monotonic() - start
        val_logits = predict(va)
        auc = float(roc_auc_score(va.label, val_logits))
        history.append({"epoch": epoch, "loss": running_loss / len(tr), "validation_auc": auc,
                        "train_seconds": seconds})
        print(arm, budget, seed, history[-1], flush=True)
        if auc > best:
            best, best_epoch = auc, epoch
            best_logits = val_logits.copy()
            if arm == "lora":
                model.save_pretrained(out / "adapter")
            torch.save(head.state_dict(), out / "head.pt")
        save_json(out / "history.json", history)
    if arm == "lora":
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(out / "adapter" / "adapter_model.safetensors")))
    head.load_state_dict(torch.load(out / "head.pt", weights_only=True))
    threshold = operating_point(va.label, expit(best_logits))
    save_predictions(out, va, expit(best_logits), threshold, "validation", logit=best_logits)
    test_logits = predict(te)
    save_predictions(out, te, expit(test_logits), threshold, "test", logit=test_logits)
    save_json(out / "complete.json", {"arm": arm, "budget": budget, "seed": seed,
              "selected_epoch": best_epoch, "validation_auc": best, "threshold": threshold,
              "trainable_parameters": sum(p.numel() for p in parameters),
              "peak_vram_bytes": torch.cuda.max_memory_allocated(), "snapshot": os.path.basename(SNAPSHOT)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["head", "lora", "external"])
    parser.add_argument("--budget", type=int, choices=[500, 1000, 2000], default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    processor, base = setup(args.seed)
    df = manifest()
    if args.arm == "external":
        import json
        out = RESULTS / "lora_2000_s42"
        complete = json.loads((out / "complete.json").read_text())
        model = PeftModel.from_pretrained(base, out / "adapter", is_trainable=False)
        head = nn.Linear(base.config.text_config.hidden_size, 1).cuda()
        head.load_state_dict(torch.load(out / "head.pt", weights_only=True))
        # Verify portability of the reloaded checkpoint before scoring an external cohort.
        import pandas as pd
        check = pd.read_csv(out / "test.csv").head(8)
        np.testing.assert_allclose(infer(processor, model, head, check.record_id), check.logit,
                                   atol=.08, rtol=.01)
        ext = manifest("chapman")
        logits = infer(processor, model, head, ext.record_id)
        save_predictions(out, ext, expit(logits), complete["threshold"], "external", logit=logits)
        return
    if args.arm == "lora":
        fit("lora", args.budget, args.seed, processor, base, df)
        return
    frozen = cache_features(processor, base, df)
    for budget, seed in [(2000, 42), (500, 42), (1000, 42), (2000, 0), (2000, 7)]:
        fit("head", budget, seed, processor, base, df, frozen)
    fit("readout_lora", 2000, 42, processor, base, df, frozen)
    tr, va, te = (split(df, key) for key in ("train", "validation", "test"))
    lookup = dict(zip(df.record_id, range(len(df))))
    def matrix(frame):
        return frozen[[lookup[r] for r in frame.record_id]].numpy()
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=5000, random_state=42))
    probe.fit(matrix(tr), tr.label)
    probability = probe.predict_proba(matrix(va))[:, 1]
    threshold = operating_point(va.label, probability)
    out = RESULTS / "probe"
    save_predictions(out, va, probability, threshold, "validation")
    save_predictions(out, te, probe.predict_proba(matrix(te))[:, 1], threshold, "test")
    save_json(out / "complete.json", {"threshold": threshold, "C": .05, "n_train": len(tr)})


if __name__ == "__main__":
    main()

