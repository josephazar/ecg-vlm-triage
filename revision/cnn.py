"""Matched waveform and rendered-image controls trained exclusively on PTB-XL."""
import argparse
import copy
import os

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from protocol import RESULTS, asset, manifest, operating_point, save_json, save_predictions, split


class ECGDataset(Dataset):
    def __init__(self, frame, modality):
        self.frame = frame
        self.modality = modality

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        entry = self.frame.iloc[i]
        if self.modality == "wave":
            x = np.load(asset(entry.record_id, ".npy"))
            x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True).clip(1e-6)
        else:
            with Image.open(asset(entry.record_id, ".png")) as image:
                x = np.asarray(image.convert("L").resize((384, 224), Image.Resampling.LANCZOS),
                               dtype=np.float32)[None] / 255.
            x = (x - .9) / .2
        return torch.from_numpy(x), float(entry.label)


def network(modality):
    wave = modality == "wave"
    conv = nn.Conv1d if wave else nn.Conv2d
    norm = nn.BatchNorm1d if wave else nn.BatchNorm2d
    blocks = []
    channels = 12 if wave else 1
    for width, kernel, stride in [(32, 9 if wave else 7, 3), (48, 5, 2), (64, 5, 2), (96, 3, 2)]:
        blocks.extend([conv(channels, width, kernel, stride, kernel // 2, bias=False), norm(width), nn.GELU()])
        channels = width
    pooling = nn.AdaptiveAvgPool1d(8) if wave else nn.AdaptiveAvgPool2d((3, 4))
    return nn.Sequential(*blocks, pooling, nn.Flatten(), nn.Linear(96 * (8 if wave else 12), 1))


def score(model, loader):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x).flatten().sigmoid() for x, _ in loader]).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modality", choices=["wave", "image"])
    args = parser.parse_args()
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
    torch.manual_seed(42)
    df = manifest()
    frames = {name: split(df, name) for name in ("train", "validation", "test")}
    loaders = {name: DataLoader(ECGDataset(frame, args.modality), batch_size=32,
                                shuffle=name == "train", num_workers=3, persistent_workers=True)
               for name, frame in frames.items()}
    model = network(args.modality)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best = -1
    for epoch in range(1, 13):
        model.train()
        for x, y in loaders["train"]:
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y.float())
            loss.backward()
            optimizer.step()
        val = score(model, loaders["validation"])
        value = roc_auc_score(frames["validation"].label, val)
        print("epoch", epoch, "validation AUC", value, flush=True)
        if value > best:
            best, best_epoch, weights = value, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    val = score(model, loaders["validation"])
    threshold = operating_point(frames["validation"].label, val)
    out = RESULTS / ("cnn_" + args.modality)
    out.mkdir(exist_ok=True)
    torch.save(weights, out / "model.pt")
    save_predictions(out, frames["validation"], val, threshold, "validation")
    save_predictions(out, frames["test"], score(model, loaders["test"]), threshold, "test")
    save_json(out / "complete.json", {"seed": 42, "epochs": 12, "selected_epoch": best_epoch,
                                     "validation_auc": best, "threshold": threshold})


if __name__ == "__main__":
    main()

