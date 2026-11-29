"""Fixed CPU learning-rate and duration check on cached PTB-XL training and validation features."""
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from protocol import RESULTS, RUN, manifest, save_json, split
from train_vlm import RankOneReadout

RATES = (1e-4, 3e-4, 1e-3)
EPOCHS = 30
SEED = 42


def development_data():
    df = manifest()
    keep = df.split.isin(["train", "validation"])
    features, ids = [], []
    for path in sorted((RUN / "feature_cache").glob("*.npz")):
        with np.load(path) as chunk:
            selected = np.isin(chunk["ids"], df.loc[keep, "record_id"])
            if selected.any():
                ids.extend(chunk["ids"][selected].tolist())
                features.append(chunk["features"][selected])
    index = pd.Index(ids)
    assert index.is_unique and set(ids) == set(df.loc[keep, "record_id"])
    values = torch.from_numpy(np.concatenate(features)).float()
    data = []
    for name in ("train", "validation"):
        rows = split(df, name)
        data.extend((values[index.get_indexer(rows.record_id)], torch.tensor(rows.label.to_numpy().copy()).float()))
    return data


def main():
    torch.set_num_threads(1)
    out = RESULTS / "readout_sensitivity"
    out.mkdir(exist_ok=True)
    x, y, val, target = development_data()
    history, winners = [], []
    for arm in ("linear", "rank_one"):
        best = -1.
        for rate in RATES:
            torch.manual_seed(SEED)
            rng = np.random.default_rng(SEED)
            head = nn.Linear(x.shape[1], 1) if arm == "linear" else RankOneReadout(x.shape[1])
            opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=rate, weight_decay=1e-4)
            for epoch in range(1, EPOCHS + 1):
                for batch in np.split(rng.permutation(len(x)), len(x) // 2):
                    opt.zero_grad()
                    loss = nn.functional.binary_cross_entropy_with_logits(head(x[batch]).flatten(), y[batch])
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    auc = float(roc_auc_score(target, head(val).flatten().numpy()))
                row = dict(arm=arm, rate=rate, epoch=epoch, validation_auc=auc)
                history.append(row)
                if auc > best:
                    best, winner, weights = auc, row, copy.deepcopy(head.state_dict())
            print(arm, rate, history[-1], flush=True)
        torch.save(weights, out / (arm + ".pt"))
        winners.append(winner)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    save_json(out / "complete.json", dict(seed=SEED, rates=RATES, max_epochs=EPOCHS,
              train_records=len(x), validation_records=len(val), selection="highest fold-9 AUC, first tie",
              test_scored=False, winners=winners))


if __name__ == "__main__":
    main()
