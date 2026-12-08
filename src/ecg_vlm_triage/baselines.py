"""
Trained signal-processing baselines: the floor and a supervised reference.

  hrv_gbm : per-patient time-domain HRV features -> histogram gradient boosting.
            Aggregating HRV over segments (mean/std/max/p90/fraction-irregular)
            preserves intermittent abnormality that a single whole-record vector
            washes out. On Icentia, whose label is derived from rhythm and beat
            annotations, HRV methods are partly circular (the HRV rule reaches 0.96).
  cnn     : a small 1-D CNN on raw single-lead windows, an end-to-end
            supervised reference for the VLM+LoRA. It sees one lead, so it is not a
            ceiling for a 12-lead model; revision/cnn.py has the 12-lead CNNs.

All imputation/scaling statistics are fit on the training split only.
"""
from __future__ import annotations
import numpy as np

from .features import build_segment_table

_AGG_KEYS = ["hr_mean", "rr_std_ms", "rmssd", "cv"]
FEATURE_NAMES = ([f"{k}_{s}" for k in _AGG_KEYS for s in ("mean", "std", "max", "p90")]
                 + ["frac_rrstd_gt120", "frac_rmssd_gt90", "frac_valid"])
SEG_SECONDS = 60.0
MAX_SEGS = 200


def patient_hrv_features(rec):
    """Aggregate per-segment HRV into one patient feature vector.
    Returns ``(features, valid)``."""
    tbl = build_segment_table(rec.signal, rec.fs, SEG_SECONDS)
    if len(tbl) > MAX_SEGS:
        idx = np.linspace(0, len(tbl) - 1, MAX_SEGS).round().astype(int)
        tbl = [tbl[i] for i in dict.fromkeys(idx)]
    valid = [s for s in tbl if s["valid"]]
    if not valid:
        return [np.nan] * len(FEATURE_NAMES), False
    feats = []
    for k in _AGG_KEYS:
        v = np.array([s[k] for s in valid], dtype=float)
        feats += [v.mean(), v.std(), v.max(), float(np.percentile(v, 90))]
    feats.append(float(np.mean([s["rr_std_ms"] > 120 for s in valid])))
    feats.append(float(np.mean([s["rmssd"] > 90 for s in valid])))
    feats.append(len(valid) / max(1, len(tbl)))
    return feats, True


def train_hrv_gbm(records, splits, seed: int = 42):
    """Fit HistGradientBoosting on patient HRV features. ``splits`` is a parallel
    list of 'train'|'val'|'test'. Returns ``(p_abnormal_all, test_auc)``."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score

    X = np.array([patient_hrv_features(r)[0] for r in records], dtype=float)
    y = np.array([int(r.label) for r in records])
    tr = np.array([sp in ("train", "val") for sp in splits])
    te = np.array([sp == "test" for sp in splits])

    imp = SimpleImputer(strategy="median").fit(X[tr])      # train-only
    Xi = imp.transform(X)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         max_depth=4, random_state=seed)
    clf.fit(Xi[tr], y[tr])
    p = clf.predict_proba(Xi)[:, 1]
    auc = float(roc_auc_score(y[te], p[te])) if te.sum() and len(set(y[te])) > 1 else float("nan")
    return p, auc


def train_cnn(records, splits, fs_target: int = 250, win: int = 2560, n_win: int = 4,
              epochs: int = 12, seed: int = 42, device: str | None = None):
    """Small 1-D CNN on raw single-lead windows (up to ``n_win`` evenly spaced per
    patient; patient prob = mean over windows). Returns ``(p_abnormal_all, test_auc)``."""
    import torch
    import torch.nn as nn
    from scipy.signal import resample_poly
    from math import gcd
    from sklearn.metrics import roc_auc_score
    from . import config

    torch.manual_seed(seed)
    device = device or config.get_device()

    def windows(rec):
        x = rec.signal[:, 0].astype(np.float32)
        if rec.fs != fs_target:
            g = gcd(int(rec.fs), fs_target)
            x = resample_poly(x, fs_target // g, int(rec.fs) // g)
        if len(x) < win:
            x = np.pad(x, (0, win - len(x)))
        starts = np.linspace(0, max(0, len(x) - win), n_win).round().astype(int)
        out = []
        for s in dict.fromkeys(starts):
            w = x[s:s + win]
            out.append((w - w.mean()) / (w.std() + 1e-6))
        return np.stack(out)[:, None, :]                    # (n_win, 1, win)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(
                nn.Conv1d(1, 16, 7, 2, 3), nn.ReLU(), nn.BatchNorm1d(16), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 5, 2, 2), nn.ReLU(), nn.BatchNorm1d(32), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 3, 2, 1), nn.ReLU(), nn.BatchNorm1d(64),
                nn.AdaptiveAvgPool1d(1))
            self.f = nn.Linear(64, 1)

        def forward(self, x):
            return self.f(self.c(x).squeeze(-1)).squeeze(-1)

    W = [windows(r) for r in records]
    y = np.array([int(r.label) for r in records])
    tr = [i for i, sp in enumerate(splits) if sp in ("train", "val")]
    te = [i for i, sp in enumerate(splits) if sp == "test"]

    Xtr = np.concatenate([W[i] for i in tr])
    ytr = np.concatenate([[y[i]] * len(W[i]) for i in tr]).astype(np.float32)
    net = Net().to(device)
    pw = torch.tensor([(ytr == 0).sum() / max(1, (ytr == 1).sum())], device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr, device=device)
    yt = torch.tensor(ytr, device=device)

    net.train()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(Xt))
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            opt.zero_grad()
            loss = lossf(net(Xt[b]), yt[b])
            loss.backward(); opt.step()

    net.eval()
    p = np.full(len(records), np.nan)
    with torch.no_grad():
        for i in range(len(records)):
            xi = torch.tensor(W[i], device=device)
            p[i] = torch.sigmoid(net(xi)).mean().item()     # mean over patient windows
    auc = float(roc_auc_score(y[te], p[te])) if te and len(set(y[te])) > 1 else float("nan")
    return p, auc
