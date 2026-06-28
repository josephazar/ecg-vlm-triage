"""
Per-segment feature extraction for the patient-level pipeline.

R-peak detection and time-domain HRV are ported verbatim from
hybrid_ecg_generalized.py (Pan-Tompkins-style band-pass + adaptive threshold),
but every sample-count constant is derived from `fs` so the code is correct on
250 Hz (afdb), 128 Hz (nsrdb), 360 Hz (mitdb), 100 Hz (ptbxl), 500 Hz (chapman).
"""
from __future__ import annotations
import numpy as np
from scipy import signal as scipy_signal
from scipy.ndimage import uniform_filter1d


def detect_r_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    nyq = fs / 2.0
    b, a = scipy_signal.butter(2, [5 / nyq, min(15 / nyq, 0.99)], btype="band")
    filt = scipy_signal.filtfilt(b, a, x)
    smoothed = uniform_filter1d(np.abs(filt), size=max(1, int(0.05 * fs)))
    thr = smoothed.mean() + 1.5 * smoothed.std()
    peaks, _ = scipy_signal.find_peaks(smoothed, height=thr, distance=max(1, int(0.4 * fs)))
    return peaks


def compute_hrv(x: np.ndarray, fs: float) -> dict:
    """Time-domain HRV for one lead of one segment. `valid=False` if too few beats."""
    invalid = {"hr_mean": 0.0, "hr_std": 0.0, "rr_mean_ms": 0.0, "rr_std_ms": 0.0,
               "rmssd": 0.0, "cv": 0.0, "num_beats": 0, "valid": False}
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 4:
        return dict(invalid)
    rr = np.diff(peaks) / fs * 1000.0
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 3:
        return dict(invalid)
    rr_mean, rr_std = float(rr.mean()), float(rr.std())
    return {
        "hr_mean": 60000.0 / rr_mean,
        "hr_std": float(np.std(60000.0 / rr)),
        "rr_mean_ms": rr_mean,
        "rr_std_ms": rr_std,
        "rmssd": float(np.sqrt(np.mean(np.diff(rr) ** 2))),
        "cv": (rr_std / rr_mean) * 100.0 if rr_mean > 0 else 0.0,
        "num_beats": int(len(rr)),
        "valid": True,
    }


def build_segment_table(signal: np.ndarray, fs: float, seg_seconds: float,
                        lead: int = 0, stride_seconds: float | None = None) -> list[dict]:
    """Tile a recording into candidate windows and feature-ize each one.

    Returns one dict per window: position, HRV features, and signal variance
    (a cheap sampler feature). On a 10 s short ECG this yields ~1 window -> the
    natural K=1 degenerate case the paper's control relies on.
    """
    n = signal.shape[0]
    seg = int(round(seg_seconds * fs))
    stride = int(round((stride_seconds or seg_seconds) * fs))
    x = signal[:, lead] if signal.ndim == 2 else signal

    table, idx = [], 0
    starts = range(0, max(1, n - seg + 1), stride) if n >= seg else [0]
    for s in starts:
        e = min(s + seg, n)
        win = x[s:e]
        hrv = compute_hrv(win, fs)
        table.append({
            "idx": idx,
            "start": s, "end": e,
            "start_sec": s / fs, "end_sec": e / fs,
            "variance": float(np.var(win)),
            **hrv,
        })
        idx += 1
    return table
