"""
Render a segment to an ECG image.

Same plotting as the window-level study: 0.5-40 Hz band-pass, per-lead z-score,
pink panels, y-limits [-4, 4], a grid, white canvas, and no title (so nothing in
the image gives away the label). Up to 4 leads (Holter strips) are stacked wide so
the beats stay legible; 12-lead records use a 3-column montage.
"""
from __future__ import annotations
import io
import numpy as np


def render_segment(record, seg, leads=(0, 1), ncols=None):
    """Render one segment of an :class:`ECGRecord` to a PIL image.

    Parameters
    ----------
    record : ECGRecord       provides ``signal``, ``fs``, ``lead_names``
    seg    : dict            a row from ``features.build_segment_table`` with ``start``/``end``
    leads  : "all" | tuple   which leads to draw ("all" for 12-lead clinical ECG)
    ncols  : int | None      override the column count (else 1 for <=4 leads, 3 otherwise)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from scipy.signal import butter, filtfilt

    fs = record.fs
    sig = record.signal[seg["start"]:seg["end"], :]
    nlead = sig.shape[1]
    use = list(range(nlead)) if leads in ("all", None) else [li for li in leads if li < nlead]
    use = use or [0]

    b, a = butter(2, [0.5 / (fs / 2), min(40 / (fs / 2), 0.99)], btype="band")
    y = filtfilt(b, a, sig[:, use], axis=0)
    y = (y - y.mean(axis=0)) / (y.std(axis=0) + 1e-8)
    t = np.arange(y.shape[0]) / fs

    n = len(use)
    wide = n <= 4
    if ncols is None:
        ncols = 1 if wide else 3
    nrows = int(np.ceil(n / ncols))
    figsize = (12, max(2.4, 2.0 * nrows)) if wide else (4.2 * ncols, 1.7 * nrows + 0.6)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, facecolor="white")
    for k, li in enumerate(use):
        ax = axes[k // ncols][k % ncols]
        ax.set_facecolor("#fff5f5")
        ax.plot(t, y[:, k], color="black", linewidth=0.7)
        nm = record.lead_names[li] if li < len(record.lead_names) else f"L{li}"
        ax.set_ylabel(nm, fontsize=9, fontweight="bold")
        ax.set_ylim(-4, 4)
        ax.set_xlim(0, t[-1] if len(t) else 1)
        ax.grid(True, linestyle="-", linewidth=0.4, alpha=0.3)
        ax.tick_params(labelsize=7)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
