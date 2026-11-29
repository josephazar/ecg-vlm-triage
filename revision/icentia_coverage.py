"""Do the segment selectors pick the windows where the abnormality is?

Reviewer 3 (point 12) asked whether HRV clustering favours rhythm and misses
morphology-driven events. Icentia11k comes with beat and rhythm annotations, so this
can be measured without any model: for each patient we cut the first readable
~70-min recording into the same 5.56-s windows as the segment-budget grid, mark the
windows that contain an ectopic beat (S or V), a ventricular ectopic beat (V) or an
AF/flutter episode, and check how often each selector's K windows include one.

Selectors: the four from the grid (HRV k-means, uniform, random, variance) and three
new ones, all deterministic:
  morph_kmeans    k-means on five beat-morphology features of each window
                  (agreement of the beats with the window's median beat, worst beat,
                  spread of beat amplitudes, QRS width of the median beat)
  hybrid_kmeans   k-means on the four HRV features plus the five morphology features
  quality_uniform uniform spacing after dropping the 20% of windows with the lowest
                  kurtosis (a simple signal-quality index: clean ECG is spiky)
Each k-means uses the grid's settings: features standardised within the recording,
k-means++ with ten restarts and seed 42, the window nearest each centroid.

    sbatch --partition=smp --cpus-per-task=16 --mem=32G ... code/job.sh icentia_coverage.py
"""
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ecg_features import build_segment_table, detect_r_peaks
from ecg_loaders import _ICENTIA_BEATS, _ICENTIA_ECTOPIC, _read_wfdb
from samplers import hrv_kmeans_sampler, random_sampler, uniform_sampler, variance_sampler
from protocol import RESULTS, save_json

KS = (5, 10, 15, 25, 50)
SEG_SECONDS = 5.56
N_PATIENTS = int(os.environ.get("COVERAGE_PATIENTS", 2000))
EVENTS = ("ectopic", "ventricular", "af")
HRV = ("hr_mean", "rr_std_ms", "rmssd", "cv")
MORPH = ("corr_mean", "corr_min", "dev_max", "amp_cv", "qrs_ms")


def morphology(window, fs):
    """Five beat-morphology features of one window, or None if it has fewer than 3 full beats."""
    peaks = detect_r_peaks(window, fs)
    pre, post = int(0.25 * fs), int(0.45 * fs)
    beats = np.array([window[p - pre:p + post] for p in peaks if p - pre >= 0 and p + post <= len(window)])
    if len(beats) < 3:
        return None
    beats = beats - beats.mean(axis=1, keepdims=True)
    template = np.median(beats, axis=0)
    if template.std() < 1e-8:
        return None
    corr = np.array([np.corrcoef(b, template)[0, 1] if b.std() > 1e-8 else 0. for b in beats])
    spread = beats.max(axis=1) - beats.min(axis=1)
    deviation = np.sqrt(((beats - template) ** 2).mean(axis=1)) / template.std()
    centre = np.abs(template[pre - int(.15 * fs):pre + int(.15 * fs)])
    width = (centre > .3 * centre.max()).sum() * 1000. / fs
    return {"corr_mean": float(np.nanmean(corr)), "corr_min": float(np.nanmin(corr)),
            "dev_max": float(deviation.max()), "amp_cv": float(spread.std() / (spread.mean() + 1e-8)),
            "qrs_ms": float(width)}


def kmeans_pick(rows, names, K):
    """The grid's rule: standardise within record, k-means++ x10 (seed 42), nearest member per centroid."""
    if len(rows) <= K:
        return [r["idx"] for r in rows]
    X = StandardScaler().fit_transform(np.array([[r[n] for n in names] for r in rows], dtype=float))
    km = KMeans(n_clusters=K, random_state=42, n_init=10).fit(X)
    chosen = []
    for c in range(K):
        members = np.where(km.labels_ == c)[0]
        if len(members):
            d = np.linalg.norm(X[members] - km.cluster_centers_[c], axis=1)
            chosen.append(rows[members[int(np.argmin(d))]]["idx"])
    return sorted(set(chosen))


def morph_kmeans(table, K):
    return kmeans_pick([r for r in table if r.get("morph_ok")], MORPH, K)


def hybrid_kmeans(table, K):
    return kmeans_pick([r for r in table if r.get("morph_ok") and r.get("valid")], HRV + MORPH, K)


def quality_uniform(table, K):
    rows = [r for r in table if np.isfinite(r["kurtosis"])]
    cut = np.quantile([r["kurtosis"] for r in rows], .2) if rows else 0
    rows = [r for r in rows if r["kurtosis"] >= cut] or table
    if len(rows) <= K:
        return [r["idx"] for r in rows]
    pos = np.linspace(0, len(rows) - 1, K).round().astype(int)
    return sorted({rows[i]["idx"] for i in pos})


def event_windows(base, starts, ends):
    ann = wfdb.rdann(base, "atr")
    samples = np.asarray(ann.sample)
    symbols = np.asarray(ann.symbol)
    notes = [str(n) for n in (ann.aux_note or [""] * len(samples))]
    ectopic = samples[np.isin(symbols, list(_ICENTIA_ECTOPIC))]
    ventricular = samples[symbols == "V"]
    beats = symbols[np.isin(symbols, list(_ICENTIA_BEATS))]
    episodes, onset, rhythm = [], None, None
    for s, note in zip(samples, notes):
        note = note.strip().upper()
        if note.startswith("("):
            if rhythm in ("AFIB", "AFL") and onset is not None:
                episodes.append((onset, s))
            rhythm, onset = note[1:], s
        elif note == ")":
            if rhythm in ("AFIB", "AFL") and onset is not None:
                episodes.append((onset, s))
            rhythm, onset = None, None
    if rhythm in ("AFIB", "AFL") and onset is not None:
        episodes.append((onset, np.inf))

    def contains(points):
        lo, hi = np.searchsorted(points, starts), np.searchsorted(points, ends)
        return hi > lo

    af = np.zeros(len(starts), bool)
    for a, b in episodes:
        af |= (starts < b) & (ends > a)
    all_text = " ".join(notes).upper()
    is_af = ("AFIB" in all_text) or ("AFL" in all_text) or ("(AF" in all_text)
    fraction = (np.isin(beats, list(_ICENTIA_ECTOPIC)).mean() if len(beats) else 0.)
    label = int(is_af or fraction > .05)
    return {"ectopic": contains(ectopic), "ventricular": contains(ventricular), "af": af}, label


def patient(pdir):
    pid = os.path.basename(pdir)
    heas = sorted(glob.glob(os.path.join(pdir, f"{pid}_s*.hea")))
    if not heas:
        return None
    base = heas[0][:-4]                                  # first sorted segment, as in iter_icentia
    try:
        signal, _, fs = _read_wfdb(base)
        table = build_segment_table(signal, fs, SEG_SECONDS)
        starts = np.array([r["start"] for r in table])
        ends = np.array([r["end"] for r in table])
        events, label = event_windows(base, starts, ends)
    except Exception as error:                            # unreadable record: skipped, like the loader
        return {"pid": pid, "error": repr(error)}
    b, a = butter(2, [.5 / (fs / 2), min(40 / (fs / 2), .99)], btype="band")
    x = signal[:, 0] if signal.ndim == 2 else signal
    for r in table:
        window = filtfilt(b, a, x[r["start"]:r["end"]]) if r["end"] - r["start"] > 18 else x[r["start"]:r["end"]]
        r["kurtosis"] = float(kurtosis(window)) if window.std() > 0 else np.nan
        m = morphology(window, fs)
        r["morph_ok"] = m is not None
        if m:
            r.update(m)
    rng = np.random.default_rng(42)
    selectors = {"hrv_kmeans": lambda K: hrv_kmeans_sampler(table, K, rng),
                 "uniform": lambda K: uniform_sampler(table, K, rng),
                 "random": lambda K: random_sampler(table, K, rng),
                 "variance": lambda K: variance_sampler(table, K, rng),
                 "morph_kmeans": lambda K: morph_kmeans(table, K),
                 "hybrid_kmeans": lambda K: hybrid_kmeans(table, K),
                 "quality_uniform": lambda K: quality_uniform(table, K)}
    rows = []
    for name, pick in selectors.items():
        for K in KS:
            chosen = np.array(pick(K), dtype=int)
            for event in EVENTS:
                flags = events[event]
                rows.append({"pid": pid, "label": label, "selector": name, "K": K, "event": event,
                             "windows": len(table), "event_windows": int(flags.sum()),
                             "picked": len(chosen), "picked_with_event": int(flags[chosen].sum())})
    return {"pid": pid, "rows": rows}


def interval(values, draws=2000, seed=27):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)]
    return np.quantile(means, [.025, .975])


def main():
    root = os.path.join(os.environ["ECG_DATA_ROOT"], "icentia11k")
    pdirs = sorted(p for p in glob.glob(os.path.join(root, "p*", "p*")) if os.path.isdir(p))
    processes = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    results = []
    with Pool(processes) as pool:
        for out in pool.imap(patient, pdirs, chunksize=4):
            if out and "rows" in out:
                results.append(out)
            if len(results) >= N_PATIENTS:
                pool.terminate()
                break
    long = pd.DataFrame([row for out in results for row in out["rows"]])
    out_dir = RESULTS / "icentia_coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / "per_patient.csv", index=False)
    long["caught"] = (long.picked_with_event > 0).astype(float)
    long["share"] = long.picked_with_event / long.picked.clip(lower=1)
    long["base"] = long.event_windows / long.windows.clip(lower=1)
    long["rare"] = long.base < .10
    summary = []
    for (event, selector, K), g in long[long.event_windows > 0].groupby(["event", "selector", "K"]):
        for subgroup, h in (("all", g), ("rare", g[g.rare])):
            if not len(h):
                continue
            lo, hi = interval(h.caught.values)
            summary.append({"event": event, "subgroup": subgroup, "selector": selector, "K": K,
                            "patients": len(h), "capture": h.caught.mean(), "capture_lo": lo, "capture_hi": hi,
                            "enrichment": h.picked_with_event.sum() / h.picked.sum() / (h.event_windows.sum() / h.windows.sum())})
    table = pd.DataFrame(summary)
    table.to_csv(out_dir / "summary.csv", index=False)
    # Paired differences at each K: every selector against HRV k-means, on the same patients.
    paired = []
    rng = np.random.default_rng(27)
    for (event, K), g in long[long.event_windows > 0].groupby(["event", "K"]):
        wide = g.pivot_table(index="pid", columns="selector", values="caught")
        draws = rng.integers(0, len(wide), size=(2000, len(wide)))
        for selector in wide.columns:
            if selector == "hrv_kmeans":
                continue
            diff = (wide[selector] - wide["hrv_kmeans"]).values
            boot = diff[draws].mean(axis=1)
            paired.append({"event": event, "K": K, "selector": selector, "patients": len(wide),
                           "minus_hrv_kmeans": diff.mean(), "lo": np.quantile(boot, .025),
                           "hi": np.quantile(boot, .975)})
    pd.DataFrame(paired).to_csv(out_dir / "paired_vs_hrv_kmeans.csv", index=False)
    labels = pd.Series({out["pid"]: out["rows"][0]["label"] for out in results})
    with_events = {e: int((long[(long.event == e) & (long.selector == "uniform") & (long.K == 5)].event_windows > 0).sum())
                   for e in EVENTS}
    save_json(out_dir / "complete.json", {"patients": len(results), "positive": int(labels.sum()),
              "patients_with_event": with_events, "ks": KS, "seg_seconds": SEG_SECONDS,
              "selectors": sorted(long.selector.unique().tolist()),
              "first_patient": results[0]["pid"], "last_patient": results[-1]["pid"]})
    print(table[(table.K == 5) & (table.subgroup == "all")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
