"""
Unified ECG dataset loaders for the patient-level VLM triage paper.

Every source -- whether a 24 h Holter record or a 10 s clinical strip -- is exposed
through ONE record interface (`ECGRecord`) and ONE iterator per dataset, so the
sampler/aggregator pipeline never has to know which dataset it is reading.

Sources
-------
  Holter (long, sampleable: K in {5..50} is meaningful)
    - afdb   : MIT-BIH Atrial Fibrillation DB   (250 Hz, 2-lead, ~10 h)  -> abnormal (AF)
    - nsrdb  : MIT-BIH Normal Sinus Rhythm DB   (128 Hz, 2-lead, ~24 h)  -> normal
    - mitdb  : your existing data/{normal,abnormal}/*.csv.zip (360 Hz, 2-lead, 30 min)
  Short clinical (10 s -> K collapses to 1: the cross-population CONTROL)
    - ptbxl   : PTB-XL 100 Hz subset            (100 Hz, 12-lead, 10 s)
    - chapman : Chapman-Shaoxing / Ningbo CSN   (500 Hz, 12-lead, 10 s)

Binary label convention (patient-level triage)
----------------------------------------------
    1 = ABNORMAL, 0 = NORMAL, None = uncertain/unlabelled (caller decides to skip)
The exact rule per dataset is in the mapping functions below and documented in
LABEL_MAPPING.md. Everything is intentionally explicit and auditable.

Dependencies: wfdb, numpy, scipy, pandas.
"""

from __future__ import annotations
import os
import ast
import glob
import zipfile
import warnings
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

try:
    import wfdb
except ImportError:  # loaders for the csv.zip MIT-BIH still work without wfdb
    wfdb = None


# ===========================================================================
# Uniform record interface
# ===========================================================================
@dataclass
class ECGRecord:
    record_id: str                 # unique id, e.g. "ptbxl/00123" or "afdb/04015"
    source: str                    # 'afdb' | 'nsrdb' | 'mitdb' | 'ptbxl' | 'chapman'
    signal: np.ndarray             # shape (n_samples, n_leads), float64
    lead_names: list[str]
    fs: float                      # sampling rate (Hz)
    label: Optional[int]           # 1=abnormal, 0=normal, None=unknown
    label_raw: object = None       # original codes/annotations, for auditing
    is_long: bool = False          # True => Holter (sampleable); False => 10 s strip
    split: Optional[str] = None    # 'train'|'val'|'test' if the dataset ships a split
    meta: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.signal.shape[0]

    @property
    def n_leads(self) -> int:
        return self.signal.shape[1]

    @property
    def duration_sec(self) -> float:
        return self.n_samples / self.fs

    def lead(self, name_or_idx) -> np.ndarray:
        """Return one lead by name (e.g. 'II', 'MLII') or integer index."""
        if isinstance(name_or_idx, int):
            return self.signal[:, name_or_idx]
        idx = self.lead_names.index(name_or_idx)
        return self.signal[:, idx]

    def __repr__(self):
        return (f"ECGRecord({self.record_id}, {self.source}, "
                f"{self.duration_sec:.1f}s @ {self.fs:g}Hz, "
                f"{self.n_leads}-lead, label={self.label}, long={self.is_long})")


# ===========================================================================
# Label mapping (the single source of truth -- mirror in LABEL_MAPPING.md)
# ===========================================================================
# PTB-XL diagnostic superclasses; a record is NORMAL iff its diagnostic
# superclass set is a subset of {'NORM'} (i.e. NORM and nothing else).
PTBXL_NORMAL_SUPERCLASSES = {"NORM"}

# Chapman/CSN: SNOMED-CT code for sinus rhythm. A record is NORMAL iff its Dx
# set is a subset of NORMAL (pure sinus rhythm). Sinus brady/tachy are treated
# as abnormal here by default -- flip via CHAPMAN_NORMAL_SNOMED if you disagree.
CHAPMAN_NORMAL_SNOMED = {"426783006"}            # sinus rhythm
# Commonly-used looser alternative (uncomment to also count these as normal):
# CHAPMAN_NORMAL_SNOMED |= {"426177001",          # sinus bradycardia
#                           "427084000"}           # sinus tachycardia


def map_ptbxl_binary(scp_codes: dict, code2super: dict) -> Optional[int]:
    """scp_codes: {code: likelihood}. Returns 1/0/None."""
    supers = {code2super.get(c) for c in scp_codes if code2super.get(c)}
    if not supers:
        return None                              # no diagnostic statement -> uncertain
    return 0 if supers <= PTBXL_NORMAL_SUPERCLASSES else 1


def map_chapman_binary(dx_codes: set[str]) -> Optional[int]:
    if not dx_codes:
        return None
    return 0 if dx_codes <= CHAPMAN_NORMAL_SNOMED else 1


# ===========================================================================
# Holter loaders (wfdb)
# ===========================================================================
def _read_wfdb(path_no_ext):
    rec = wfdb.rdrecord(path_no_ext)
    sig = np.asarray(rec.p_signal, dtype=np.float64)   # (n_samples, n_sig)
    return sig, list(rec.sig_name), float(rec.fs)


def _af_burden(path_no_ext) -> Optional[float]:
    """Fraction of time spent in AF/AFL, parsed from the .atr rhythm annotations."""
    try:
        ann = wfdb.rdann(path_no_ext, "atr")
    except Exception:
        return None
    total = (ann.sample[-1] - ann.sample[0]) if len(ann.sample) > 1 else 0
    if total <= 0:
        return None
    af, cur_start, cur_is_af = 0, None, False
    for s, note in zip(ann.sample, ann.aux_note):
        note = (note or "").strip("\x00")
        if note.startswith("("):
            if cur_start is not None and cur_is_af:
                af += s - cur_start
            cur_start, cur_is_af = s, note in ("(AFIB", "(AFL")
    if cur_start is not None and cur_is_af:
        af += ann.sample[-1] - cur_start
    return af / total


def iter_afdb(db_dir: str) -> Iterator[ECGRecord]:
    """MIT-BIH AF DB -> all patients ABNORMAL (label=1); AF burden stored in meta."""
    for hea in sorted(glob.glob(os.path.join(db_dir, "*.hea"))):
        rid = os.path.splitext(os.path.basename(hea))[0]
        base = os.path.join(db_dir, rid)
        try:
            sig, leads, fs = _read_wfdb(base)
        except Exception as e:
            warnings.warn(f"afdb {rid}: {e}"); continue
        yield ECGRecord(f"afdb/{rid}", "afdb", sig, leads, fs,
                        label=1, label_raw="AF", is_long=True,
                        meta={"af_burden": _af_burden(base)})


def iter_nsrdb(db_dir: str) -> Iterator[ECGRecord]:
    """MIT-BIH Normal Sinus Rhythm DB -> all patients NORMAL (label=0)."""
    for hea in sorted(glob.glob(os.path.join(db_dir, "*.hea"))):
        rid = os.path.splitext(os.path.basename(hea))[0]
        try:
            sig, leads, fs = _read_wfdb(os.path.join(db_dir, rid))
        except Exception as e:
            warnings.warn(f"nsrdb {rid}: {e}"); continue
        yield ECGRecord(f"nsrdb/{rid}", "nsrdb", sig, leads, fs,
                        label=0, label_raw="NSR", is_long=True)


# Icentia ectopic beat symbols (PAC/PVC etc.); 'N' = normal beat, 'Q'/'+' = other markers
_ICENTIA_ECTOPIC = {"S", "V", "A", "a", "E", "J", "F"}
_ICENTIA_BEATS = _ICENTIA_ECTOPIC | {"N"}


def iter_icentia(db_dir: str, limit: Optional[int] = None,
                 ectopy_thresh: float = 0.05) -> Iterator[ECGRecord]:
    """Icentia11k: single-lead, 250 Hz, ~70-min segments, per-patient dirs
    pXXXXX/ with segments pXXXXX_sNN.{dat,hea,atr}. The large-cohort Holter source
    that gives the patient-level study real statistical power.

    Patient-level binary label (from the FIRST available segment's annotations, so
    label and signal come from the same recording):
      ABNORMAL (1) if AF/AFlutter rhythm is annotated OR ectopic-beat fraction
      exceeds `ectopy_thresh`; otherwise NORMAL (0). label_raw records the evidence,
      so the rule is auditable and easy to adjust. SANITY-CHECK the class balance on
      first run -- the beat/rhythm symbol scheme should be verified against the data.
    """
    pdirs = sorted(glob.glob(os.path.join(db_dir, "p*", "p*")))   # e.g. .../p00/p00000
    n = 0
    for pdir in pdirs:
        if not os.path.isdir(pdir):
            continue
        pid = os.path.basename(pdir)
        heas = sorted(glob.glob(os.path.join(pdir, f"{pid}_s*.hea")))
        if not heas:
            continue
        base = heas[0][:-4]                       # first available segment
        try:
            ann = wfdb.rdann(base, "atr")
            aux = " ".join(str(x) for x in (ann.aux_note or [])).upper()
            syms = list(ann.symbol or [])
            beats = [s for s in syms if s in _ICENTIA_BEATS]
            ect = sum(1 for s in beats if s in _ICENTIA_ECTOPIC)
            frac = ect / len(beats) if beats else 0.0
            af = ("AFIB" in aux) or ("AFL" in aux) or ("(AF" in aux)
            label = 1 if (af or frac > ectopy_thresh) else 0
            sig, leads, fs = _read_wfdb(base)
        except Exception as e:
            warnings.warn(f"icentia {pid}: {e}"); continue
        yield ECGRecord(f"icentia/{pid}", "icentia", sig, leads, fs,
                        label=label, label_raw={"af": af, "ectopy_frac": round(frac, 3)},
                        is_long=True, meta={"af": af, "ectopy_frac": round(frac, 3)})
        n += 1
        if limit and n >= limit:
            return


# ===========================================================================
# Existing MIT-BIH csv.zip loader (your current data/ layout)
# ===========================================================================
def iter_mitbih_csvzip(data_dir: str, fs: float = 360.0) -> Iterator[ECGRecord]:
    """Your current layout: data/normal/*.csv.zip (label 0), data/abnormal/*.csv.zip (label 1)."""
    import pandas as pd
    for sub, lab in (("normal", 0), ("abnormal", 1)):
        for zp in sorted(glob.glob(os.path.join(data_dir, sub, "*.csv.zip"))):
            rid = os.path.basename(zp).replace(".csv.zip", "")
            try:
                with zipfile.ZipFile(zp) as z:
                    with z.open(z.namelist()[0]) as f:
                        df = pd.read_csv(f)
                df.columns = [c.strip().strip("'\"") for c in df.columns]
                drop = {"sample #", "sample", "Sample", "index", "Index", "'sample #'"}
                cols = [c for c in df.columns if c not in drop][:2]
                sig = df[cols].to_numpy(dtype=np.float64)
            except Exception as e:
                warnings.warn(f"mitdb {rid}: {e}"); continue
            yield ECGRecord(f"mitdb/{rid}", "mitdb", sig, cols, fs,
                            label=lab, label_raw=sub, is_long=True)


# ===========================================================================
# Short clinical 12-lead loaders (the K=1 control)
# ===========================================================================
def _ptbxl_code2super(db_dir: str) -> dict:
    import pandas as pd
    scp = pd.read_csv(os.path.join(db_dir, "scp_statements.csv"), index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    return scp["diagnostic_class"].to_dict()


def iter_ptbxl(db_dir: str, limit: Optional[int] = None) -> Iterator[ECGRecord]:
    """PTB-XL 100 Hz. Uses ptbxl_database.csv for labels + official strat_fold split.
    split: folds 1-8 -> train, 9 -> val, 10 -> test (the leakage-free protocol)."""
    import pandas as pd
    meta = pd.read_csv(os.path.join(db_dir, "ptbxl_database.csv"), index_col="ecg_id")
    code2super = _ptbxl_code2super(db_dir)
    n = 0
    for ecg_id, row in meta.iterrows():
        scp = ast.literal_eval(row["scp_codes"])
        label = map_ptbxl_binary(scp, code2super)
        fold = int(row["strat_fold"])
        split = "train" if fold <= 8 else ("val" if fold == 9 else "test")
        rel = row["filename_lr"]                          # e.g. records100/00000/00123_lr
        try:
            sig, leads, fs = _read_wfdb(os.path.join(db_dir, rel))
        except Exception as e:
            warnings.warn(f"ptbxl {ecg_id}: {e}"); continue
        yield ECGRecord(f"ptbxl/{ecg_id}", "ptbxl", sig, leads, fs,
                        label=label, label_raw=scp, is_long=False, split=split,
                        meta={"patient_id": row.get("patient_id"), "strat_fold": fold})
        n += 1
        if limit and n >= limit:
            return


def iter_chapman(db_dir: str, limit: Optional[int] = None) -> Iterator[ECGRecord]:
    """Chapman-Shaoxing/Ningbo CSN. Dx (SNOMED-CT) parsed from each .hea comment line."""
    heas = sorted(glob.glob(os.path.join(db_dir, "**", "*.hea"), recursive=True))
    n = 0
    for hea in heas:
        rid = os.path.splitext(os.path.basename(hea))[0]
        base = os.path.splitext(hea)[0]
        try:
            hdr = wfdb.rdheader(base)
            dx = set()
            for c in (hdr.comments or []):
                if c.lower().startswith("dx:"):
                    dx = {x.strip() for x in c.split(":", 1)[1].split(",") if x.strip()}
            label = map_chapman_binary(dx)
            sig, leads, fs = _read_wfdb(base)
        except Exception as e:
            warnings.warn(f"chapman {rid}: {e}"); continue
        yield ECGRecord(f"chapman/{rid}", "chapman", sig, leads, fs,
                        label=label, label_raw=dx, is_long=False)
        n += 1
        if limit and n >= limit:
            return


# ===========================================================================
# Shared helpers used by the sampler/aggregator pipeline
# ===========================================================================
def segment_indices(rec: ECGRecord, seg_seconds: float,
                    stride_seconds: Optional[float] = None) -> list[tuple[int, int]]:
    """Non-overlapping (or strided) [start, end) sample windows over a recording.
    On a 10 s short ECG this naturally yields ~1 window -> the K=1 degenerate case."""
    seg = int(round(seg_seconds * rec.fs))
    stride = int(round((stride_seconds or seg_seconds) * rec.fs))
    if seg <= 0 or rec.n_samples < seg:
        return [(0, rec.n_samples)]                       # whole (short) strip
    return [(s, s + seg) for s in range(0, rec.n_samples - seg + 1, stride)]


def resample_to(rec: ECGRecord, target_fs: float) -> ECGRecord:
    """Resample all leads to target_fs (use to reuse fs-tuned R-peak/HRV code)."""
    if abs(rec.fs - target_fs) < 1e-6:
        return rec
    from scipy.signal import resample_poly
    from math import gcd
    up, down = int(target_fs), int(rec.fs)
    g = gcd(up, down) or 1
    up, down = up // g, down // g
    sig = resample_poly(rec.signal, up, down, axis=0)
    return ECGRecord(rec.record_id, rec.source, sig, rec.lead_names, target_fs,
                     rec.label, rec.label_raw, rec.is_long, rec.split, dict(rec.meta))


# Registry so the runner can do iter_dataset('afdb', dir)
LOADERS = {
    "afdb": iter_afdb, "nsrdb": iter_nsrdb, "mitdb": iter_mitbih_csvzip,
    "ptbxl": iter_ptbxl, "chapman": iter_chapman, "icentia": iter_icentia,
}


def iter_dataset(name: str, db_dir: str, **kw) -> Iterator[ECGRecord]:
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(LOADERS)}")
    return LOADERS[name](db_dir, **kw)


# On-disk folder name for each dataset key, relative to ECG_DATA_ROOT.
DATASET_FOLDERS = {
    "ptbxl": "ptb-xl",
    "chapman": "ecg-arrhythmia",
    "afdb": "afdb",
    "nsrdb": "nsrdb",
    "icentia": "icentia11k",
}


def load_records(dataset: str, limit: Optional[int] = None, data_root: Optional[str] = None, **kw):
    """Resolve ``dataset`` to its folder under ECG_DATA_ROOT and return a list of
    :class:`ECGRecord`. Convenience used by the scripts and notebooks."""
    from . import config
    folder = DATASET_FOLDERS.get(dataset, dataset)
    db_dir = os.path.join(data_root or config.DATA_ROOT, folder)
    if not os.path.exists(db_dir):
        raise FileNotFoundError(
            f"{dataset!r} not found at {db_dir}. Set ECG_DATA_ROOT or download it "
            f"(see scripts/download_data.py).")
    if limit is not None and dataset in ("ptbxl", "chapman", "icentia"):
        kw.setdefault("limit", limit)
    recs = list(iter_dataset(dataset, db_dir, **kw))
    return recs[:limit] if limit is not None else recs


# ===========================================================================
# Smoke test: run whatever is already on disk and report shapes + label balance
# ===========================================================================
if __name__ == "__main__":
    BASE = os.path.dirname(os.path.abspath(__file__))

    def _probe(name, path, **kw):
        if not os.path.exists(path):
            print(f"[skip] {name}: not downloaded yet ({path})"); return
        print(f"\n=== {name} ===")
        labels, shown = [], 0
        try:
            for rec in iter_dataset(name, path, **kw):
                labels.append(rec.label)
                if shown < 2:
                    print("  ", rec); shown += 1
        except Exception as e:
            print(f"   ERROR: {e}")
        if labels:
            n = len(labels)
            ab = sum(1 for x in labels if x == 1)
            no = sum(1 for x in labels if x == 0)
            un = sum(1 for x in labels if x is None)
            print(f"   records={n}  normal={no}  abnormal={ab}  uncertain={un}")

    _probe("afdb",    os.path.join(BASE, "afdb"))
    _probe("nsrdb",   os.path.join(BASE, "nsrdb"))
    _probe("ptbxl",   os.path.join(BASE, "ptb-xl"), limit=500)
    _probe("chapman", os.path.join(BASE, "ecg-arrhythmia"), limit=500)
    mit = os.path.join(os.path.dirname(BASE), "ourwork", "data")
    _probe("mitdb",   mit)
