"""Build the locked recording manifest and render each clinical ECG once."""
import argparse
import ast
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly

from ecg_loaders import ECGRecord, map_ptbxl_binary
from scorers import render_segment_pil

DATA = Path(os.environ["ECG_DATA_ROOT"])
RUN = Path(os.environ["REVISION_RUN"])
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def ptb_manifest():
    root = DATA / "ptb-xl"
    raw = pd.read_csv(root / "ptbxl_database.csv")
    classes = pd.read_csv(root / "scp_statements.csv", index_col=0)
    mapping = classes.loc[classes.diagnostic.eq(1), "diagnostic_class"].to_dict()
    raw["label"] = [map_ptbxl_binary(ast.literal_eval(s), mapping) for s in raw.scp_codes]
    df = raw.dropna(subset=["label", "patient_id"]).copy()
    df["record_id"] = "ptbxl/" + df.ecg_id.astype(str)
    df["patient_id"] = "ptbxl/" + df.patient_id.astype(int).astype(str)
    df["label"] = df.label.astype(int)
    df["path"] = "ptb-xl/" + df.filename_lr
    df["split"] = np.select([df.strat_fold.eq(10), df.strat_fold.eq(9)], ["test", "validation"], default="train")
    assert df.groupby("patient_id").split.nunique().max() == 1
    # One acquisition per training patient. Draw before looking at the test labels.
    pool = df[df.split.eq("train")].sample(frac=1, random_state=42).drop_duplicates("patient_id")
    selected = []
    for label in (0, 1):
        group = pool[pool.label.eq(label)].iloc[:1000].copy()
        assert len(group) == 1000
        group["draw_order"] = np.arange(1000) * 2 + label
        selected.append(group)
    evaluation = df[df.split.ne("train")].copy()
    evaluation["draw_order"] = -1
    return pd.concat([*selected, evaluation], ignore_index=True)


def chapman_manifest():
    source = pd.read_csv(DATA / "results_r3_chapman_lora_per_patient.csv")
    df = source.loc[source.split.eq("test"), ["record_id", "label"]].copy()
    headers = {p.stem: p.relative_to(DATA).with_suffix("").as_posix()
               for p in (DATA / "ecg-arrhythmia_zip").rglob("*.hea")}
    df["path"] = df.record_id.str.split("/").str[-1].map(headers)
    assert len(df) == 6000 and df.path.notna().all() and df.record_id.is_unique
    df["patient_id"] = df.record_id
    df["split"] = "external"
    df["draw_order"] = -1
    return df


def render(row):
    rid = row.record_id
    directory = RUN / "assets" / rid.split("/")[0]
    prefix = directory / rid.split("/")[1]
    if prefix.with_suffix(".png").exists() and prefix.with_suffix(".npy").exists():
        return ""
    rec = wfdb.rdrecord(str(DATA / row.path))
    positions = [name.upper() for name in rec.sig_name]
    wave = rec.p_signal[:, [positions.index(lead) for lead in LEADS]]
    if row.split == "external":
        dx = next(v[3:].strip() for v in rec.comments if v.lower().startswith("dx:"))
        assert int(set(s.strip() for s in dx.split(",")) != {"426783006"}) == row.label
    if not np.isfinite(wave).all():
        return "nonfinite_signal"
    if rec.fs != 100:
        wave = resample_poly(wave, 100, int(rec.fs), axis=0)
    if wave.shape != (1000, 12):
        return "unexpected_duration"
    ecg = ECGRecord(rid, rid.split("/")[0], wave, LEADS, 100, label=row.label)
    img = render_segment_pil(ecg, {"start": 0, "end": len(wave)}, leads="all")
    tmp = prefix.with_suffix(".tmp")
    img.convert("RGB").save(tmp, format="PNG")
    tmp.replace(prefix.with_suffix(".png"))
    with tmp.open("wb") as f:
        np.save(f, wave.T.astype(np.float32))
    tmp.replace(prefix.with_suffix(".npy"))
    return ""


def process_item(values):
    from types import SimpleNamespace
    return render(SimpleNamespace(**values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=["ptbxl", "chapman"])
    args = parser.parse_args()
    df = ptb_manifest() if args.cohort == "ptbxl" else chapman_manifest()
    df = df[["record_id", "patient_id", "path", "split", "label", "draw_order"]]
    (RUN / "assets" / args.cohort).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))) as executor:
        records = df.to_dict(orient="records")
        reasons = []
        for i, reason in enumerate(executor.map(process_item, records, chunksize=8), start=1):
            reasons.append(reason)
            if i % 500 == 0:
                print("Rendered", i, "/", len(df), flush=True)
    df["exclusion"] = reasons
    df.to_csv(RUN / f"{args.cohort}_screening.csv", index=False)
    df = df[df.exclusion.eq("")].drop(columns="exclusion")
    if args.cohort == "ptbxl":
        assert len(df[df.split.eq("train")]) == 2000, "Rebuild the training draw if an asset failed QC"
    assert df.record_id.is_unique
    tmp = RUN / f"{args.cohort}_manifest.tmp"
    df.to_csv(tmp, index=False)
    tmp.replace(RUN / f"{args.cohort}_manifest.csv")
    print(df.groupby(["split", "label"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()

