#!/usr/bin/env python3
"""
Pointers for obtaining the datasets. They are public but are not redistributed
with this repository; download them into $ECG_DATA_ROOT with the folder names the
loaders expect.

    ECG_DATA_ROOT=/path/to/datasets python scripts/download_data.py        # show status
    ECG_DATA_ROOT=/path/to/datasets python scripts/download_data.py --afdb # fetch a small one

Only the small PhysioNet Holter databases (afdb, nsrdb) are auto-fetchable here
via `wfdb`. PTB-XL, Chapman, and Icentia11k are large and gated by their own
terms; follow the printed links.
"""
import argparse
import os

from ecg_vlm_triage import config
from ecg_vlm_triage.data import DATASET_FOLDERS

SOURCES = {
    "ptbxl":   "PTB-XL 1.0.3 -- https://physionet.org/content/ptb-xl/  (folder: ptb-xl/)",
    "chapman": "Chapman-Shaoxing/Ningbo (CSN) -- https://physionet.org/content/ecg-arrhythmia/  (folder: ecg-arrhythmia/)",
    "afdb":    "MIT-BIH Atrial Fibrillation DB -- https://physionet.org/content/afdb/  (folder: afdb/)",
    "nsrdb":   "MIT-BIH Normal Sinus Rhythm DB -- https://physionet.org/content/nsrdb/  (folder: nsrdb/)",
    "icentia": "Icentia11k -- https://physionet.org/content/icentia11k-continuous-ecg/  (folder: icentia11k/)",
}


def status():
    print(f"ECG_DATA_ROOT = {config.DATA_ROOT}\n")
    for key, folder in DATASET_FOLDERS.items():
        path = os.path.join(config.DATA_ROOT, folder)
        mark = "present" if os.path.exists(path) else "MISSING"
        print(f"  [{mark:7s}] {key:8s} -> {folder}")
        print(f"            {SOURCES[key]}")


def fetch_physionet(slug, dest):
    import wfdb
    os.makedirs(dest, exist_ok=True)
    print(f"downloading PhysioNet '{slug}' into {dest} (this can take a while) ...")
    wfdb.dl_database(slug, dest)
    print("done.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--afdb", action="store_true", help="fetch MIT-BIH AFDB via wfdb")
    ap.add_argument("--nsrdb", action="store_true", help="fetch MIT-BIH NSRDB via wfdb")
    args = ap.parse_args()

    if args.afdb:
        fetch_physionet("afdb", os.path.join(config.DATA_ROOT, "afdb"))
    if args.nsrdb:
        fetch_physionet("nsrdb", os.path.join(config.DATA_ROOT, "nsrdb"))
    if not (args.afdb or args.nsrdb):
        status()


if __name__ == "__main__":
    main()
