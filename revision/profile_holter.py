"""Measure warm pipeline components on four development recordings, reusing one read per record."""
import time
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
import wfdb

from ecg_features import build_segment_table
from ecg_loaders import ECGRecord
from samplers import SAMPLERS
from scorers import render_segment_pil
from protocol import RESULTS, RUN, save_json
from qwen import SYSTEM, setup

DATA = Path(os.environ["ECG_DATA_ROOT"])
REQUEST = (RUN / "legacy" / "vlm_prompt.txt").read_text()


def score(model, processor, images):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": REQUEST}]}]
    query = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    cpu, gpu = 0., 0.
    for image in images:
        start = time.perf_counter()
        batch = processor(text=[query], images=[image], return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        cpu += time.perf_counter() - start
        start = time.perf_counter()
        with torch.inference_mode():
            model.generate(**batch, do_sample=False, max_new_tokens=24)
        torch.cuda.synchronize()
        gpu += time.perf_counter() - start
    return cpu, gpu


def main():
    processor, model = setup()
    source = pd.read_csv(DATA / "results_r3_icentia_qwen_per_patient.csv")
    source = source[source.split.eq("train")].drop_duplicates("record_id").sort_values("record_id")
    records = source.groupby("label").sample(n=2, random_state=42)
    rows, warmed = [], False
    for rid in records.record_id:
        patient = rid.split("/")[1]
        path = next((DATA / "icentia11k").glob(f"*/{patient}/{patient}_s00.hea"))
        read_start = time.perf_counter()
        raw = wfdb.rdrecord(str(path.with_suffix("")))
        read_seconds = time.perf_counter() - read_start
        rec = ECGRecord(rid, "icentia", raw.p_signal, raw.sig_name, raw.fs, label=None)
        for method in ("uniform", "hrv_kmeans"):
            for k in (5, 15, 50):
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                table = build_segment_table(rec.signal, rec.fs, 5.56)
                features_end = time.perf_counter()
                keep = SAMPLERS[method](table, k, np.random.default_rng(42))
                selector_end = time.perf_counter()
                images = [render_segment_pil(rec, table[j], leads=(0,)).convert("RGB") for j in keep]
                render_end = time.perf_counter()
                if not warmed:
                    score(model, processor, images[:1])
                    warmed = True
                proc_s, gen_s = score(model, processor, images)
                preprocessing = render_end - start
                rows.append(dict(record_id=rid, sampler=method, K=k, calls=len(keep), windows=len(table),
                        read_s=read_seconds, features_s=features_end-start, selection_s=selector_end-features_end,
                        render_s=render_end-selector_end, processor_s=proc_s, generation_s=gen_s,
                        end_to_end_s=read_seconds+preprocessing+proc_s+gen_s,
                        peak_gpu_allocated=torch.cuda.max_memory_allocated(),
                        peak_gpu_reserved=torch.cuda.max_memory_reserved()))
                print(rid, method, k, rows[-1]["end_to_end_s"], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "holter_profile.csv", index=False)
    save_json(RESULTS / "holter_profile.json", {"device": torch.cuda.get_device_name(),
              "warmup": 1, "cache": False, "sample": "2 normal and 2 abnormal development records"})


if __name__ == "__main__":
    main()

