"""Score the same held-out recordings across image resolutions and prompts."""
import argparse
import re
import time

import numpy as np
import pandas as pd
import torch

from protocol import RESULTS, manifest, operating_point, save_json, save_predictions, split
from qwen import PROMPT, batches, inputs, setup

VARIANTS = ("default", "capped", "short", "structured", "four42", "four7")
# Shot-count sweep: "shots<k>s<seed>" draws k/2 normal then k/2 abnormal training ECGs with that
# seed, using the same calls as the four-shot variants (shots4s42 reproduces four42 exactly).
SHOTS = re.compile(r"shots(2|4|8|16)s(\d+)")
SHORT = "Rate the entire 12-lead ECG from 1 (clearly abnormal) to 10 (clearly normal). Return only the integer."
STRUCTURED = ("Assess rate and rhythm, then conduction, then ST segments and T waves across the leads. "
              "Considering the entire ECG, assign a normality score from 1 (clearly abnormal) "
              "to 10 (clearly normal). Return one integer only.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant")
    args = parser.parse_args()
    variant = args.variant
    sweep = SHOTS.fullmatch(variant)
    if variant not in VARIANTS and not sweep:
        parser.error(f"unknown variant {variant!r}")
    out = RESULTS / ("prompt_" + variant)
    if (out / "complete.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    processor, model = setup(capped=variant != "default")
    df = manifest()
    choices = []
    if variant.startswith("four") or sweep:
        shots, seed = (int(sweep.group(1)), int(sweep.group(2))) if sweep else (4, int(variant[4:]))
        training = split(df, "train")
        rng = np.random.default_rng(seed)
        for code, display in [(0, "NORMAL"), (1, "ABNORMAL")]:
            group = training.loc[training.label.eq(code), "record_id"]
            choices.extend((rid, display) for rid in rng.choice(group, size=shots // 2, replace=False))
    prompt = {"short": SHORT, "structured": STRUCTURED}.get(variant, PROMPT)
    save_json(out / "settings.json", {"variant": variant, "prompt": prompt, "exemplars": choices,
              "processor_image_size": dict(processor.image_processor.size), "max_new_tokens": 24})
    timer = time.monotonic()
    parts = {}
    size = 2 if choices or variant == "default" else 4
    for part in ("validation", "test"):
        frame = split(df, part)
        pieces = []
        for index, ids in enumerate(batches(frame.record_id.tolist(), 64)):
            path = out / f"{part}_{index:04d}.csv"
            if not path.exists():
                rows = []
                for group in batches(ids, size):
                    batch = inputs(processor, group, prompt, choices)
                    with torch.inference_mode():
                        generated = model.generate(**batch, max_new_tokens=24, do_sample=False)
                    replies = processor.batch_decode(generated[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
                    grids = batch.image_grid_thw.cpu().tolist()
                    for i, (rid, reply) in enumerate(zip(group, replies)):
                        numbers = re.findall(r"\b(10|[1-9])\b", reply)
                        score = float(numbers[-1]) if numbers else 5.
                        grid = grids[(i + 1) * (len(choices) + 1) - 1]
                        rows.append({"record_id": rid, "response": reply, "parse_ok": bool(numbers),
                                     "normality": score, "grid_h": grid[1], "grid_w": grid[2]})
                temp = path.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(temp, index=False)
                temp.replace(path)
            chunk = pd.read_csv(path, keep_default_na=False)
            assert chunk.record_id.tolist() == ids
            pieces.append(chunk)
            if index % 8 == 0:
                print(variant, part, index * 64 + len(ids), "/", len(frame), flush=True)
        parts[part] = (frame, pd.concat(pieces, ignore_index=True))
    val_frame, val = parts["validation"]
    threshold = operating_point(val_frame.label, 10 - val.normality)
    for part, (frame, data) in parts.items():
        save_predictions(out, frame, 10 - data.normality, threshold, part,
                         response=data.response, parse_ok=data.parse_ok, grid_h=data.grid_h, grid_w=data.grid_w)
    save_json(out / "complete.json", {"threshold": threshold, "elapsed_seconds_this_attempt": time.monotonic() - timer,
              "peak_vram_bytes": torch.cuda.max_memory_allocated(),
              "test_parse_success": float(parts["test"][1].parse_ok.mean())})


if __name__ == "__main__":
    main()

