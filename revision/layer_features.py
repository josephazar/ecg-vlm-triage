"""Cache pooled hidden states from several Qwen3-VL layers for the matched PTB-XL cohort.

Reviewers asked whether the frozen-probe result depends on reading only the mean-pooled
final layer. This job runs the frozen model once over the 6,304 matched recordings, with
exactly the inputs of the matched probe (same system message, question, image cap and
batching), and keeps three poolings at ten depths:

  layers   0 = input to the first decoder layer (image positions hold the vision encoder's
               merged output, i.e. what the language model receives),
           4, 8, ..., 32 = output of that decoder layer,
           36 = final normed hidden state (identical to the matched probe's features)
  pooling  all   = mean over every non-padding token (the matched probe's rule),
           image = mean over image-token positions only,
           last  = the final prompt token (left padding), where generation would start

    sbatch ... code/job.sh layer_features.py --smoke   # 8 records, checks against feature_cache
    sbatch ... code/job.sh layer_features.py           # full cohort -> layer_cache/*.npz
"""
import argparse

import numpy as np
import torch

from protocol import RESULTS, RUN, manifest, save_json
from qwen import batches, inputs, setup

LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36)
POOLS = ("all", "image", "last")


class Recorder:
    """Forward hooks that keep the hidden states entering/leaving the chosen decoder layers."""

    def __init__(self, layers):
        self.states = {}
        self.handles = [layers[0].register_forward_pre_hook(self._first, with_kwargs=True)]
        for depth in LAYERS[1:-1]:
            self.handles.append(layers[depth - 1].register_forward_hook(self._after(depth)))

    def _first(self, module, args, kwargs):
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        self.states[0] = hidden.detach()

    def _after(self, depth):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            self.states[depth] = hidden.detach()
        return hook


@torch.no_grad()
def pooled_layers(base, processor, recorder, ids, image_token):
    batch = inputs(processor, ids)
    recorder.states.clear()
    recorder.states[36] = base.model(**batch, use_cache=False).last_hidden_state
    assert set(recorder.states) == set(LAYERS), sorted(recorder.states)
    mask = batch.attention_mask.unsqueeze(-1).float()
    image = (batch.input_ids == image_token).unsqueeze(-1).float()
    assert (image.sum(1) > 0).all(), "no image tokens found"
    out = np.empty((len(ids), len(LAYERS), len(POOLS), recorder.states[36].shape[-1]), np.float32)
    for j, depth in enumerate(LAYERS):
        hidden = recorder.states[depth].float()
        assert hidden.shape[:2] == batch.input_ids.shape, (depth, hidden.shape)
        out[:, j, 0] = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu().numpy()
        out[:, j, 1] = ((hidden * image).sum(1) / image.sum(1)).cpu().numpy()
        out[:, j, 2] = hidden[:, -1].cpu().numpy()
    return out, int(image[0].sum().item())


def cached_reference(ids):
    """Final-layer, all-token features written by train_vlm.py head (the matched probe's input)."""
    found = {}
    for path in sorted((RUN / "feature_cache").glob("*.npz")):
        with np.load(path) as chunk:
            for rid, row in zip(chunk["ids"].tolist(), chunk["features"]):
                if rid in ids:
                    found[rid] = row
        if len(found) == len(ids):
            break
    return np.stack([found[rid] for rid in ids])


def compare(new, ids):
    ref = cached_reference(ids)
    gap = np.abs(new - ref)
    scale = np.abs(ref).mean()
    return {"records": len(ids), "max_abs_diff": float(gap.max()), "mean_abs_diff": float(gap.mean()),
            "mean_abs_reference": float(scale), "cosine_min": float(np.min(
                (new * ref).sum(1) / (np.linalg.norm(new, axis=1) * np.linalg.norm(ref, axis=1))))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    processor, base = setup(42)
    layers = base.model.language_model.layers
    assert len(layers) == 36, len(layers)
    recorder = Recorder(layers)
    image_token = base.config.image_token_id
    df = manifest()
    ids_all = df.record_id.tolist()

    if args.smoke:
        ids = ids_all[:8]
        parts, tokens = [], []
        for group in batches(ids, 4):
            features, n_image = pooled_layers(base, processor, recorder, group, image_token)
            parts.append(features)
            tokens.append(n_image)
        features = np.concatenate(parts)
        check = compare(features[:, LAYERS.index(36), 0], ids)
        assert check["cosine_min"] > 0.999, check
        save_json(RESULTS / "layer_probe_smoke.json", {"layers": LAYERS, "pools": POOLS, "image_tokens": tokens,
                  "final_layer_vs_feature_cache": check, "shape": list(features.shape),
                  "peak_vram_bytes": torch.cuda.max_memory_allocated()})
        print("smoke passed", check, flush=True)
        return

    directory = RUN / "layer_cache"
    directory.mkdir(exist_ok=True)
    for i, chunk_ids in enumerate(batches(ids_all, 128)):   # same chunking and order as feature_cache
        path = directory / f"{i:04d}.npz"
        if path.exists():
            continue
        parts = [pooled_layers(base, processor, recorder, group, image_token)[0] for group in batches(chunk_ids, 4)]
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            np.savez(handle, ids=np.array(chunk_ids), layers=np.array(LAYERS), pools=np.array(POOLS),
                     features=np.concatenate(parts))
        tmp.replace(path)
        print("chunk", i, len(chunk_ids), flush=True)
    with np.load(directory / "0000.npz") as first:
        check = compare(first["features"][:, LAYERS.index(36), 0], first["ids"].tolist())
    save_json(directory / "complete.json", {"records": len(ids_all), "layers": LAYERS, "pools": POOLS,
              "first_chunk_vs_feature_cache": check, "peak_vram_bytes": torch.cuda.max_memory_allocated()})
    print("cache complete", check, flush=True)


if __name__ == "__main__":
    main()
