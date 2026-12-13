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

With --prompt clinical the input is the zero-shot input of prompt_eval.py capped instead (the
clinical prompt), followed by "**Score: ", the text that opens almost every zero-shot reply.
"all" and "image" then average over the prompt only, "last" is still the final prompt token,
and a fourth position is kept:

           score = the last token of "**Score: ", where the model writes the first digit of its rating

The token the language-model head would write at that position is saved too, so that it can be
checked against the saved zero-shot replies. This cache goes to layer_cache_clinical/.

    sbatch ... code/job.sh layer_features.py --smoke   # 8 records, checks against feature_cache
    sbatch ... code/job.sh layer_features.py           # full cohort -> layer_cache/*.npz
    sbatch ... code/job.sh layer_features.py --prompt clinical --smoke   # 8 test records
    sbatch ... code/job.sh layer_features.py --prompt clinical           # -> layer_cache_clinical/
"""
import argparse

import numpy as np
import pandas as pd
import torch

from protocol import RESULTS, RUN, manifest, save_json, split
from qwen import PROMPT, batches, inputs, setup

LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36)
POOLS = ("all", "image", "last")
PREFIX = "**Score: "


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


def prefix_ids(processor):
    """Token ids that PREFIX adds after the assistant tag, tokenized in place."""
    tag = processor.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    both = processor.tokenizer("<|im_start|>assistant\n" + PREFIX, add_special_tokens=False).input_ids
    assert both[:len(tag)] == tag
    return tag[-1], both[len(tag):]


@torch.no_grad()
def pooled_layers(base, processor, recorder, ids, image_token, clinical=False):
    if clinical:
        newline, tail_ids = prefix_ids(processor)
        batch = inputs(processor, ids, PROMPT, prefix=PREFIX)
        tail = len(tail_ids)
        assert (batch.input_ids[:, -tail:] == torch.tensor(tail_ids, device="cuda")).all()
        assert (batch.input_ids[:, -tail - 1] == newline).all()
    else:
        batch = inputs(processor, ids)
        tail = 0
    recorder.states.clear()
    recorder.states[36] = base.model(**batch, use_cache=False).last_hidden_state
    assert set(recorder.states) == set(LAYERS), sorted(recorder.states)
    mask = batch.attention_mask.clone()
    if tail:
        mask[:, -tail:] = 0
    mask = mask.unsqueeze(-1).float()
    image = (batch.input_ids == image_token).unsqueeze(-1).float()
    assert (image.sum(1) > 0).all(), "no image tokens found"
    pools = POOLS + (("score",) if clinical else ())
    out = np.empty((len(ids), len(LAYERS), len(pools), recorder.states[36].shape[-1]), np.float32)
    for j, depth in enumerate(LAYERS):
        hidden = recorder.states[depth].float()
        assert hidden.shape[:2] == batch.input_ids.shape, (depth, hidden.shape)
        out[:, j, 0] = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu().numpy()
        out[:, j, 1] = ((hidden * image).sum(1) / image.sum(1)).cpu().numpy()
        out[:, j, 2] = hidden[:, -1 - tail].cpu().numpy()
        if clinical:
            out[:, j, 3] = hidden[:, -1].cpu().numpy()
    written = None
    if clinical:
        logits = base.lm_head(recorder.states[36][:, -1])
        written = processor.tokenizer.batch_decode(logits.argmax(-1, keepdim=True))
    return out, int(image[0].sum().item()), written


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


def replies():
    """First character of the rating in each saved zero-shot reply that opens with PREFIX."""
    frames = [pd.read_csv(RESULTS / "prompt_capped" / f"{part}.csv", keep_default_na=False)
              for part in ("validation", "test")]
    saved = pd.concat(frames, ignore_index=True)
    opens = saved.response.str.startswith(PREFIX)
    return saved.loc[opens].set_index("record_id").response.str[len(PREFIX)], float(opens.mean())


def agreement(ids, written):
    expected, share = replies()
    pairs = [(w, expected[rid]) for rid, w in zip(ids, written) if rid in expected.index]
    return {"replies_opening_with_prefix": share, "checked": len(pairs),
            "same_next_token": float(np.mean([w == e for w, e in pairs])) if pairs else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prompt", choices=("question", "clinical"), default="question")
    args = parser.parse_args()
    clinical = args.prompt == "clinical"
    processor, base = setup(42)
    layers = base.model.language_model.layers
    assert len(layers) == 36, len(layers)
    recorder = Recorder(layers)
    image_token = base.config.image_token_id
    df = manifest()
    ids_all = df.record_id.tolist()
    pools = POOLS + (("score",) if clinical else ())

    if args.smoke:
        ids = split(df, "test").record_id.tolist()[:8] if clinical else ids_all[:8]
        parts, tokens, written = [], [], []
        for group in batches(ids, 4):
            features, n_image, nxt = pooled_layers(base, processor, recorder, group, image_token, clinical)
            parts.append(features)
            tokens.append(n_image)
            written.extend(nxt or [])
        features = np.concatenate(parts)
        if clinical:
            check = agreement(ids, written)
            assert check["same_next_token"] is not None and check["same_next_token"] >= .75, check
            name, key = "layer_probe_clinical_smoke.json", "next_token_vs_saved_replies"
        else:
            check = compare(features[:, LAYERS.index(36), 0], ids)
            assert check["cosine_min"] > 0.999, check
            name, key = "layer_probe_smoke.json", "final_layer_vs_feature_cache"
        save_json(RESULTS / name, {"layers": LAYERS, "pools": pools, "image_tokens": tokens,
                  key: check, "shape": list(features.shape),
                  "peak_vram_bytes": torch.cuda.max_memory_allocated()})
        print("smoke passed", check, flush=True)
        return

    directory = RUN / ("layer_cache_clinical" if clinical else "layer_cache")
    directory.mkdir(exist_ok=True)
    for i, chunk_ids in enumerate(batches(ids_all, 128)):   # same chunking and order as feature_cache
        path = directory / f"{i:04d}.npz"
        if path.exists():
            continue
        parts, written = [], []
        for group in batches(chunk_ids, 4):
            features, _, nxt = pooled_layers(base, processor, recorder, group, image_token, clinical)
            parts.append(features)
            written.extend(nxt or [])
        extra = {"written": np.array(written)} if clinical else {}
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            np.savez(handle, ids=np.array(chunk_ids), layers=np.array(LAYERS), pools=np.array(pools),
                     features=np.concatenate(parts), **extra)
        tmp.replace(path)
        print("chunk", i, len(chunk_ids), flush=True)
    if clinical:
        ids, written = [], []
        for path in sorted(directory.glob("*.npz")):
            with np.load(path) as chunk:
                ids.extend(chunk["ids"].tolist())
                written.extend(chunk["written"].tolist())
        check = agreement(ids, written)
        key = "score_position_vs_saved_replies"
    else:
        with np.load(directory / "0000.npz") as first:
            check = compare(first["features"][:, LAYERS.index(36), 0], first["ids"].tolist())
        key = "first_chunk_vs_feature_cache"
    save_json(directory / "complete.json", {"records": len(ids_all), "layers": LAYERS, "pools": pools,
              key: check, "peak_vram_bytes": torch.cuda.max_memory_allocated()})
    print("cache complete", check, flush=True)


if __name__ == "__main__":
    main()
