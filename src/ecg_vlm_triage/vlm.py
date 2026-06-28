"""
VLM scoring of rendered ECG images.

We load the backbone through ``AutoModelForImageTextToText`` so the same code runs
the laptop default (Qwen2-VL-2B) and the paper model (Qwen3-VL-8B); only
ECG_VLM_MODEL changes. Three entry points:

  score_image  generative readout (zero-shot, few-shot)
  embed_image  mean-pooled last hidden state (probe)
  load_vlm     (model, processor), also used by LoRA training

The model emits 1-10, with 10 = normal and 1 = abnormal (see parse_score).
"""
from __future__ import annotations
import os
import re
import numpy as np

from . import config

# Direct-scoring prompt, reused verbatim from the MENACOMM window-level study.
_PROMPT_FILE = os.path.join(os.path.dirname(__file__), "vlm_prompt.txt")
with open(_PROMPT_FILE) as _f:
    DEFAULT_PROMPT = _f.read().strip()

SYSTEM_PROMPT = "You are an ECG analysis expert. Analyze the ECG image and provide your assessment."

# Shorter instruction used for the in-context (few-shot) rung.
FEWSHOT_QUERY = ("Now classify THIS ECG. Give ONE number (1-10): "
                 "10 = clearly normal, 1 = clearly abnormal.")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_vlm(model_id: str | None = None, device: str | None = None, dtype=None):
    """Load (model, processor). Single-device placement (no ``device_map``) so the
    same handle is usable for generation, hidden-state extraction, and LoRA."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = model_id or config.MODEL_ID
    device = device or config.get_device()
    dtype = dtype or config.get_dtype(device)

    processor = AutoProcessor.from_pretrained(model_id, max_pixels=config.MAX_PIXELS)
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, processor


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------
def build_messages(image, prompt=DEFAULT_PROMPT, system=SYSTEM_PROMPT, exemplars=None):
    """Chat messages for one query image, optionally preceded by labelled
    in-context exemplars (a list of ``(PIL_image, "normal"|"abnormal")``)."""
    content = []
    if exemplars:
        for ex_img, ex_label in exemplars:
            content.append({"type": "image", "image": ex_img})
            content.append({"type": "text", "text": f"This ECG is {ex_label}."})
    content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]


def _prepare_inputs(model, processor, messages):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [c["image"] for m in messages for c in
              (m["content"] if isinstance(m["content"], list) else []) if c.get("type") == "image"]
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    return inputs.to(model.device)


# ---------------------------------------------------------------------------
# Generative readout (zero-shot / few-shot)
# ---------------------------------------------------------------------------
def generate_text(model, processor, messages, max_new_tokens=256) -> str:
    import torch
    inputs = _prepare_inputs(model, processor, messages)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(gen, skip_special_tokens=True)[0]


def parse_score(text) -> float:
    """Last integer 1-10 in the model's reply; defaults to a neutral 5.0."""
    m = re.findall(r"\b(10|[1-9])\b", str(text))
    return float(np.clip(int(m[-1]), 1, 10)) if m else 5.0


def score_image(model, processor, image, prompt=DEFAULT_PROMPT, system=SYSTEM_PROMPT,
                exemplars=None, return_text=False):
    """Render -> generate -> parse. Returns the 1-10 normality score (or
    ``(score, raw_text)`` if ``return_text``)."""
    msgs = build_messages(image, prompt=prompt, system=system, exemplars=exemplars)
    text = generate_text(model, processor, msgs)
    score = parse_score(text)
    return (score, text) if return_text else score


# ---------------------------------------------------------------------------
# Frozen representation (linear-probe rung)
# ---------------------------------------------------------------------------
def embed_image(model, processor, image, prompt="Describe this ECG.", system=SYSTEM_PROMPT) -> np.ndarray:
    """Mean-pool the last hidden state over tokens for one image -> a fixed-length
    embedding. No weight is updated; this is the feature the frozen probe reads."""
    import torch
    msgs = build_messages(image, prompt=prompt, system=system)
    inputs = _prepare_inputs(model, processor, msgs)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[-1][0]                 # (seq, hidden)
    return h.float().mean(dim=0).cpu().numpy()
