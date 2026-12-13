"""Pinned Qwen processor, image/prompt assembly and shared supervised readout."""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from protocol import RUN, asset

SNAPSHOT = os.environ["QWEN_SNAPSHOT"]
SYSTEM = "You are an ECG analysis expert. Analyze the ECG image and provide your assessment."
QUESTION = "Is this ECG normal or abnormal?"
PROMPT = (RUN / "legacy" / "vlm_prompt_12lead.txt").read_text()
CAP = 512 ** 2


def setup(seed=42, capped=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This stage requires a scheduled GPU")
    processor = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True)
    if capped:
        processor.image_processor.size["longest_edge"] = CAP
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        SNAPSHOT, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to("cuda").eval()
    model.requires_grad_(False)
    return processor, model


def inputs(processor, ids, prompt=QUESTION, exemplars=(), prefix=""):
    # prefix: text placed after the assistant tag, as if the model had already written it.
    conversations, images = [], []
    for rid in ids:
        content = []
        for example, label in exemplars:
            content.extend([{"type": "image"}, {"type": "text", "text": "Example: " + label}])
            with Image.open(asset(example, ".png")) as picture:
                images.append(picture.convert("RGB"))
        content.extend([{"type": "image"}, {"type": "text", "text": prompt}])
        with Image.open(asset(rid, ".png")) as picture:
            images.append(picture.convert("RGB"))
        message = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        conversations.append(processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True) + prefix)
    return processor(text=conversations, images=images, padding=True, return_tensors="pt").to("cuda")


def pooled(model, batch):
    # Bypass the language-model logits since all supervised arms use final hidden states.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(**batch, use_cache=False).last_hidden_state
    mask = batch.attention_mask.unsqueeze(-1)
    return (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)


def add_adapters(base):
    from peft import LoraConfig, get_peft_model
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, bias="none",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(base, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def batches(values, size):
    for i in range(0, len(values), size):
        yield values[i:i + size]


def smoke():
    from PIL import ImageDraw
    from protocol import save_json
    processor, base = setup()
    # Transient sanity fixture, outside all clinical manifests and result directories.
    path = asset("smoke/fixture", ".png")
    path.parent.mkdir(exist_ok=True)
    picture = Image.new("RGB", (1200, 720), "white")
    ImageDraw.Draw(picture).line((0, 360, 1199, 360), fill="black")
    picture.save(path)
    batch = inputs(processor, ["smoke/fixture"] * 2)
    model = add_adapters(base)
    head = torch.nn.Linear(base.config.text_config.hidden_size, 1).cuda()
    model.train()
    head(pooled(model, batch)).mean().backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert any(g.abs().max().item() > 0 for g in gradients)
    patch = processor.image_processor.patch_size
    assert int(batch.image_grid_thw[0].prod()) * patch ** 2 <= CAP
    save_json(RUN / "smoke.json", {"gpu": torch.cuda.get_device_name(),
                                  "max_vram_bytes": torch.cuda.max_memory_allocated(),
                                  "grid": batch.image_grid_thw[0].tolist(),
                                  "snapshot": Path(SNAPSHOT).name})
    print("Smoke forward, backward, adapter gradient and pixel cap passed")


if __name__ == "__main__":
    smoke()

