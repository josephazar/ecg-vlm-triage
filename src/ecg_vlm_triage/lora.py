"""
LoRA adaptation of the VLM for patient-level triage.

Rank-r adapters on the attention q/k/v/o projections plus a linear head on the
mean-pooled last hidden state, trained together under class-weighted BCE with the
backbone frozen. In the paper this updates 15,335,424 of 8.78B params (0.17%) and
gets within 0.03 AUC of 12-lead CNNs trained on the same patients. Runs on CUDA, MPS or CPU; the paper config is the
same code with ECG_VLM_MODEL set to the 8B backbone.
"""
from __future__ import annotations
import numpy as np

from . import config, vlm

ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
TRAIN_PROMPT = "Is this ECG normal or abnormal?"


def attach_lora(model, rank: int = 16, alpha: int | None = None, dropout: float = 0.05,
                targets=ATTN_TARGETS):
    """Wrap ``model`` with LoRA adapters on the attention projections.
    Returns ``(peft_model, n_trainable)``."""
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=rank, lora_alpha=alpha or 2 * rank, lora_dropout=dropout,
                     target_modules=list(targets), bias="none")
    model = get_peft_model(model, cfg)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_trainable > 0, "LoRA matched no modules -- check target_modules for this model"
    return model, n_trainable


def make_head(model, device):
    """fp32 linear classification head sized to the backbone hidden width."""
    import torch.nn as nn
    cfg = model.config
    hidden = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size
    return nn.Linear(hidden, 1).to(device).float()


def _featurize(processor, model, images, prompt=TRAIN_PROMPT):
    msgs = [processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": im},
                                       {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True) for im in images]
    inp = processor(text=msgs, images=list(images), padding=True, return_tensors="pt").to(model.device)
    if "pixel_values" in inp:
        inp["pixel_values"] = inp["pixel_values"].to(model.dtype)
    return inp


def _pooled_logits(model, head, inputs):
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[-1]                                  # (B, seq, hidden)
    mask = inputs.attention_mask.unsqueeze(-1).to(h.dtype)
    pooled = ((h * mask).sum(1) / mask.sum(1).clamp(min=1)).float()
    return head(pooled).squeeze(-1)


def train_lora(model, processor, head, images, labels, epochs: int = 3, batch: int = 2,
               lr: float = 1e-4, seed: int = 0, grad_checkpointing: bool | None = None, log=print):
    """Joint LoRA + head training. ``images`` is a list of PIL images, ``labels`` a
    parallel list of 0/1. Returns the per-epoch mean loss."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if grad_checkpointing is None:
        grad_checkpointing = (model.device.type == "cuda")
    if grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    labels = list(labels)
    pos = sum(labels); neg = len(labels) - pos
    lossf = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([neg / max(1, pos)], device=model.device))
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    model.train()
    history = []
    for ep in range(epochs):
        order = list(rng.permutation(len(images)))
        tot, nb = 0.0, 0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            ims = [images[k] for k in idx]
            y = torch.tensor([float(labels[k]) for k in idx], device=model.device)
            opt.zero_grad()
            loss = lossf(_pooled_logits(model, head, _featurize(processor, model, ims)), y)
            loss.backward(); opt.step()
            tot += float(loss); nb += 1
        mean = tot / max(1, nb)
        history.append(mean)
        log(f"  epoch {ep + 1}/{epochs}  loss={mean:.4f}")
    return history


def predict_proba(model, processor, head, images, batch: int = 2) -> np.ndarray:
    """P(abnormal) per image (the head is trained with label 1 = abnormal)."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            ims = images[i:i + batch]
            logits = _pooled_logits(model, head, _featurize(processor, model, ims))
            out.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
    return np.asarray(out)


def evaluate_auc(model, processor, head, images, labels, batch: int = 2) -> float:
    from sklearn.metrics import roc_auc_score
    p = predict_proba(model, processor, head, images, batch=batch)
    return float(roc_auc_score(labels, p)) if len(set(labels)) > 1 else float("nan")
