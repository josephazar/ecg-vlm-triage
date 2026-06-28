"""
Central configuration: model id, device, dtype, and data paths.

Everything is overridable from the environment so the same code runs on a laptop
(Apple-silicon MPS, small model) and on an A100 node (CUDA, the paper model).

  ECG_VLM_MODEL   default "Qwen/Qwen2-VL-2B-Instruct"  (paper used "Qwen/Qwen3-VL-8B-Instruct")
  ECG_VLM_DEVICE  "cuda" | "mps" | "cpu"   (auto-detected if unset)
  ECG_VLM_DTYPE   "bfloat16" | "float16" | "float32"  (sensible per-device default)
  ECG_DATA_ROOT   directory holding the datasets (default: ../../datasets)
  ECG_VLM_MAXPIX  processor max_pixels cap (default 512*512) to bound vision tokens
"""
from __future__ import annotations
import os

# --- Model -----------------------------------------------------------------
# The paper trains and evaluates Qwen3-VL-8B-Instruct on a 40 GB A100. The repo
# defaults to the much smaller Qwen2-VL-2B-Instruct so every notebook runs on a
# laptop; the code path (processor + chat template + generate / hidden states)
# is identical. Set ECG_VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct to reproduce.
PAPER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
MODEL_ID = os.environ.get("ECG_VLM_MODEL", DEFAULT_MODEL)

# --- Data ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
# Datasets are not redistributed with the repo; point ECG_DATA_ROOT at your copy.
# The default reaches the sibling `datasets/` folder used during development.
DATA_ROOT = os.environ.get("ECG_DATA_ROOT", os.path.abspath(os.path.join(_REPO, "..", "datasets")))

MAX_PIXELS = int(os.environ.get("ECG_VLM_MAXPIX", 512 * 512))


def get_device() -> str:
    """Pick the best available device unless ECG_VLM_DEVICE forces one."""
    forced = os.environ.get("ECG_VLM_DEVICE")
    if forced:
        return forced
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_dtype(device: str | None = None):
    """bf16 on CUDA, float32 on MPS/CPU (MPS bf16 support is uneven; float32 is
    safe and a 2B model fits comfortably in unified memory)."""
    import torch
    name = os.environ.get("ECG_VLM_DTYPE")
    if name:
        return getattr(torch, name)
    device = device or get_device()
    if device == "cuda":
        return torch.bfloat16
    return torch.float32


def data_dir(name: str) -> str:
    """Resolve a dataset folder under DATA_ROOT (e.g. 'ptb-xl', 'afdb')."""
    return os.path.join(DATA_ROOT, name)


def summary() -> dict:
    """Human-readable snapshot of the active configuration (used in notebooks)."""
    dev = get_device()
    return {
        "model_id": MODEL_ID,
        "paper_model": PAPER_MODEL,
        "device": dev,
        "dtype": str(get_dtype(dev)).replace("torch.", ""),
        "max_pixels": MAX_PIXELS,
        "data_root": DATA_ROOT,
    }
