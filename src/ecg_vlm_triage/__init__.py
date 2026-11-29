"""
ecg_vlm_triage -- companion code for
"From Zero-Shot Failure to Parameter-Efficient Recovery:
 Whole-Recording ECG Triage with a Vision-Language Model".

Pipeline: load a recording (:mod:`data`), tile it and compute HRV
(:mod:`features`), select representative segments (:mod:`samplers`), render them
to images (:mod:`rendering`), read them out with a VLM along the adaptation
ladder (:mod:`vlm`, :mod:`probe`, :mod:`lora`), pool per-segment scores
(:mod:`aggregators`), and compare against trained baselines (:mod:`baselines`)
with paired significance testing (:mod:`stats`).
"""
from . import (config, data, features, rendering, samplers, aggregators,
               vlm, probe, lora, baselines, stats)

from .data import ECGRecord
from .features import build_segment_table, compute_hrv, detect_r_peaks
from .rendering import render_segment
from .samplers import SAMPLERS
from .aggregators import AGGREGATORS
from .stats import delong_roc_test

__version__ = "1.0.0"

__all__ = [
    "config", "data", "features", "rendering", "samplers", "aggregators",
    "vlm", "probe", "lora", "baselines", "stats",
    "ECGRecord", "build_segment_table", "compute_hrv", "detect_r_peaks",
    "render_segment", "SAMPLERS", "AGGREGATORS", "delong_roc_test",
]
