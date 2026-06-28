# Patient-Level ECG Triage with Vision-Language Models

Code and notebooks for the paper *From Zero-Shot Failure to Parameter-Efficient
Recovery: Patient-Level ECG Triage with Vision-Language Models* (under review,
Applied Intelligence).

The question we look at is whether a general-purpose vision-language model (VLM)
can decide normal vs. abnormal for a whole ECG recording, and how to do it without
paying to process every segment of a multi-hour record. Off-the-shelf zero-shot
and few-shot prompting come out at chance on clinical 12-lead ECG. But the signal
is already there in the model's frozen features (a linear probe gets AUC 0.80), and
a LoRA adaptation of 0.17% of the weights brings it up to a fully supervised
ceiling (AUC 0.858), on two separate cohorts. An HRV-based clustering step cuts the
number of VLM calls by about 10x on long recordings. None of this carries over to
single-lead long-term Holter, where plain HRV signal processing wins.

<p align="center">
  <img src="results/figures/F_ladder_final.png" width="640" alt="The adaptation ladder on PTB-XL">
</p>

## Main results

Patient-level held-out test AUC on the two 12-lead cohorts:

| Method                              | PTB-XL          | Chapman |
|-------------------------------------|-----------------|---------|
| Zero-shot VLM                       | 0.50            | 0.55    |
| Few-shot VLM (k=4, in-context)      | 0.53            | 0.52    |
| HRV + gradient boosting (trained)   | 0.68            | 0.96    |
| 1-D CNN (supervised ceiling)        | 0.85            | 0.90    |
| Frozen-embedding probe              | 0.80            | 0.87    |
| LoRA (0.17% params)                 | 0.858 ± 0.005   | 0.91    |

Paired DeLong tests on shared test patients: few-shot vs. zero-shot p=0.22 (not
significant); LoRA vs. zero-shot +0.31, p=4e-13; LoRA vs. the supervised CNN +0.01,
p=0.45 (no detectable difference). The numbers live in [`results/`](results/).

## Models

The paper runs Qwen3-VL-8B-Instruct on a 40 GB A100. The notebooks here default to
the smaller Qwen2-VL-2B-Instruct so they run on a laptop; the code path is the same
either way. To use the paper model:

```bash
export ECG_VLM_MODEL="Qwen/Qwen3-VL-8B-Instruct"   # default: Qwen/Qwen2-VL-2B-Instruct
```

The committed notebook outputs come from the 2B model on 2-3 samples, so they show
the mechanism, not the paper's numbers. For those, use the scripts with the 8B
model on the full splits.

## Layout

```
src/ecg_vlm_triage/   the library (pip install -e .)
  config.py           model id, device (cuda/mps/cpu), dtype, data paths
  data.py             ECGRecord + loaders (PTB-XL, Chapman, MIT-BIH, Icentia)
  features.py         R-peak detection and time-domain HRV
  rendering.py        signal -> ECG image
  samplers.py         HRV-k-means / uniform / random / variance segment selection
  aggregators.py      pool segment scores into a patient decision
  vlm.py              zero/few-shot scoring + frozen embeddings
  probe.py            linear probe on frozen embeddings
  lora.py             LoRA adaptation + classification head
  baselines.py        HRV+GBM and 1-D CNN
  stats.py            DeLong paired-AUC test
notebooks/            walkthroughs, run with outputs
scripts/              reproduce each rung and the figures
results/              per-patient scores, JSONs, figures
```

## Notebooks

The first three need no GPU. 04-07 load the small VLM.

| # | File | Content |
|---|------|---------|
| 01 | `01_visualization.ipynb`           | load a recording, plot the 12 leads |
| 02 | `02_timeseries_to_image.ipynb`     | turn a 1-D signal into the ECG image the VLM reads |
| 03 | `03_hrv_clustering_frontend.ipynb` | HRV features and k-means segment selection on a Holter record |
| 04 | `04_zeroshot_vlm.ipynb`            | score a rendered ECG zero-shot, parse the 1-10 reply |
| 05 | `05_fewshot_vlm.ipynb`             | in-context (k=4) prompting with labelled exemplars |
| 06 | `06_frozen_probe.ipynb`            | linear probe on frozen embeddings |
| 07 | `07_lora_finetuning.ipynb`         | a small LoRA adaptation, end to end |
| 08 | `08_aggregation_and_delong.ipynb`  | pooling rules and DeLong on the released scores |

## Install

```bash
git clone https://github.com/josephazar/ecg-vlm-triage.git
cd ecg-vlm-triage
python -m pip install -e .            # add ".[notebooks]" for Jupyter
```

Python 3.10+. A CUDA GPU helps for the 8B model; the 2B default runs on Apple MPS
or CPU.

## Data

The datasets are public but not included here. Download them and set
`ECG_DATA_ROOT`:

```bash
export ECG_DATA_ROOT=/path/to/datasets
```

`scripts/download_data.py` lists the sources. Expected folders: `ptb-xl/`,
`ecg-arrhythmia/` (Chapman), `afdb/`, `nsrdb/`, `icentia11k/`.

## Reproducing the paper

```bash
export ECG_VLM_MODEL="Qwen/Qwen3-VL-8B-Instruct"
python scripts/run_zeroshot.py  --dataset ptbxl
python scripts/run_fewshot.py   --dataset ptbxl --shots 4
python scripts/run_probe.py     --dataset ptbxl
python scripts/run_lora.py      --dataset ptbxl --seeds 0 7 42
python scripts/run_baselines.py --dataset ptbxl
python scripts/make_figures.py
```

## Citation

```bibtex
@article{azar2026ecgvlm,
  title   = {From Zero-Shot Failure to Parameter-Efficient Recovery:
             Patient-Level ECG Triage with Vision-Language Models},
  author  = {Azar, Joseph and Couturier, Rapha\"el and Du, Ke},
  journal = {Applied Intelligence (under review)},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The datasets keep their own licenses.
