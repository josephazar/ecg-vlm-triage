# Whole-Recording ECG Triage with a Vision-Language Model

Code and notebooks for the paper *From Zero-Shot Failure to Parameter-Efficient
Recovery: Whole-Recording ECG Triage with a Vision-Language Model* (under revision,
Applied Intelligence).

The question we look at is whether a general-purpose vision-language model (VLM)
can decide normal vs. abnormal for a whole ECG recording, and how to do it without
paying to process every segment of a multi-hour record. Off-the-shelf zero-shot
and few-shot prompting stay near chance on clinical 12-lead ECG, whatever the
wording, the image size or the examples we show it. The signal is there all the
same: a linear probe on the frozen model gets AUC 0.83 from the last layer and 0.88
from an early one, and a LoRA adaptation of 0.17% of the weights reaches 0.86. That
is close to, but still a little below, 12-lead CNNs trained on the same 2,000
patients (0.89). Trained on PTB-XL only, the adapted model ranks Chapman recordings
at 0.77. On long recordings, scoring five segments instead of fifty cuts the time per
record by 86%, and HRV clustering picks the windows with ectopic beats about twice as
often as uniform sampling. None of this carries over to single-lead long-term
Holter, though: the VLM stays near chance at any budget, and plain HRV signal
processing wins.

<p align="center">
  <img src="results/figures/F_ladder_v2.png" width="720" alt="The adaptation ladder on PTB-XL">
</p>

## Main results

Every row is scored on the same 2,158 held-out PTB-XL recordings (official fold 10,
1,877 patients), and every trained model saw the same 2,000 training patients:

| Method                                              | AUC                        |
|-----------------------------------------------------|----------------------------|
| Zero-shot VLM (3 prompts, 2 image sizes)            | 0.52 to 0.57               |
| Few-shot VLM (2 to 16 examples, 2 draws each)       | 0.50 to 0.62               |
| Linear probe on frozen features, last layer         | 0.826                      |
| Linear probe on frozen features, layer 4            | 0.876                      |
| LoRA, 0.17% of the weights                          | 0.861 (0.867 ± 0.006, 5 seeds) |
| Frozen CODE ECG network + linear probe              | 0.831                      |
| 12-lead waveform CNN                                | 0.888                      |
| CNN on the same rendered images                     | 0.890                      |

The layer-4 probe was picked on the validation fold. Intervals, sensitivity,
specificity and predictive values are in the paper. On Chapman-Shaoxing/Ningbo, a
LoRA model trained within Chapman gets 0.910, and the PTB-XL model applied to
Chapman without any Chapman data gets 0.769.

<p align="center">
  <img src="results/figures/F_layer_probe.png" width="620" alt="Frozen probes at every depth">
</p>

## What changed after review

The first version of the paper overstated three things:

- The figure of AUC against the number of segments had been drawn from a
  deterministic HRV rule we used while building the pipeline, not from the VLM. With
  the VLM's own scores there is no plateau at K=5. `results/figures/F_clustering_frontier.png`
  now shows the real curves.
- The Chapman result of 0.91 came from a model trained on Chapman, not from
  transfer. The transfer number is 0.77.
- The 1-D CNN we called a supervised ceiling only saw one lead. Against 12-lead
  CNNs trained on the same patients, LoRA is about 0.03 behind.

The code for the matched comparisons and the other checks the reviewers asked for is
in [`revision/`](revision/).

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
results/              per-recording scores, JSONs, figures
revision/             matched comparisons and checks added during the revision (Slurm)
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

These reproduce the original runs. The matched comparisons from the revision, where
every method is scored on the same test recordings, run on a Slurm cluster; see
[`revision/README.md`](revision/README.md).

## Citation

```bibtex
@article{azar2026ecgvlm,
  title   = {From Zero-Shot Failure to Parameter-Efficient Recovery:
             Whole-Recording ECG Triage with a Vision-Language Model},
  author  = {Azar, Joseph and Du, Ke and Couturier, Rapha\"el and Yan, Jiaxing and Bai, Boyang},
  journal = {Applied Intelligence (under review)},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The datasets keep their own licenses.
