# Results

Outputs from the original paper runs. Each run has a summary `*.json` and a
`*_per_patient.csv` with one held-out score per recording. The name is a leftover:
on PTB-XL a patient can have several ECGs, and each one gets its own row (the
official folds keep a patient's ECGs on the same side of the split). Chapman is
split by recording within each run's cohort. To compare two methods, pick one
scoring configuration in each file and join on the held-out `record_id`s they share.
These come from Qwen3-VL-8B-Instruct on A100 GPUs, not from the small model used in
the notebooks.

In the CSVs, `patient_score` is a normality score in [1, 10] (higher = more
normal), so abnormality is `10 - patient_score`.

## Files

| Prefix | Rung / model | Cohorts |
|--------|--------------|---------|
| `results_r2_*_qwen_k1`  | zero-shot 12-lead VLM (use K=1, `hrv_kmeans`, `mean`) | ptbxl, chapman |
| `results_r3_*_fewshot`  | 4-shot in-context VLM | ptbxl, chapman |
| `results_r3_*_probe`    | frozen-embedding linear probe | ptbxl, chapman |
| `results_r3_*_lora`     | LoRA (0.17% params); the Chapman model was trained on Chapman | ptbxl, chapman |
| `results_r3_ptbxl_lora_s0`, `_s7` | LoRA extra seeds (mean and std) | ptbxl |
| `results_r3_*_baseline` | HRV+GBM and single-lead 1-D CNN | ptbxl, chapman |
| `results_r3_icentia_*`  | single-lead Holter boundary (zero-shot, HRV, LoRA, multi-segment LoRA); `mock` is the deterministic HRV rule | icentia |
| `results_r3_holter_*`   | small development Holter cohort | afdb+nsrdb |

The matched comparisons from the revision are not in this folder; they come with the
paper's supplementary material, and the code is in [`../revision/`](../revision/).

## Figures

`figures/` holds the paper figures (PDF and PNG):

- `F_ladder_v2`: the adaptation ladder, every method on the same 2,158 PTB-XL test ECGs
- `F_layer_probe`: frozen linear probes at ten depths of the model
- `F_clustering_frontier`: Icentia AUC against the number of segments, from the VLM's own scores
- `F_clustering_illustration`: HRV clusters and the five representatives on a 10 h record
- `F_ecg_12lead_vs_holter`: why it works on 12-lead ECG and not on single-lead Holter

## Reproduce

```bash
python scripts/make_figures.py
```

This regenerates the frontier figure and recomputes the ladder AUCs from the CSVs.
Notebook `08_aggregation_and_delong.ipynb` re-derives the DeLong p-values from the
same files without a GPU.
