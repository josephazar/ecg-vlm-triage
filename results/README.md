# Results

Outputs from the paper runs. Each run has a summary `*.json` and a
`*_per_patient.csv` with one held-out score per patient (used for the DeLong
tests). These come from Qwen3-VL-8B-Instruct on A100 with the official
patient-disjoint splits, not from the small surrogate used in the notebooks.

In the CSVs, `patient_score` is a normality score in [1, 10] (higher = more
normal), so abnormality is `10 - patient_score`.

## Files

| Prefix | Rung / model | Cohorts |
|--------|--------------|---------|
| `results_r3_*_fewshot`  | 4-shot in-context VLM | ptbxl, chapman |
| `results_r3_*_probe`    | frozen-embedding linear probe | ptbxl, chapman |
| `results_r3_*_lora`     | LoRA (0.17% params) | ptbxl, chapman |
| `results_r3_ptbxl_lora_s0`, `_s7` | LoRA extra seeds (mean and std) | ptbxl |
| `results_r3_*_baseline` | HRV+GBM and 1-D CNN | ptbxl, chapman |
| `results_r3_icentia_*`  | single-lead Holter boundary (zero-shot, HRV, LoRA, multi-segment LoRA) | icentia |
| `results_r3_holter_*`   | small development Holter cohort | afdb+nsrdb |

## Figures

`figures/` holds the paper figures (PDF and PNG):

- `F_ladder_final`: the adaptation ladder on PTB-XL
- `F_clustering_frontier`: AUC vs. segment budget K
- `F_clustering_illustration`: HRV clusters and representatives across a 10 h record
- `F_ecg_12lead_vs_holter`: why it works on 12-lead and not single-lead Holter

## Reproduce

```bash
python scripts/make_figures.py
```

This regenerates the frontier figure and recomputes the ladder AUCs from the CSVs.
Notebook `08_aggregation_and_delong.ipynb` re-derives the DeLong p-values from the
same files without a GPU.
