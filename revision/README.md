# Revision experiments

This folder has the code for the experiments we added while revising the paper for Applied Intelligence. The original runs scored each method on its own slice of PTB-XL, which made the numbers hard to compare. Here every method is scored on the same held-out recordings.

The setup in one paragraph: PTB-XL release 1.0.3 at 100 Hz, official folds (1–8 train, 9 validation, 10 test). Training uses one ECG per patient, a balanced draw of 2,000 patients, with the first 500 and 1,000 of the draw as smaller budgets. Validation and test keep every eligible recording of folds 9 and 10 (2,146 and 2,158 ECGs). Every model picks its epoch and its decision threshold on fold 9, and fold 10 is scored once.

## Running it

The scripts expect a run directory with three subfolders: `code/` (this folder), `legacy/` (the renderer, loaders, samplers and the two prompts from the original pipeline: `scorers.py`, `ecg_loaders.py`, `ecg_features.py`, `samplers.py`, `vlm_prompt.txt`, `vlm_prompt_12lead.txt`) and `logs/`. `prepare.py` fills `assets/` with the waveforms and rendered images, and everything else writes to `results/`.

`job.sh` runs one script on a Slurm node. Before submitting, set:

```bash
export ECG_DATA_ROOT=/path/to/datasets          # ptb-xl/, ecg-arrhythmia/, icentia11k/ ...
export QWEN_SNAPSHOT=/path/to/Qwen3-VL-8B-Instruct/snapshot
export CONDA_ENV=/path/to/conda/env
export SBATCH_ACCOUNT=your_account               # only if your cluster needs one
```

The order we used:

1. `prepare.py ptbxl` and `prepare.py chapman` on a CPU node. They write the split manifests, the 100 Hz waveforms and the PNGs that every image model shares.
2. `qwen.py` on a GPU, as a smoke test. It checks that the adapters get gradients, that two-image batches work and that the pixel cap holds.
3. `cnn.py wave` and `cnn.py image` on CPU: the 12-lead waveform CNN and the CNN on the rendered images, both trained on the same 2,000 patients.
4. `train_vlm.py lora --budget N --seed S` for each budget and seed. `train_vlm.py head` caches the frozen features once and then fits the linear heads, the logistic probe and the rank-one readout control. `train_vlm.py external` reloads the seed-42 model and scores Chapman with the PTB-XL threshold.
5. `prompt_eval.py <variant>` for the prompting arms: `default` and `capped` resolution, `short` and `structured` wordings, and `four42` / `four7` for the two four-shot exemplar sets.
6. `specialist.py` for the CODE network (see below), and `profile_holter.py` for the timing runs on Icentia.
7. `summarize.py` once everything is done. It checks every prediction file against the manifest and writes the tables.

`submit_controls.sh` chains steps 2 to 7 with Slurm dependencies.

## Checks added after the first results

- `readout_sensitivity.py` sweeps learning rate and length for the two readouts on validation only. `readout_test.py` then scores the two selected readouts once on the test fold.
- `layer_features.py` reruns the frozen model and keeps pooled hidden states at ten depths (the visual tokens entering the language model, every fourth decoder layer, and the last layer) with three poolings. `layer_probe.py` fits the same probe to each, picks one on validation and scores the test fold.
- `layer_features.py --prompt clinical` and `layer_probe.py --prompt clinical` do the same on the zero-shot input itself (the clinical prompt at the 512² cap), followed by `**Score: `, the text that opens almost every zero-shot reply. At the last token of that prefix the model writes the first digit of its rating (nearly always 1, since the ratings are almost all 1 or 10), so a probe there reads the zero-shot input at the point where the rating starts. The script checks this against the saved replies of `prompt_eval.py capped`.
- `hrv_gbm.py` refits the HRV gradient-boosting baseline of the original experiments under the matched protocol: same features and classifier, same 2,000 training patients, threshold on fold 9.
- `chapman_strata.py` splits the abnormal Chapman recordings into those abnormal only through sinus bradycardia, tachycardia or irregularity, those with one of these and another finding, and the rest. It counts the transferred model's misses in each group and rescores its predictions with the first group counted as normal or left out. It runs on the saved predictions and the WFDB headers, without a GPU.
- `reviewer_followup.py` and `followup_report.py` produce the paired contrasts, the error breakdown by diagnosis, rhythm and signal quality, and the confusion counts.
- `render_dimensions.py` checks the size of every rendered PNG, and `archive_analysis.py` rebuilds the tables and the Icentia figure for the original runs from the files in `../results/`.
- `prompt_eval.py shots<k>s<seed>` runs the in-context arm with k = 2, 4, 8 or 16 examples (half normal, then half abnormal, drawn from the training patients). It makes the same random draws as the four-shot arms, so `shots4s42` is exactly `four42`.
- `train_vlm.py lora` with more seeds, and `seed_heads.py` for the matching linear heads on the cached features.
- `icentia_coverage.py` needs no model. It uses the Icentia beat and rhythm annotations to count how often each segment selector picks a window with an ectopic beat, a ventricular beat or atrial fibrillation. It compares the grid's selectors with a morphology-based k-means, a combined HRV and morphology k-means, and uniform sampling after a simple quality filter.

## Statistics

The threshold is the one that maximises sensitivity + specificity − 1 on fold 9, and a score at or above it counts as abnormal. Intervals come from 2,000 bootstrap draws that resample PTB-XL patients with all their ECGs, Chapman recordings, or Icentia patients. Paired differences reuse the same draws for both models (`statistics_ecg.py`). The primary comparison is LoRA (seed 42, 2,000 patients) against zero-shot at the same image size; everything else is secondary.

## CODE network

`specialist.py` uses the diagnostic ResNet of Ribeiro et al. trained on the Brazilian CODE cohort. Download `model/model.hdf5` from [Zenodo release 1.0.2](https://doi.org/10.5281/zenodo.3765717) to `checkpoints/ribeiro.hdf5` in the run directory (the script checks its SHA-256). It runs in its own CPU environment, `env-code-cpu/`, with Python 3.9 and `tensorflow-cpu==2.15.1 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.6.1`. The last dense layer is dropped and the same logistic probe as for the VLM is fitted on the 2,000 training patients, after the [CODE preprocessing](https://github.com/antonior92/ecg-preprocessing) of the twelve leads.
