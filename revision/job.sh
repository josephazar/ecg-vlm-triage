#!/bin/bash -l
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.log
# Runs one revision script on a Slurm node. Submit it from the run directory, e.g.
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=3 --mem=72G -J rev-lora2k \
#          code/job.sh train_vlm.py lora --budget 2000 --seed 42
# Set ECG_DATA_ROOT, QWEN_SNAPSHOT and CONDA_ENV before submitting (sbatch passes them on),
# and SBATCH_ACCOUNT if your cluster bills jobs to an account.
set -eo pipefail
: "${ECG_DATA_ROOT:?set ECG_DATA_ROOT to the folder that holds the ECG datasets}"
: "${QWEN_SNAPSHOT:?set QWEN_SNAPSHOT to a local Qwen3-VL-8B-Instruct snapshot}"
: "${CONDA_ENV:?set CONDA_ENV to the conda environment to activate}"
export REVISION_RUN="$SLURM_SUBMIT_DIR"
module purge
module load miniconda3@4.10.3/gcc-12.1.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTHONPATH="$REVISION_RUN/legacy:$REVISION_RUN/code"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ecg-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
if [[ "$1" == specialist.py ]]; then
    export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2
    exec "$REVISION_RUN/env-code-cpu/bin/python" -u "$REVISION_RUN/code/specialist.py"
fi
python -c 'import matplotlib; from matplotlib import font_manager'
echo "Job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds)"
python -u "$REVISION_RUN/code/$1" "${@:2}"
