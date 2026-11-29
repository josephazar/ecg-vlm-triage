#!/bin/bash
# Run from a staged Hélios run directory after the GPU smoke test passes.
set -euo pipefail
ptb_job=${1:?PTB preparation job ID}
chapman_job=${2:?Chapman preparation job ID}
wave_job=${3:?Waveform CNN job ID}
image_job=${4:?Image CNN job ID}
test -s smoke.json
exec 9>submission.lock
flock -n 9
touch control_jobs.tsv
gpu=(--partition=gpu --gres=gpu:1 --cpus-per-task=3 --mem=72G --time=12:00:00)
cpu=(--partition=smp --cpus-per-task=2 --mem=6G --time=02:00:00)
declare -a all=("$wave_job" "$image_job")

submit() {
    local key=$1 dep=$2 device=$3
    shift 3
    local id
    id=$(awk -v key="$key" '$1==key {print $2}' control_jobs.tsv)
    if [[ -z "$id" ]]; then
        local -a opts=()
        if [[ "$device" == gpu ]]; then opts=("${gpu[@]}"); else opts=("${cpu[@]}"); fi
        if [[ -n "$dep" ]]; then opts+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes); fi
        id=$(sbatch --parsable "${opts[@]}" -J "rev-$key" code/job.sh "$@")
        printf '%s\t%s\n' "$key" "$id" >> control_jobs.tsv
    fi
    all+=("$id")
    last_id=$id
}
ptb_dep=$ptb_job
if [[ -s ptbxl_manifest.csv ]]; then ptb_dep=""; fi
if [[ ! -s checkpoints/ribeiro.hdf5 || ! -x env-code-cpu/bin/python ]]; then
    echo "Stage the CODE checkpoint and its isolated CPU environment as described in the README." >&2
    exit 1
fi
code_cpu=(--partition=smp --mem=16G --cpus-per-task=8 --time=02:00:00)
if [[ -n "$ptb_dep" ]]; then code_cpu+=(--dependency="afterok:$ptb_dep" --kill-on-invalid-dep=yes); fi
specialist=$(awk '$1=="specialist" {print $2}' control_jobs.tsv)
if [[ -z "$specialist" ]]; then
    specialist=$(sbatch --parsable "${code_cpu[@]}" -J rev-specialist code/job.sh specialist.py)
    printf 'specialist\t%s\n' "$specialist" >> control_jobs.tsv
fi
all+=("$specialist")
submit lora2k "$ptb_dep" gpu train_vlm.py lora
primary=$last_id
submit capped "$ptb_dep" gpu prompt_eval.py capped
submit head "$ptb_dep" gpu train_vlm.py head
transfer_dep=$primary
if [[ ! -s chapman_manifest.csv ]]; then transfer_dep="$primary:$chapman_job"; fi
submit transfer "$transfer_dep" gpu train_vlm.py external
submit native "$ptb_dep" gpu prompt_eval.py default
for setting in 500:42 1000:42 2000:0 2000:7; do
    n=${setting%:*}
    s=${setting#*:}
    submit "L${n}s${s}" "$ptb_dep" gpu train_vlm.py lora --budget "$n" --seed "$s"
done
for variant in short four42 four7; do
    submit "$variant" "$ptb_dep" gpu prompt_eval.py "$variant"
done
submit profile "" gpu profile_holter.py
dep=$(IFS=:; echo "${all[*]}")
submit tables "$dep" cpu summarize.py
cat control_jobs.tsv

