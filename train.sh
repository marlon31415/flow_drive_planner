#!/usr/bin/env bash
# Train FlowDrive on one node.
#
#   ./train.sh [GPU_IDS]          e.g. ./train.sh 0,1,2,3 (default: TRAIN_GPUS, else all GPUs)
#   sbatch [options] train.sh     SLURM: trains on the GPUs of the allocation
#
# Everything is read from the environment; config.yaml is not edited:
#   FLOWDRIVE_DATA      processed data root: train/, val14/ and generated sets      (required)
#   NUPLAN_DATA_ROOT    nuPlan dataset root, NUPLAN_MAPS_ROOT nuPlan maps (only balance_mode scenario_type)
#   TRAIN_CONFIG        config.yaml overrides "section.key=value", whitespace-separated, # comments
#   TRAIN_ALT_DATA      generated data trained alongside train/ (folder in FLOWDRIVE_DATA); empty: none
#   TRAIN_ALT_LISTS     its manifests, "list.json[:weight] ..." (default scenarios_training.json)
#   MLFLOW_RUN_NAME     name of the MLflow run (default: random)
#   TRAIN_GPUS          GPU ids outside SLURM
#   JOB_TMP             where the job's config goes (default $TMPDIR, else /tmp/$USER)
set -euo pipefail

# Repo: FLOWDRIVE_REPO when started from a copy of this script, else this script's directory
# (sbatch runs a copy too, so fall back to the submit directory).
REPO="${FLOWDRIVE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$REPO/train_flow_model.py" ] || REPO="${SLURM_SUBMIT_DIR:-}"
[ -f "$REPO/train_flow_model.py" ] || { echo "set FLOWDRIVE_REPO to the flow_drive_planner repo" >&2; exit 1; }
cd "$REPO"
source "${VENV:-$REPO/.venv}/bin/activate"

: "${FLOWDRIVE_DATA:?set FLOWDRIVE_DATA}"

# --- GPUs ------------------------------------------------------------------------------------------
if [ -n "${SLURM_JOB_ID:-}" ]; then
    GPUS="${CUDA_VISIBLE_DEVICES:?SLURM allocation without GPUs}"
else
    GPUS="${1:-${TRAIN_GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}}"
fi
NUM_GPUS=$(tr ',' '\n' <<< "$GPUS" | wc -l)

# --- job config ------------------------------------------------------------------------------------
JOB_TMP="${JOB_TMP:-${TMPDIR:-/tmp/$USER}}"
mkdir -p "$JOB_TMP"
export FLOW_DRIVE_CONFIG_PATH="$(mktemp -d "$JOB_TMP/flowdrive_train.XXXXXX")/config.yaml"
ALT_ARGS=()
if [ -n "${TRAIN_ALT_DATA:-}" ]; then
    ALT_ARGS=(--alt-data "$TRAIN_ALT_DATA")
    for item in ${TRAIN_ALT_LISTS:-scenarios_training.json}; do ALT_ARGS+=(--alt-list "$item"); done
fi
python -m flow_drive.config.job_config train \
    --data "$FLOWDRIVE_DATA" --nuplan-data "${NUPLAN_DATA_ROOT:-}" --nuplan-maps "${NUPLAN_MAPS_ROOT:-}" \
    "${ALT_ARGS[@]}" "$FLOW_DRIVE_CONFIG_PATH" "${TRAIN_CONFIG:-}"
export MLFLOW_RUN_NAME="${MLFLOW_RUN_NAME:-}"
echo "config: $FLOW_DRIVE_CONFIG_PATH, GPUs: $GPUS, MLflow run name: ${MLFLOW_RUN_NAME:-<random>}"

# --- train -----------------------------------------------------------------------------------------
# Sampling weights are cached next to the data; computing them can take a while on first use.
python prepare_dataset_weights.py

# Free port, picked only now: a port chosen before the weights step can be taken in the meantime.
MASTER_PORT=29500
while ss -ltn 2>/dev/null | grep -q ":$MASTER_PORT "; do MASTER_PORT=$((MASTER_PORT + 1)); done

CUDA_VISIBLE_DEVICES="$GPUS" torchrun --nproc_per_node="$NUM_GPUS" --master_port="$MASTER_PORT" \
    train_flow_model.py
