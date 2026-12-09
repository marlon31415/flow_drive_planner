#!/usr/bin/env bash
# Default SLURM resources (plain comments outside sbatch; sbatch command-line options override them).
#SBATCH --job-name=flowdrive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%j.log
#SBATCH --error=slurm-%j.err
#SBATCH --mail-type=ALL
##SBATCH --partition=<partition>   # set it (one #) if the cluster has no default partition
#
# Run a FlowDrive training or simulation with the settings in settings.sh
# (first time: cp settings.example.sh settings.sh, then set the paths).
#
#   ./run.sh train [VAR=value ...]                      e.g. ./run.sh train TRAIN_GPUS=4,5,6,7
#   ./run.sh sim   [VAR=value ...]                      e.g. ./run.sh sim SIM_RUNS=<run id>
#   sbatch [options] run.sh train|sim [VAR=value ...]   submitted from the repo root
#
# Runs in the foreground: start it inside tmux (with kinit / krenew) or with sbatch yourself.
# The job is recorded in jobs/<time>-<kind>/: settings.sh (settings.sh plus the VAR=value overrides),
# a copy of the script it runs, and output.log. The job runs from these copies, so
# the settings and scripts can be edited while it runs.
set -euo pipefail

# Repo: this script's directory (sbatch runs a copy, so then the submit directory).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$REPO/train_flow_model.py" ] || REPO="${SLURM_SUBMIT_DIR:-}"
[ -f "$REPO/train_flow_model.py" ] || { echo "run from the flow_drive_planner repo root" >&2; exit 1; }
SETTINGS="$REPO/settings.sh"
[ -f "$SETTINGS" ] || { echo "no $SETTINGS: cp settings.example.sh settings.sh and set the paths" >&2; exit 1; }
export FLOWDRIVE_REPO="$REPO"
usage() { echo "usage: $0 train|sim [VAR=value ...]" >&2; exit 1; }

JOB_KIND="${1:-}"
case "$JOB_KIND" in
    train) SCRIPT=train.sh ;;
    sim) SCRIPT=sim_flow_drive_planner.sh ;;
    *) usage ;;
esac
shift

# Overrides must name a variable of the settings file: a typo would otherwise be silently ignored.
for kv in "$@"; do
    [[ "$kv" =~ ^([A-Za-z_][A-Za-z0-9_]*)= ]] || usage
    grep -qE "(^|[[:space:]#])${BASH_REMATCH[1]}=" "$SETTINGS" \
        || { echo "unknown setting ${BASH_REMATCH[1]} (not in $SETTINGS)" >&2; exit 1; }
done

# --- record the job --------------------------------------------------------------------------------
JOB="$REPO/jobs/$(date +%Y%m%d-%H%M%S)-$JOB_KIND${SLURM_JOB_ID:+-$SLURM_JOB_ID}"
mkdir -p "$JOB"
cp "$SETTINGS" "$JOB/settings.sh"
if [ $# -gt 0 ]; then
    printf '\n# Overrides given to run.sh\n' >> "$JOB/settings.sh"
    for kv in "$@"; do printf '%s=%q\n' "${kv%%=*}" "${kv#*=}" >> "$JOB/settings.sh"; done
fi
cp "$REPO/$SCRIPT" "$JOB/$SCRIPT"
exec > >(tee -a "$JOB/output.log") 2>&1

set -a  # every setting reaches the repo script
source "$JOB/settings.sh"
set +a
echo "=== $(date '+%F %T') $JOB_KIND on $(hostname)${SLURM_JOB_ID:+, SLURM job $SLURM_JOB_ID}, record $JOB"

# --- data ------------------------------------------------------------------------------------------
# nuPlan: mount the SquashFS image, unless already mounted (other jobs on this host share the mount).
if [ -n "${NUPLAN_SQFS:-}" ]; then
    mkdir -p "$NUPLAN_DATA_ROOT"
    if mountpoint -q "$NUPLAN_DATA_ROOT"; then
        echo "nuPlan already mounted at $NUPLAN_DATA_ROOT"
    else
        squashfuse "$NUPLAN_SQFS" "$NUPLAN_DATA_ROOT"
        echo "mounted $NUPLAN_SQFS at $NUPLAN_DATA_ROOT"
    fi
fi
# Processed data: unpack FLOWDRIVE_DATA_TAR into FLOWDRIVE_DATA once (the marker means complete).
if [ -n "${FLOWDRIVE_DATA_TAR:-}" ] && [ ! -f "$FLOWDRIVE_DATA/.dataset_complete" ]; then
    echo "unpacking $FLOWDRIVE_DATA_TAR into $FLOWDRIVE_DATA ..."
    mkdir -p "$FLOWDRIVE_DATA"
    tar -xf "$FLOWDRIVE_DATA_TAR" -C "$FLOWDRIVE_DATA" --strip-components=1
    touch "$FLOWDRIVE_DATA/.dataset_complete"
fi

# --- run -------------------------------------------------------------------------------------------
status=0
bash "$JOB/$SCRIPT" || status=$?
echo "=== $(date '+%F %T') exit $status"
exit "$status"
