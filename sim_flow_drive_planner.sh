#!/usr/bin/env bash
# Closed-loop nuPlan simulation of trained FlowDrive runs, scored into simulation_scores/.
#
#   SIM_RUNS=<run id or name> ./sim_flow_drive_planner.sh
#   sbatch [options] sim_flow_drive_planner.sh            SLURM: uses the GPUs and CPUs of the allocation
#
# A run is given by its MLflow run id or name only: the model is built from the params the run logged
# and checked against the checkpoint before anything is simulated. Everything is read from the environment:
#   SIM_RUNS              MLflow run ids or names                                          (required)
#   SIM_EPOCHS            checkpoint epochs, "last" = the newest one (default: last)
#   SIM_ROUTES            logged = the scenarios' own routes, alternative = SIM_ALT_ROUTES   (default: logged)
#   SIM_ALT_ROUTES        nucontrol alternative routes, relative to FLOWDRIVE_DATA (default: val14-alternative-routes.jsonl)
#   SIM_SPLITS            scenario filters: val14_long_routing, val14, test14-hard, interplan, ... (default: val14_long_routing)
#   SIM_CHALLENGES        closed_loop_reactive_agents, closed_loop_nonreactive_agents   (default: reactive)
#   SIM_POST_MODES        0 = FlowDrive, 1 = FlowDrive* (guidance and post-processing)    (default: 0)
#   SIM_KEEP              what stays of each output after scoring: none, metrics (drops the ~56 GB
#                         simulation_log/), all                                           (default: metrics)
#   SIM_GPUS              GPU ids outside SLURM (default: all)
#   SIM_PER_GPU           simulations per GPU when SIM_THREADS is empty                    (default: 20)
#   SIM_THREADS           Ray workers (default: GPUs * SIM_PER_GPU, at most one per CPU and per 4 GB
#                         of RAM); the GPUs are always split equally over the workers
#   SIM_RENDER            true = render videos into videos/
#   SIM_MOCK_DESCRIPTION  true = plan with a wrong route description (wrong-instruction test, *_wrong_cmd.csv)
#   SIM_CONFIG            config.yaml overrides on top of the run's params, "section.key=value ..."
#   SIM_EXTRA_ARGS        extra nuPlan (hydra) overrides, e.g. scenario_filter.limit_total_scenarios=4
#   SIM_SCORES_DIR        where the score tables go (default: simulation_scores)
#   FLOWDRIVE_DATA        processed data root (val14/ holds the routing files)               (required)
#   NUPLAN_DATA_ROOT, NUPLAN_MAPS_ROOT, NUPLAN_EXP_ROOT                                       (required)
#   OSRM_DATA             OSRM graphs for the route descriptions; OSRM_APPTAINER=true without docker (required)
#   MLRUNS                MLflow experiment directory (default: mlruns/0)
#   JOB_TMP               where the job's configs go (default: $TMPDIR, else /tmp/$USER)
set -euo pipefail

# Repo: FLOWDRIVE_REPO when started from a copy of this script, else this script's directory
# (sbatch runs a copy too, so fall back to the submit directory).
REPO="${FLOWDRIVE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$REPO/train_flow_model.py" ] || REPO="${SLURM_SUBMIT_DIR:-}"
[ -f "$REPO/train_flow_model.py" ] || { echo "set FLOWDRIVE_REPO to the flow_drive_planner repo" >&2; exit 1; }
cd "$REPO"
source "${VENV:-$REPO/.venv}/bin/activate"

: "${SIM_RUNS:?set SIM_RUNS}" "${FLOWDRIVE_DATA:?}" "${NUPLAN_DATA_ROOT:?}" "${NUPLAN_MAPS_ROOT:?}"
: "${NUPLAN_EXP_ROOT:?}" "${OSRM_DATA:?}"
export NUPLAN_DATA_ROOT NUPLAN_MAPS_ROOT NUPLAN_EXP_ROOT
SIM_ALT_ROUTES="${SIM_ALT_ROUTES:-val14-alternative-routes.jsonl}"
[[ "$SIM_ALT_ROUTES" = /* ]] || SIM_ALT_ROUTES="$FLOWDRIVE_DATA/$SIM_ALT_ROUTES"
MLRUNS="${MLRUNS:-$REPO/mlruns/0}"
[ -z "${SLURM_JOB_ID:-}" ] && [ -n "${SIM_GPUS:-}" ] && export CUDA_VISIBLE_DEVICES="$SIM_GPUS"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    N_GPUS=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | grep -c .)
else
    N_GPUS=$(nvidia-smi -L | grep -c '^GPU')
fi
# Ray workers: SIM_THREADS, else SIM_PER_GPU per GPU, but at most one per CPU and one per 4 GB of RAM
# (80 workers crashed a host with < 100 GB).
CPUS="${SLURM_CPUS_ON_NODE:-$(nproc)}"
MEM_GB=$(( ${SLURM_MEM_PER_NODE:-$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)} / 1024 ))
ALLOWED=$(( CPUS < MEM_GB / 4 ? CPUS : MEM_GB / 4 ))
WANTED=$(( N_GPUS * ${SIM_PER_GPU:-20} ))
THREADS="${SIM_THREADS:-$(( WANTED < ALLOWED ? WANTED : ALLOWED ))}"
# GPU fraction per simulation: the GPUs split equally over the workers (at most 1), rounded down so
# that every GPU fits its share of workers.
GPU_SHARE=$(awk -v g="$N_GPUS" -v t="$THREADS" 'BEGIN {s = g / t; if (s > 1) s = 1; printf "%.4f", int(s * 10000) / 10000}')
echo "simulation: $THREADS Ray workers on $N_GPUS GPUs, $GPU_SHARE GPU each"
# Ray workers segfaulted in getenv() inside the metrics-agent client; nothing here reads Ray metrics.
export RAY_enable_metrics_collection=0

# --- check every run before simulating anything ---------------------------------------------------
# One config per run: its logged architecture, checked against the checkpoint of its first epoch.
JOB_TMP="${JOB_TMP:-${TMPDIR:-/tmp/$USER}}"
mkdir -p "$JOB_TMP"
CONFIG_DIR="$(mktemp -d "$JOB_TMP/flowdrive_sim.XXXXXX")"
RUN_IDS=()
declare -A RUN_EPOCHS
for ref in $SIM_RUNS; do
    resolved=$(python -m flow_drive.config.job_config resolve "$MLRUNS" "$ref" ${SIM_EPOCHS:-last})
    read -r run_id epochs <<< "$resolved"
    echo "=== $ref: run $run_id, epochs $epochs"
    python -m flow_drive.config.job_config sim --data "$FLOWDRIVE_DATA" \
        --run "$MLRUNS/$run_id" --epoch "${epochs%% *}" "$CONFIG_DIR/$run_id.yaml" "${SIM_CONFIG:-}"
    RUN_IDS+=("$run_id")
    RUN_EPOCHS[$run_id]="$epochs"
done
for routes in ${SIM_ROUTES:-logged}; do
    case "$routes" in
        logged) ;;
        alternative) [ -f "$SIM_ALT_ROUTES" ] || { echo "missing SIM_ALT_ROUTES: $SIM_ALT_ROUTES" >&2; exit 1; } ;;
        *) echo "SIM_ROUTES: unknown '$routes' (logged | alternative)" >&2; exit 1 ;;
    esac
done

# Route descriptions are queried from local OSRM servers (started once, reused by later jobs).
if [ "${OSRM_APPTAINER:-false}" = true ]; then rdg start-osrm --apptainer "$OSRM_DATA"; else rdg start-osrm "$OSRM_DATA"; fi

# --- simulate --------------------------------------------------------------------------------------
# Hydra config search paths (earlier entries win).
FD_CONFIGS="pkg://flow_drive.config.scenario_filter,pkg://flow_drive.config"
NUPLAN_CONFIGS="pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.experiments"
INTERPLAN_CONFIGS="pkg://interplan.planning.script.config.common,pkg://interplan.planning.script.config.simulation"
INTERPLAN_CONFIGS+=",pkg://interplan.planning.script.experiments,pkg://nuplan.planning.script.config.common"
INTERPLAN_CONFIGS+=",pkg://nuplan.planning.script.config.simulation,pkg://nuplan.planning.script.experiments"

simulate() {  # split challenge post_mode ckpt folder alternative_routing video_dir
    local split=$1 challenge=$2 post=$3 ckpt=$4 folder=$5 alternative=$6 video_dir=$7
    local planner_args=(
        planner=flow_drive
        planner.flow_drive.ckpt_path="$ckpt"
        planner.flow_drive.mlflow_exp_name=null
        planner.flow_drive.load_run_name=null
        planner.flow_drive.load_epoch=0
        planner.flow_drive.post_mode="$post"
        planner.flow_drive.render="${SIM_RENDER:-false}"
        planner.flow_drive.video_dir="$video_dir"
        worker=ray_distributed
        worker.threads_per_node="$THREADS"
        distributed_mode=SINGLE_NODE
        enable_simulation_progress_bar=true
    )
    if [ "$split" = interplan ]; then
        NUPLAN_EXP_ROOT="$NUPLAN_EXP_ROOT/interplan_exp" python -m interplan.planning.script.run_simulation \
            +simulation=default_interplan_benchmark "${planner_args[@]}" \
            planner.flow_drive.interplan=true \
            scenario_filter=interplan10 \
            experiment_name="$folder" \
            number_of_gpus_allocated_per_simulation="$GPU_SHARE" \
            hydra.searchpath="[$FD_CONFIGS,$INTERPLAN_CONFIGS]" \
            ${SIM_EXTRA_ARGS:-}
        return
    fi
    local builder=nuplan_challenge
    [[ "$split" == *val14* ]] && builder=nuplan
    [[ "$split" == *long* ]] && builder=nuplan_long_eval
    python -m nuplan.planning.script.run_simulation \
        +simulation="$challenge" "${planner_args[@]}" \
        planner.flow_drive.alternative_routing="$alternative" \
        planner.flow_drive.mock_route_description="${SIM_MOCK_DESCRIPTION:-false}" \
        scenario_builder="$builder" \
        scenario_filter="$split" \
        experiment_uid="flow_drive/$split/$folder" \
        verbose=false \
        number_of_gpus_allocated_per_simulation="$GPU_SHARE" \
        hydra.searchpath="[$FD_CONFIGS,$NUPLAN_CONFIGS]" \
        ${SIM_EXTRA_ARGS:-}
}

score() {  # output_dir epoch scores_file
    local cleanup=()
    [ "${SIM_KEEP:-metrics}" = none ] && cleanup=(--cleanup)
    python extract_score.py "$1" "$2" --scores-file "$3" "${cleanup[@]}"
    [ "${SIM_KEEP:-metrics}" = metrics ] && rm -rf "$1/simulation_log"
    return 0
}

SCORES_DIR="${SIM_SCORES_DIR:-$REPO/simulation_scores}"
mkdir -p "$NUPLAN_EXP_ROOT" "$SCORES_DIR"
for run_id in "${RUN_IDS[@]}"; do
    export FLOW_DRIVE_CONFIG_PATH="$CONFIG_DIR/$run_id.yaml"
    for routes in ${SIM_ROUTES:-logged}; do
        if [ "$routes" = alternative ]; then
            export NUCONTROL_ALT_ROUTES_JSONL="$SIM_ALT_ROUTES"
            alternative=true suffix=_alternative
        else
            unset NUCONTROL_ALT_ROUTES_JSONL
            alternative=false suffix=
        fi
        [ "${SIM_MOCK_DESCRIPTION:-false}" = true ] && suffix+=_wrong_cmd
        for post in ${SIM_POST_MODES:-0}; do
            for epoch in ${RUN_EPOCHS[$run_id]}; do
                ckpt="$MLRUNS/$run_id/artifacts/checkpoints/epoch_${epoch}_checkpoint.pth"
                for challenge in ${SIM_CHALLENGES:-closed_loop_reactive_agents}; do
                    for split in ${SIM_SPLITS:-val14_long_routing}; do
                        if [ "$split" = interplan ] && [ "$challenge" = closed_loop_nonreactive_agents ]; then
                            continue  # interPlan has its own reactive benchmark only
                        fi
                        folder="${run_id}_${epoch}_${RANDOM}"
                        [ "$post" = 1 ] && folder+=_multi
                        video_dir=null
                        if [ "${SIM_RENDER:-false}" = true ]; then
                            video_dir="$REPO/videos/${folder}_${split}_${challenge}_post${post}"
                            mkdir -p "$video_dir"
                        fi
                        echo "=== $(date '+%F %T') run $run_id epoch $epoch: $split, $challenge, post $post, $routes routes"
                        simulate "$split" "$challenge" "$post" "$ckpt" "$folder" "$alternative" "$video_dir"
                        exp_root="$NUPLAN_EXP_ROOT"
                        [ "$split" = interplan ] && exp_root+=/interplan_exp
                        score "$exp_root/exp/simulation/$challenge/flow_drive/$split/$folder" "$epoch" \
                            "$SCORES_DIR/${run_id}_${split}_${challenge}_post${post}${suffix}.csv"
                    done
                done
            done
        done
    done
done
echo "=== $(date '+%F %T') done; scores in $SCORES_DIR/<run>_<split>_<challenge>_post<mode>[_alternative].csv"
