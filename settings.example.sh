# FlowDrive settings: the one place to configure training and simulation.
# settings.sh is your local copy of settings.example.sh (not tracked by git).
#
#   ./run.sh train [VAR=value ...]     ./run.sh sim [VAR=value ...]     (inside tmux, or via sbatch)
#
# run.sh copies this file (plus the VAR=value overrides) into jobs/<time>-<kind>/ when the job starts;
# that copy is the record of what the job used. Every variable here is exported to
# train.sh or sim_flow_drive_planner.sh; their headers list all variables they read.
# Lists are whitespace-separated strings.

# ==================================================================================================
# Data: where it lies and where it is mounted / unpacked
# ==================================================================================================
# nuPlan: NUPLAN_DATA_ROOT is the dataset directory. With NUPLAN_SQFS set, the image is mounted there
# (squashfuse; skipped if already mounted). Unmount: fusermount -u "$NUPLAN_DATA_ROOT"
NUPLAN_SQFS=                                # e.g. /path/to/nuplan.sqfs; empty: no mount
NUPLAN_DATA_ROOT=/path/to/nuplan/dataset
NUPLAN_MAPS_ROOT="$NUPLAN_DATA_ROOT/maps"

# Processed FlowDrive data (train/, val14/, generated sets). With FLOWDRIVE_DATA_TAR set, the tar is
# unpacked into FLOWDRIVE_DATA first (once; the marker file .dataset_complete means done).
FLOWDRIVE_DATA=/path/to/processed
FLOWDRIVE_DATA_TAR=

OSRM_DATA=/path/to/osrm                  # OSRM graphs for the route descriptions
OSRM_APPTAINER=false                      # true: start OSRM with apptainer instead of docker
NUPLAN_EXP_ROOT="$HOME/nuplan/exp"        # simulation outputs

# ==================================================================================================
# Training (train.sh)
# ==================================================================================================
TRAIN_GPUS=0,1,2,3           # outside SLURM; under SLURM the allocation's GPUs are used
MLFLOW_RUN_NAME=             # empty: MLflow picks a random name

# Generated data trained alongside train/ (source 2): a folder in FLOWDRIVE_DATA, empty = original data
# only. TRAIN_ALT_LISTS: its manifests as "list.json[:weight]"; a weight multiplies the cluster-balanced
# sampling weights of that manifest's rows.
TRAIN_ALT_DATA=
TRAIN_ALT_LISTS="scenarios_training.json:1.0"
# v6 example:
# TRAIN_ALT_DATA=train_alt_pace_v6_mc
# TRAIN_ALT_LISTS="scenarios_training_lanechange_midchange_clean_gap1_parents.json:1.0
#                  scenarios_training_lanechange_midchange_clean_gap1_midchange.json:3.0"

# config.yaml overrides, "section.key=value" (YAML values); a key missing from config.yaml is an error.
TRAIN_CONFIG="
    train.batch_size=350
    train.num_epochs=200            # length of the cosine LR schedule; 200 keeps runs comparable
    train.stop_epoch=100            # ends the run early without changing the schedule
    train.learning_rate=0.0002
    train.warmup_steps=1500
    train.num_workers=16
    data_processing.route_arrive_heading_fix=false
    encoder.route_pool_level=step   # FD-LG
    encoder.route_fusion=m2r
    encoder.max_route_steps=3
    encoder.route_aux_loss=true
    encoder.route_fusion_binary=true
    encoder.route_gated_residual=true
    encoder.use_spatial_attn_bias=false
    encoder.route_token_pool=cls
    encoder.route_polyline_heading=false
    encoder.route_step_pose=true
"

# ==================================================================================================
# Simulation (sim_flow_drive_planner.sh)
# ==================================================================================================
# Runs by MLflow run id or name; each run's model is built from its logged params, nothing to set here.
SIM_RUNS=                          # run ids or names
SIM_EPOCHS=last                    # or epoch numbers
SIM_ROUTES=logged                  # logged = Val14-long, alternative = Val14-long-alt (SIM_ALT_ROUTES)
SIM_ALT_ROUTES=val14-alternative-routes.jsonl  # in FLOWDRIVE_DATA
SIM_SPLITS=val14_long_routing
SIM_CHALLENGES=closed_loop_reactive_agents
SIM_POST_MODES=0                   # 0 FlowDrive, 1 FlowDrive*
SIM_KEEP=metrics                   # none | metrics (drops simulation_log/, ~56 GB per val14-long run) | all
SIM_GPUS=0                         # outside SLURM
SIM_PER_GPU=20                     # simulations per GPU when SIM_THREADS is empty
SIM_THREADS=                       # Ray workers; empty: GPUs * SIM_PER_GPU, at most one per CPU and per 4 GB RAM
SIM_RENDER=false
SIM_MOCK_DESCRIPTION=false         # wrong-instruction test; scores go to *_wrong_cmd.csv
SIM_CONFIG=                        # config.yaml overrides on top of the run's params
SIM_EXTRA_ARGS=                    # nuPlan hydra overrides, e.g. scenario_filter.limit_total_scenarios=4
SIM_SCORES_DIR=                    # empty: simulation_scores/
