<div align="center">
    <h2>FlowDrive:<br/>moderated flow matching with data balancing for trajectory planning
    <br/>
    <br/>
    <a href="https://arxiv.org/abs/2509.21961">
      <img src='https://img.shields.io/badge/arXiv-2509.21961-b31b1b.svg'>
    </a>
    <a href="https://github.com/psf/black">
      <img src="https://img.shields.io/badge/code%20style-black-000000.svg">
    </a>
    </h2>
</div>

## News <a name="news"></a>
- **`2026/02/17`** Initial code release
- **`2025/09/26`** FlowDrive [paper](https://arxiv.org/abs/2509.21961) published on arXiv.

## Demo Figures & Videos
All demonstration GIFs correspond to figures in the paper.

### Figure 7: Challenging Scenarios on nuPlan (Rows 1–4)
|                          Row 1                           |                          Row 2                           |
| :------------------------------------------------------: | :------------------------------------------------------: |
| ![Fig7 Row1](videos/challenging_scenarios/Fig7_row1.gif) | ![Fig7 Row2](videos/challenging_scenarios/Fig7_row2.gif) |
|                          Row 3                           |                          Row 4                           |
| ![Fig7 Row3](videos/challenging_scenarios/Fig7_row3.gif) | ![Fig7 Row4](videos/challenging_scenarios/Fig7_row4.gif) |

### Figure 8: Challenging Scenarios on InterPlan (Rows 1–2)
|                          Row 1                           |                          Row 2                           |
| :------------------------------------------------------: | :------------------------------------------------------: |
| ![Fig8 Row1](videos/challenging_scenarios/Fig8_row1.gif) | ![Fig8 Row2](videos/challenging_scenarios/Fig8_row2.gif) |

## Getting Started

- Setup the nuPlan dataset following the [offiical-doc](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html)

### Install dependencies

#### Install nuplan-devkit using the following commands or see the [official doc](https://nuplan-devkit.readthedocs.io/en/latest/installation.html)
```bash
git clone https://github.com/motional/nuplan-devkit.git && cd nuplan-devkit
conda env create -f environment.yml
conda activate nuplan 
python -m pip install -e .
```
- Depending on your nuplan dataset location, you may need to add `splits` in the following two config files accordingly:
  - In `nuplan-devkit/nuplan/planning/script/config/common/scenario_builder/nuplan_challenge.yaml`, change the `data_root: ${oc.env:NUPLAN_DATA_ROOT}/nuplan-v1.1/test/` to `data_root: ${oc.env:NUPLAN_DATA_ROOT}/nuplan-v1.1/splits/test/`.
  - In `nuplan-devkit/nuplan/planning/script/config/common/scenario_builder/nuplan.yaml`, change `data_root: ${oc.env:NUPLAN_DATA_ROOT}/nuplan-v1.1/trainval` to `data_root: ${oc.env:NUPLAN_DATA_ROOT}/nuplan-v1.1/splits/trainval`.


#### setup InterPlan devkit
```bash
cd ..
git clone https://github.com/mh0797/interPlan.git && cd interPlan
python -m pip install -e .
```
- You may need to change the config file `interPlan/interplan/planning/script/config/common/scenario_builder/interplan.yaml`, change `data_root: ${oc.env:NUPLAN_DATA_ROOT}/nuplan-v1.1/trainval` to `data_root: ${oc.env:NUPLAN_DATA_ROOT}/nuplan-v1.1/splits/test`.

#### setup TuPlan Garage
```bash
cd ..
git clone https://github.com/autonomousvision/tuplan_garage.git && cd tuplan_garage
python -m pip install -e .
```
- Replace the code `tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/observation/pdm_object_manager.py` by our code in `flow_drive_planner/assets/adapted_tuplan_code/pdm_object_manager.py`. The main fix with this code is that the objects predicted with constant velocity are now moving along their velocity direction, instead of the heading direction. This fix improves the performance of PDM and FlowDrive* significantly.

#### setup FlowDrive Planner
```bash
cd flow_drive_planner
python -m pip install -e .
```

### Configuration
Training and simulation are configured in one file and started with `run.sh`:
```bash
cp settings.example.sh settings.sh   # local, not tracked; set the data paths there
./run.sh train [VAR=value ...]       # or: sbatch [options] run.sh train
./run.sh sim   [VAR=value ...]       # or: sbatch [options] run.sh sim
```
`VAR=value` overrides a variable of `settings.sh` for this job only. Each job is recorded in
`jobs/<time>-<kind>/` (settings used, script copy, `output.log`). Default SLURM resources are the
`#SBATCH` lines at the top of `run.sh`; options given to `sbatch` override them.

### Closed-loop Evaluation
Set `SIM_RUNS` (MLflow run ids or names) and `SIM_EPOCHS` in `settings.sh`, then `./run.sh sim`. A model
is given by its run only: its architecture is taken from the params the run logged and checked against
the checkpoint. All simulation variables are listed in `settings.sh` and in the header of
`sim_flow_drive_planner.sh`.

### Visualize the evaluation results
- Modify the visualization script `run_nuboard_flow.py` accordingly
- Run the visualization script `python run_nuboard_flow.py`

### Training
- Configure the dara processing script `data_process.sh` and preprocess the training data
```bash
chmod +x data_process.sh
./data_process.sh
```
- Run the training with `./run.sh train`. `config.yaml` stays as it is: the overrides in `TRAIN_CONFIG`
  (`settings.sh`) and the data paths go into a copy for the job. The first training with
  `weighted_sampling=True` computes the sampling weights and saves them next to the processed data.

## License <a name="license"></a>

All assets and code are under the [Apache 2.0 license](./LICENSE) unless specified otherwise.

## Citation <a name="citation"></a>
If you find this work useful, please consider citing:
```bibtex
@article{wang2025flowdrivemoderatedflowmatching,
      title={FlowDrive: moderated flow matching with data balancing for trajectory planning}, 
      author={Lingguang Wang and Ömer Şahin Taş and Marlon Steiner and Christoph Stiller},
      year={2025},
      eprint={2509.21961},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2509.21961}, 
}
```

## Acknowledgement
FlowDrive Planner is greatly inspired by the following open-source projects and we reuse some code from them
: [Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner), [nuplan-devkit](https://github.com/motional/nuplan-devkit), [tuplan_garage](https://github.com/autonomousvision/tuplan_garage), [planTF](https://github.com/jchengai/planTF), [pluto](https://github.com/jchengai/pluto), [DiT](https://github.com/facebookresearch/DiT)
