# RheoAgent

**Robot–material interaction determines which rheological fluids require a material description**

Code for the simulations, policy training, evaluations and analyses of the paper. A robot pours and transports
non-Newtonian materials. Two policies with the same sensing are compared: one is given the material description
(Herschel–Bulkley consistency *K*, yield stress *τ<sub>y</sub>*, flow index *n*, density *ρ* and wall-slip length
*λ*), the other is not. Which fluids need the description depends on the robot–material interaction, not on the
material alone.

<table align="center">
  <tr>
    <th></th>
    <th colspan="2">Pouring (1.5× speed)</th>
    <th colspan="2">Transporting (2.5× speed)</th>
  </tr>
  <tr>
    <th></th>
    <th>Water</th>
    <th>Honey</th>
    <th>Water</th>
    <th>Honey</th>
  </tr>
  <tr>
    <th>Material-agnostic<br/>policy (M6)<br/><sub>no description</sub></th>
    <td><img src="docs/media/pour_water_agnostic.gif" width="200"/><br/>96%</td>
    <td><img src="docs/media/pour_honey_agnostic.gif" width="200"/><br/><b>32%</b></td>
    <td><img src="docs/media/transport_water_agnostic.gif" width="200"/><br/><b>78%</b></td>
    <td><img src="docs/media/transport_honey_agnostic.gif" width="200"/><br/>100%</td>
  </tr>
  <tr>
    <th>Full-description<br/>policy (M0)<br/><sub>measured description</sub></th>
    <td><img src="docs/media/pour_water_full.gif" width="200"/><br/>97%</td>
    <td><img src="docs/media/pour_honey_full.gif" width="200"/><br/>78%</td>
    <td><img src="docs/media/transport_water_full.gif" width="200"/><br/>95%</td>
    <td><img src="docs/media/transport_honey_full.gif" width="200"/><br/>100%</td>
  </tr>
</table>

Each clip shows the UR robot (top) and the simulation of the same material at its measured description (bottom).
The percentage under each clip is the mean quality of that policy on the robot: the collected fraction for pouring,
the retained fraction for transporting. Omitting the description costs honey in pouring but not in transporting,
and water in transporting but not in pouring.

### Tolerance maps

A condition is tolerant when its omission cost, the full-description minus the material-agnostic quality, stays within
2 pp. For each task, a tolerance map fitted to simulated paired evaluations predicts this label for every description
(*K*, *τ<sub>y</sub>*, *n*, *ρ*, *λ*); as a conservative choice for deployment, it also requires both predicted qualities
to reach 95%. Projected onto consistency and yield stress, the two maps disagree over a fifth of the plane, and the
published property ranges of 36 everyday materials (boxes, crosses and bars; the 10 tested on the robot are numbered) fall on
either side of the boundaries. The maps turn these ranges into a per-task decision: omit the description, calibrate,
or first measure the properties that decide it (`analysis/`, Results, *Deciding when to calibrate*).

<p align="center"><img src="docs/media/tolerance_map.png" width="860"/></p>

The simulator is a batched GPU material point method (MPM) written in Taichi, with a regularized Herschel–Bulkley
material, Navier wall slip and a UR robot effector. Each task runs hundreds of materials in parallel lanes.

## Contents

| Path | Content |
|---|---|
| `source/rheo` | MPM simulator: Herschel–Bulkley material, wall slip, kinematic cup and bowl boundaries, effectors, sensors |
| `source/rheo_env` | `Pouring-v0` and `Transport-v0` (gymnasium), PPO configuration, domain randomization |
| `source/rheo_asset` | Meshes, signed distance fields and initial particle states of the two tasks |
| `script/RL/ppo` | Policy training (`train.py`) and closed-loop evaluation (`play.py`) |
| `script/EXP/exp2.1` | *Nonuniform tolerance*: paired evaluation of five controller pairs on 1,792 material conditions |
| `script/EXP/exp2.2` | *Nonuniform tolerance* and *Interaction-dependent control relevance*: fixed-motion and partner replays |
| `script/EXP/exp2.3` | *Validation on a real robot*: slip probe and simulations at the measured descriptions; *Deciding when to calibrate*: simulated map panels |
| `analysis` | *Validation on a real robot*: robot judgments (Table 1); *Deciding when to calibrate*: tolerance maps, published ranges, calibration plans |
| `link_data.sh` | Links the data package into the folders the scripts read |

## Install

Linux with an NVIDIA GPU and CUDA 12.8.

```bash
conda create -n rheo python=3.10 -y && conda activate rheo
pip install -r requirements.txt
pip install -e .
```

## Data

The trained policies, simulation outputs, rheometry, physical-trial records and literature lookup are in the data
package on Dryad, [doi:10.5061/dryad.15dv41pd1](https://doi.org/10.5061/dryad.15dv41pd1). Unpack `data_core.zip`, then:

```bash
bash link_data.sh /path/to/data_core
export RHEO_DATA=/path/to/data_core RHEO_OUT=$PWD/outputs/analysis
```

`link_data.sh` only creates symbolic links. The policies appear under `logs/rsl_rl/paper/`: `M0` (full
description, called *oracle* in the code) and `M6` (description omitted, *blind_all*), each for training seeds 42–46.
The scripts check the SHA-256 of every checkpoint before using it.

## Quick start

```bash
CK=logs/rsl_rl/paper/pouring_grid64/exp9.18-pouring-M6-seed42/2026-09-18_16-22-17/model_600.pt

# pour one material without its description
python script/RL/ppo/play.py --env Pouring-v0 --checkpoint $CK --no_physics_obs all \
  --num_envs 1 --num_episodes 1 --headless \
  --mu 3.13 --rho 1200 --yield-stress 43.3 --flow-index 0.65 --slip-length 0.03

# same material, weak-form cup-wall shear (see Simulator options)
python script/RL/ppo/play.py --env Pouring-v0 --checkpoint $CK --no_physics_obs all \
  --num_envs 1 --num_episodes 1 --headless \
  --mu 3.13 --rho 1200 --yield-stress 43.3 --flow-index 0.65 --slip-length 0.03 --weak-form-wall-force
```

For a video, drop `--headless` and add `--show-robot --video mp4 --video_output pour.mp4` (with
`PYOPENGL_PLATFORM=egl` on a machine without a display).

`--mu` is *K* (Pa·s<sup>n</sup>), `--yield-stress` *τ<sub>y</sub>* (Pa), `--flow-index` *n*, `--rho` (kg/m³) and
`--slip-length` *λ* (m). The training domain is *K* ∈ [10⁻³, 100], *ρ* ∈ [800, 1600], *τ<sub>y</sub>* ∈ [0, 200],
*n* ∈ [0.25, 1.5] and *λ* ∈ [0, 0.1].

## Reproducing the paper

Three levels. Level 1 needs only a CPU and recomputes the numbers from the released simulation outputs. Level 2
reruns the simulations. Level 3 retrains the policies.

### 1. Numbers from the released outputs (CPU, minutes)

```bash
# Fixed-motion (E1, E3, E4) and partner (E2) replays
python script/EXP/exp2.2/replay_pouring/analysis/analyze_E1_E2.py
python script/EXP/exp2.2/replay_pouring/analysis/analyze_E3_E4.py

# Deciding when to calibrate: published ranges of the 36 lookup materials, calibration plans, single-property plans (Fig. 7)
python analysis/deploy_lookup.py
python analysis/deploy_plans_v2.py
python analysis/deploy_property_plans.py
python analysis/report_2_3_numbers.py

# Validation on a real robot: trials, plan decisions and decision rules, then the 2-pp labels and plan outcomes (Table 1)
python analysis/real_results_mstar.py grid128_lambda bracket_lambda_0
python analysis/robot_judgments_2pp.py
```

The outputs, written to `$RHEO_OUT`, equal these files of the data package:

| Output | Data package |
|---|---|
| `E1_E2_results.json`, `E3_E4_results.json` | `03_results_2.1_2.2/replays_fixed_motion_E0_E4/analysis/` |
| `plans.json`, `report_2_3_numbers.json` | `04_maps_2.3/frozen_maps_and_plans/` |
| `judgments/real_results.json`, `judgments/numbers.json`, `judgments/judgments_2pp.csv`, `judgments/summary_2pp.json` | `05_robot_tests/judgments/` |

In `real_results.json` the `label` fields follow an earlier interval rule; the labels and plan outcomes reported in
the paper are those of `judgments_2pp.csv` (tolerant when the mean omission cost is at most 2 pp).

The statistics of *Nonuniform tolerance* and *Interaction-dependent control relevance* (quality, omission cost, Sobol indices, regional summaries) are released in
`03_results_2.1_2.2/*/analysis` and `03_results_2.1_2.2/transport_statistics`. Level 2 regenerates them.

### 2. Simulations (GPU, hours)

Parallel reductions in the fluid solver are not bitwise deterministic on the GPU. Pouring reruns reproduce the
released qualities exactly; transporting reruns agree within the spread of repeated runs (about 0.6 pp).

***Nonuniform tolerance*, pouring.** Five controller pairs on the 1,792-condition Saltelli panel:

```bash
U=outputs/exp2.1/pouring_unified1792_5seed          # linked to the data package by link_data.sh
for s in 42 43 44 45 46; do
  python script/EXP/exp2.1/interaction_process/collect_dynamic_pouring.py \
    --panel $U/material_panel.npz --model-manifest $U/model_seed$s.json \
    --output-dir outputs/rerun/pouring/seed$s --num-envs 256 --seed 42 --no-scenes --snapshot-stride 1000
done
```

With `--limit 8` the run stops after the first eight conditions. They match `analysis/paired_quality.csv` of the
data package.

***Nonuniform tolerance*, transporting.** Route-10 pairs of seeds 42, 43 and 45, then the paired statistics:

```bash
export RUN_DIR=$PWD/outputs/rerun/transport && mkdir -p $RUN_DIR/seed{42,43,45}
cp outputs/exp2.1/transport_route10_seeds42_43_45/{manifest.json,material_panel_reference.npz} $RUN_DIR/
python script/EXP/exp2.1/transport_route10/launch.py     # run_seed.py for each pair, then postprocess.py
```

Seeds 44 and 46 run the same way from `03_results_2.1_2.2/transport_route10_pairs_seeds44_46`.

**Replays.** Pouring (E0 rerun control, E1 nominal motion, E2 partner) and transporting (fidelity,
partner, fixed motions):

```bash
bash script/EXP/exp2.2/replay_pouring/queue_pouring.sh
python script/EXP/exp2.2/replay_route10/make_jobs.py
python script/EXP/exp2.2/replay_route10/run_replay_queue.py
```

***Deciding when to calibrate*, tolerance maps.** The simulated panels are in `04_maps_2.3/simulated_panels/panels`. Transporting
panels use the seed-43 pair, pouring panels the seed-42 pair, both with 256 lanes:

```bash
P=$RHEO_DATA/04_maps_2.3/simulated_panels/panels
python script/EXP/exp2.3/maps_transport/run_transport_panel.py $P/transport_cal_chunk0.npz outputs/rerun/maps/transport_cal_chunk0 42 256
python script/EXP/exp2.1/interaction_process/collect_dynamic_pouring.py --panel $P/pouring_conf_chunk0.npz \
  --model-manifest outputs/exp2.1/pouring_unified1792_5seed/model_seed42.json \
  --output-dir outputs/rerun/maps/pouring_conf_chunk0 --num-envs 256 --seed 42 --no-scenes
```

The map stages (`develop`, `calibrate`, `freeze`, `confirm`) are in `analysis/deploy_maps_v2.py`. They read the
simulated panels from the data package and write to `$RHEO_MAPS`. Each stage refuses to overwrite its own output,
so the frozen predictions are hashed before they are compared with the confirmation simulations:

```bash
export RHEO_MAPS=$PWD/outputs/maps
for stage in develop calibrate freeze confirm; do python analysis/deploy_maps_v2.py $stage --task transporting; done
```

***Validation on a real robot*, slip probe and measured descriptions.** The constant-rate pouring probe on the 1/128-m grid, the fit
of the slip length to the robot readouts, and closed-loop simulations of both policies at the measured description of
each of the 10 tested materials (`source/rheo/calibrated_params.py`):

```bash
python script/EXP/exp2.3/slip_probe/run_probe_grid64.py --grid 128 --j-bounds 0.5 2
python script/EXP/exp2.3/slip_probe/run_likelihood_all.py --grid 128
python script/EXP/exp2.3/slip_probe/export_probe_summary.py --grid 128
python script/EXP/exp2.3/real_mstar/run_mstar_sims.py --tag grid128_lambda             # 16 replicates per material
python script/EXP/exp2.3/real_mstar/run_mstar_sims.py --tag bracket_lambda_0 --slip 0
```

### 3. Training (GPU)

```bash
for s in 42 43 44 45 46; do
  python script/RL/ppo/train.py --env Pouring-v0   --headless --num_envs 128 --seed $s --max_iterations 600
  python script/RL/ppo/train.py --env Pouring-v0   --headless --num_envs 128 --seed $s --max_iterations 600 --no_physics_obs all
  python script/RL/ppo/train.py --env Transport-v0 --headless --num_envs 128 --seed $s --max_iterations 600
  python script/RL/ppo/train.py --env Transport-v0 --headless --num_envs 128 --seed $s --max_iterations 600 --no_physics_obs all
done
```

The paper uses `model_600.pt` of every run. The PPO settings are in `source/rheo_env/*/agents/rsl_rl_ppo_cfg.py`:
clip 0.2, 5 epochs, 4 minibatches, learning rate 3×10⁻⁴, γ = 0.99, λ<sub>GAE</sub> = 0.95, entropy coefficient
5×10⁻⁴, gradient-norm clip 0.5, and 400 steps per environment per update for pouring, 200 for transporting.
Materials are drawn uniformly from the domain at every reset (uniform in log *K*). The training curves of the released
policies are in `02_policies` of the data package.

## Simulator options

| Option | Effect |
|---|---|
| `--no_physics_obs all` | Hides the material description from the policy (the *M6* policies) |
| `--weak-form-wall-force` | Pouring only. Herschel–Bulkley cup-wall shear in weak form: the impulse τ·dx²·N(φ/dx)·dt is spread over grid nodes within 1.5 dx by the quadratic B-spline and divided by the node mass, and subgrid diffusion starts at 1.5 dx. Off by default. The paper's results use the 0.75-dx wall traction, which the default reproduces bit for bit |
| `--slip-length` | Navier wall-slip length *λ* (m); 0 means no slip |

In scripts, the weak form is switched on with `kinematic_boundary_weak_form_wall_force = True` in the `actions`
section of the pouring configuration.

## Citation

```bibtex
@article{zhang2026rheoagent,
  title  = {Robot--material interaction determines which rheological fluids require a material description},
  author = {Zhang, Haixu and Zhang, Bo and Huang, Hongxue and Zhang, Danyang and Lin, Gengbiao and Lai, Wenqiang and
            Zhang, Chi and Liu, Hangxin and Lam, Tin Lun and Huang, Hu and Chen, Xi and Gao, Yuan},
  year   = {2026},
  note   = {Under review}
}
```
