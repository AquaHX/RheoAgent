# RheoAgent

**Robot–material interaction determines which rheological fluids require a material description**

Analysis and verification code accompanying the manuscript. A robot pours and transports non-Newtonian materials.
Two policies with the same sensing are compared: one is given the material description (Herschel–Bulkley consistency
*K*, yield stress *τ<sub>y</sub>*, flow index *n*, density *ρ* and wall-slip length *λ*), the other is not. Which
fluids need the description depends on the robot–material interaction, not on the material alone.

> **Release status (under evaluation / peer review):** While the manuscript is under evaluation and peer review, this
> repository hosts the analysis, tolerance-map fitting, calibration-planning, and robot-judgment scripts needed to
> verify all reported numbers, tables, and figures from the released data package on CPU, together with the measured
> rheological parameters of the tested fluids. The full GPU MPM simulator and RL policy-training codebase will be
> released publicly in this repository upon publication (and can be made available privately to editors and reviewers
> upon request during peer review).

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
published property ranges of 36 everyday materials (boxes, crosses and bars; the 10 tested on the robot are numbered)
fall on either side of the boundaries. The maps turn these ranges into a per-task decision: omit the description,
calibrate, or first measure the properties that decide it (`analysis/`, Results, *Deciding when to calibrate*).

<p align="center"><img src="docs/media/tolerance_map.png" width="860"/></p>

## Contents

| Path | Content |
|---|---|
| `analysis/` | *Validation on a real robot*: robot judgments (Table 1); *Deciding when to calibrate*: tolerance-map fitting & confirmation (`deploy_maps_v2.py`), published ranges, calibration plans (Fig. 7) |
| `script/EXP/exp2.2/replay_pouring/analysis/` | *Nonuniform tolerance* and *Interaction-dependent control relevance*: statistical analysis of fixed-motion (E1, E3, E4) and partner (E2) replays |
| `source/rheo/calibrated_params.py` | Measured Herschel–Bulkley, density, and wall-slip parameters of the 10 fluids tested on the robot |
| `docs/media/` | Robot and simulation clips and the tolerance-map overview figure |
| `link_data.sh` | Links the released data package into the folders read by the replay analysis scripts |

## Install

Python 3.10 on CPU (no GPU required to reproduce the analyses):

```bash
conda create -n rheo-analysis python=3.10 -y && conda activate rheo-analysis
pip install -r requirements.txt
```

## Data

The simulation outputs, rheometry, physical-trial records, frozen maps, and literature lookup are provided in the
data package on Dryad, [doi:10.5061/dryad.15dv41pd1](https://doi.org/10.5061/dryad.15dv41pd1). Unpack `data_core.zip`,
then link it and set the environment variables:

```bash
bash link_data.sh /path/to/data_core
export RHEO_DATA=/path/to/data_core RHEO_OUT=$PWD/outputs/analysis
```

`link_data.sh` only creates symbolic links.

## Reproducing the reported numbers (CPU, minutes)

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

The outputs written to `$RHEO_OUT` match these files of the data package:

| Output | Data package |
|---|---|
| `E1_E2_results.json`, `E3_E4_results.json` | `03_results_2.1_2.2/replays_fixed_motion_E0_E4/analysis/` |
| `plans.json`, `report_2_3_numbers.json` | `04_maps_2.3/frozen_maps_and_plans/` |
| `judgments/real_results.json`, `judgments/numbers.json`, `judgments/judgments_2pp.csv`, `judgments/summary_2pp.json` | `05_robot_tests/judgments/` |

In `real_results.json`, the `label` fields follow an earlier interval rule; the labels and plan outcomes reported in
the paper are those of `judgments_2pp.csv` (tolerant when the mean omission cost is at most 2 pp).

### Rebuilding the tolerance maps from the simulated panels (CPU)

The map stages (`develop`, `calibrate`, `freeze`, `confirm`) in `analysis/deploy_maps_v2.py` read the simulated panels
from `$RHEO_DATA/04_maps_2.3/simulated_panels` and write to `$RHEO_MAPS`. Each stage refuses to overwrite its own
output, so the frozen predictions are hashed before they are compared with the confirmation simulations:

```bash
export RHEO_MAPS=$PWD/outputs/maps
for task in pouring transporting; do
  for stage in develop calibrate freeze confirm; do
    python analysis/deploy_maps_v2.py $stage --task $task
  done
done
```

## Simulation & Training Protocol Summary

For reference during review, the simulation domain and PPO training hyperparameters used to generate the data package are:

- **Material domain** (sampled uniformly at each reset, uniform in log *K*):
  *K* ∈ [10⁻³, 100] Pa·s<sup>n</sup>, *ρ* ∈ [800, 1600] kg/m³, *τ<sub>y</sub>* ∈ [0, 200] Pa,
  *n* ∈ [0.25, 1.5], *λ* ∈ [0, 0.1] m.
- **Policies**: `M0` (full material description) and `M6` (material description omitted), trained across 5 random
  seeds (42–46) for 600 PPO iterations (`model_600.pt`).
- **PPO settings**: clip 0.2, 5 epochs, 4 minibatches, learning rate 3×10⁻⁴, *γ* = 0.99, *λ*<sub>GAE</sub> = 0.95,
  entropy coefficient 5×10⁻⁴, gradient-norm clip 0.5, 128 parallel environments, 400 steps/env/update (pouring) and
  200 steps/env/update (transporting).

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
