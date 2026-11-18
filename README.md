# Interaction-dependent tolerance to omitting material descriptions

Code for the simulations, policy training, evaluations and analyses of the paper. The data, trained policies and
simulation outputs are archived separately (see the data availability statement of the paper).

## Install

```bash
conda create -n rheo python=3.10 && conda activate rheo
pip install -r requirements.txt
pip install -e .
```

## Layout

| Path | Content |
|---|---|
| `source/rheo` | Batched MPM simulator with the regularized Herschel-Bulkley material and wall slip, robot effectors, sensors |
| `source/rheo_env` | `Pouring-v0` and `Transport-v0` environments (gymnasium) |
| `script/RL/ppo` | Policy training (`train.py`) and closed-loop evaluation (`play.py`) |
| `script/EXP/exp2.1` | Paired evaluation of the five controller pairs on the 1,792 material conditions (pouring: `interaction_process/run_expanded.py`; transporting: `transport_route10/run_seed.py`) |
| `script/EXP/exp2.2` | Fixed-motion and partner replays (`replay_pouring/`, `replay_route10/`) |
| `script/EXP/exp2.3` | Simulated panels of the tolerance maps (`maps_transport/`; pouring via `exp2.1/interaction_process/collect_dynamic_pouring.py --panel`), slip probe (`slip_probe/`), closed-loop simulations at the measured descriptions (`real_mstar/run_mstar_sims.py`) |
| `analysis` | Tolerance maps, published ranges, calibration plans and physical-test judgments of Results 2.3 |

## Examples

```bash
# train a full-description pouring policy (the material-agnostic policy adds --no_physics_obs all)
python script/RL/ppo/train.py --env Pouring-v0 --num_envs 128 --headless --seed 42
# evaluate a trained policy
python script/RL/ppo/play.py --env Pouring-v0 --checkpoint <model_600.pt> --num_envs 1 --num_episodes 1 --headless
# Results 2.3 analysis from the data package
export RHEO_DATA=<data_core folder> RHEO_OUT=outputs
python analysis/deploy_lookup.py && python analysis/deploy_plans_v2.py && python analysis/deploy_property_plans.py
python analysis/real_results_mstar.py grid128_lambda bracket_lambda_0 mayonnaise_grid96
```
