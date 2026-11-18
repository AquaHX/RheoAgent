# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Train PPO agent with rsl_rl.

Usage Examples:
    # 1. 从头开始训练 Pouring 环境
    python train.py --env Pouring-v0 --material WATER --num_envs 4 --max_iterations 5000
    
    # 2. 训练 Gather 环境
    python train.py --env Gathering-v0 --num_envs 4 --max_iterations 5000

    # 3. 从之前的 run 恢复训练（仅加载模型权重，新建 run_id，默认行为）
    #    - 新 TensorBoard 日志从 step 0 开始记录
    #    - 训练完整的 max_iterations 步
    python train.py --resume_run_id 2026-01-18_00-01-23 --max_iterations 10000

    # 4. 继续之前的训练（使用同一个 log 目录，TensorBoard 曲线会追加）
    #    - TensorBoard 日志从中断处继续（如 step 2800）
    #    - 只训练剩余的 (max_iterations - 2800) 步
    python train.py --resume_run_id 2026-01-18_00-01-23 --continue_log --max_iterations 10000

    # 5. 从另一个 experiment 加载 run（默认新建当前 experiment 的日志）
    python train.py --experiment_name new_experiment \
        --resume_run_id pouring_WATER/2026-01-18_00-01-23
    
    # 6. 直接指定 checkpoint 文件（仅加载模型，新建 run_id）
    python train.py --checkpoint logs/rsl_rl/pouring_WATER/2026-01-18_00-01-23/model_1000.pt

    # 7. 恢复训练并将动作探索噪声重置为任务配置的 init_noise_std
    python train.py --resume_run_id 2026-01-18_00-01-23 --reset_std_on_resume

    # 8. 恢复训练并将动作探索噪声重置为指定值
    python train.py --resume_run_id 2026-01-18_00-01-23 --init_std 0.8
    
    # 9. 启用 FiLM (Feature-wise Linear Modulation) 融合物理参数
    python train.py --film --sampling_method domain_rand --num_envs 16 --max_iterations 10000
"""

import argparse
import math
import os
import sys
import torch
from datetime import datetime
from pathlib import Path

# Add source to path
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent.parent.parent
if str(_project_root / "source") not in sys.path:
    sys.path.insert(0, str(_project_root / "source"))

import gymnasium as gym

from physics_obs_cli import (
    attach_no_physics_to_args,
    format_no_physics_status,
)

from rheo import init_taichi
from rheo.utils.misc import set_headless_mode, set_random_seed
from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
from rheo_env.pouring.pouring_env_cfg import POURING_MPM_GRID_SIZES
from rheo_env.transport.transport_env_cfg import TRANSPORT_MPM_GRID_SIZES
from rheo_env.utils import get_env_cfgs


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO agent with rsl_rl")
    
    # Environment
    parser.add_argument(
        "--env",
        type=str,
        default="Pouring-v0",
        help="Environment ID (Pouring-v0, Transport-v0, Transport2D-v0, "
             "Gathering-v0, SweepOff-v0)",
    )
    parser.add_argument("--material", type=str, default="WATER", help="Fluid material type")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--decimation", type=int, default=None, help="Control decimation (50=10 Hz, 5=100 Hz)")
    parser.add_argument("--ppo-rollout-steps", type=int, default=None, help="PPO steps per env; defaults to 200*50/decimation")
    parser.add_argument(
        "--mpm-liquid-j-bounds", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
        help="Clamp the liquid volume ratio J to [MIN, MAX] (e.g. 0.5 2) to stop NaN from isolated "
             "yield-stress droplets on fine grids; omitted keeps J free as in the paper runs",
    )
    parser.add_argument(
        "--mpm-damping-rate", type=float, default=None,
        help="Transport FLIP/PIC damping rate in 1/s; omitted keeps task default",
    )
    parser.add_argument(
        "--mpm-particle-redistribution-iterations", type=int, default=None,
        help="Transport geometric correction iterations per outer step (0 disables)",
    )
    parser.add_argument(
        "--mpm-grid-size",
        type=int,
        choices=tuple(sorted(set(POURING_MPM_GRID_SIZES) | set(TRANSPORT_MPM_GRID_SIZES))),
        default=None,
        help="Pouring/Transport/Transport2D MPM resolution; defaults to each task's config",
    )
    
    # Training (其他参数从环境配置读取)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max_iterations", type=int, default=10000, help="Max training iterations")
    
    # Checkpoint & Resume
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--resume_run_id", type=str, default=None, 
                        help="Run source to resume from. Accepts a run ID such as "
                             "'2026-01-18_00-01-23' or an explicit "
                             "'experiment_name/run_id'. Bare run IDs search the current "
                             "experiment first, then all experiments. The latest checkpoint "
                             "in the resolved run is loaded.")
    parser.add_argument("--continue_log", action="store_true",
                        help="If set, continue logging in the same run directory (same TensorBoard log). "
                             "Otherwise (default), create a new run but load the model weights.")
    parser.add_argument(
        "--reset_std_on_resume",
        action="store_true",
        help="After loading a checkpoint, reset the policy action std to init_noise_std. "
             "Use --init_std to override the task's configured value.",
    )
    parser.add_argument(
        "--init_std",
        type=float,
        default=None,
        metavar="STD",
        help="Override policy init_noise_std. When loading a checkpoint, specifying this "
             "value also resets the checkpointed action std.",
    )
    
    # Domain Randomization
    parser.add_argument(
        "--sampling_method",
        type=str,
        default=None,
        choices=["fixed", "domain_rand", "lhs", "sobol", "adaptive_dr"],
        help="Unified physics sampling mode. "
             "fixed=disable DR, domain_rand=uniform DR, lhs=LHS DR, "
             "sobol=Sobol DR, adaptive_dr=Adaptive Domain Randomization.",
    )
    parser.add_argument("--friction", type=float, default=None, metavar="VALUE",
                        help="[Gather/SweepOff] Lock the Coulomb friction coefficient applied in the simulator. "
                             "Only affects sampling/applied value; obs normalization still uses "
                             "the cfg's friction_range, ensuring train/eval consistency.")
    parser.add_argument("--slip-length", type=float, default=None, metavar="METERS",
                        help="[Pouring/Transport/Transport2D] Lock container-wall slip length lambda in meters.")
    parser.add_argument("--physics_pool_size", type=int, default=None, metavar="N",
                        help="Override domain_randomization.physics_pool_size. "
                             "When using --sampling_method adaptive_dr, omitted means pure Adaptive/GMM sampling "
                             "with no shared pool; 0 disables pool, >0 uses a shared pool of N physics sets.")
    parser.add_argument("--pool_refresh", type=int, default=None, metavar="K",
                        help="Override domain_randomization.physics_pool_refresh_rollouts. "
                             "Pool is refreshed every K calls to _randomize_physical_params.")
    parser.add_argument("--exploration_ratio", type=float, default=None, metavar="ALPHA",
                        help="Override AdaptiveSampler.exploration_ratio (default 0.3). "
                             "Higher = more uniform exploration in [dr_range].")
    
    # Observation - Physics Parameter Exclusion
    # nargs='*': 缺省=未传；单独 --no_physics_obs → [] 表示全部不要；可列多个要排除的键
    parser.add_argument(
        "--no_physics_obs",
        nargs="*",
        default=None,
        metavar="KEY",
        help="Control physics block in policy obs. "
             "Omit: all 5 params. Bare --no_physics_obs or 'all': no physics. "
             "Else list param names to EXCLUDE, e.g. --no_physics_obs mu rho yield_stress slip_length "
             f"keeps only flow_index. Keys: rho, mu, yield_stress, flow_index, friction, slip_length.",
    )
    
    # Speed scale
    parser.add_argument("--speed_scale", type=float, default=1.0,
                        help="Multiplier for action_scale_v (1.0=default, 3.0=3x speed)")
    
    # FiLM (Feature-wise Linear Modulation)
    parser.add_argument("--film", action="store_true",
                        help="Use FiLM to fuse physics params with visual features (instead of concat)")
    
    # Other
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        metavar="ID",
        help="Physical GPU index to use for this process (0-7 on the 8-GPU server).",
    )
    parser.add_argument("--headless", action="store_true", help="Headless mode")
    parser.add_argument(
        "--renderer-type", dest="renderer_type", choices=("gl", "blender"), default="gl",
        help="Renderer backend. Ignored when --headless is set (default: gl).",
    )
    parser.add_argument("--video", action="store_true", help="Record videos")
    parser.add_argument("--video_length", type=int, default=200, help="Video length in steps")
    parser.add_argument("--video_interval", type=int, default=2000, help="Video recording interval")
    
    # Logging
    parser.add_argument("--log_dir", type=str, default="logs/rsl_rl", help="Log directory")
    parser.add_argument("--experiment_name", type=str, default=None, help="Experiment name")
    
    return parser.parse_args()


def find_run_dir(log_dir: str, experiment_name: str, run_id: str) -> Path:
    """Resolve a run from the current experiment, an explicit source, or globally."""
    log_root = Path(log_dir)
    source = Path(run_id)

    if source.is_absolute() or len(source.parts) > 2:
        candidate = source if source.is_absolute() else log_root / source
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"Run directory not found: {candidate}")

    if len(source.parts) == 2:
        candidate = log_root / source
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"Run directory not found: {candidate}")

    current_experiment_dir = log_root / experiment_name
    exact_current = current_experiment_dir / run_id
    if exact_current.is_dir():
        return exact_current

    current_matches = _find_run_matches(current_experiment_dir, run_id)
    if len(current_matches) == 1:
        return current_matches[0]
    if len(current_matches) > 1:
        raise FileNotFoundError(_format_ambiguous_run(run_id, current_matches, log_root))

    global_matches = []
    if log_root.is_dir():
        for candidate_experiment in log_root.iterdir():
            if candidate_experiment.is_dir():
                global_matches.extend(_find_run_matches(candidate_experiment, run_id))

    if len(global_matches) == 1:
        return global_matches[0]
    if len(global_matches) > 1:
        raise FileNotFoundError(_format_ambiguous_run(run_id, global_matches, log_root))

    raise FileNotFoundError(
        f"Run '{run_id}' was not found in current experiment '{experiment_name}' "
        f"or under {log_root}"
    )


def _find_run_matches(experiment_dir: Path, run_id: str) -> list[Path]:
    if not experiment_dir.is_dir():
        return []
    return sorted(
        candidate
        for candidate in experiment_dir.glob(f"*{run_id}*")
        if candidate.is_dir()
    )


def _format_ambiguous_run(run_id: str, matches: list[Path], log_root: Path) -> str:
    relative_matches = [str(match.relative_to(log_root)) for match in matches]
    choices = "\n".join(f"  - {match}" for match in relative_matches)
    return (
        f"Ambiguous run_id '{run_id}'. Use 'experiment_name/run_id':\n{choices}"
    )


def find_latest_checkpoint(run_dir: Path) -> tuple[Path, int]:
    """Find the latest checkpoint in a run directory."""
    checkpoints = list(run_dir.glob("model_*.pt"))
    
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {run_dir}")
    
    def get_iteration(ckpt_path: Path) -> int:
        name = ckpt_path.stem
        try:
            return int(name.split("_")[1])
        except (IndexError, ValueError):
            return -1
    
    checkpoints_with_iter = [(ckpt, get_iteration(ckpt)) for ckpt in checkpoints]
    checkpoints_with_iter = [(ckpt, it) for ckpt, it in checkpoints_with_iter if it >= 0]
    
    if not checkpoints_with_iter:
        raise FileNotFoundError(f"No valid checkpoints found in {run_dir}")
    
    checkpoints_with_iter.sort(key=lambda x: x[1], reverse=True)
    return checkpoints_with_iter[0]


def list_available_runs(log_dir: str, experiment_name: str) -> list[tuple[str, bool]]:
    """List available run IDs for an experiment."""
    experiment_dir = Path(log_dir) / experiment_name
    if not experiment_dir.exists():
        return []
    
    runs = []
    for d in experiment_dir.iterdir():
        if d.is_dir():
            has_checkpoints = any(d.glob("model_*.pt"))
            runs.append((d.name, has_checkpoints))
    
    runs.sort(key=lambda x: x[0], reverse=True)
    return runs


def configure_env_cfg(cfg, args, env_info):
    """配置环境参数（domain randomization, physics obs 等）
    
    Args:
        cfg: 环境配置对象
        args: 命令行参数
        env_info: 环境信息 (EnvCfgInfo)
    """
    attach_no_physics_to_args(args)
    damping_rate = getattr(args, "mpm_damping_rate", None)
    redistribution = getattr(args, "mpm_particle_redistribution_iterations", None)
    if damping_rate is not None or redistribution is not None:
        if env_info.internal_name != "transport":
            raise ValueError("MPM damping/redistribution overrides require Transport-v0")
    if damping_rate is not None:
        if not math.isfinite(damping_rate) or damping_rate < 0:
            raise ValueError("--mpm-damping-rate must be finite and non-negative")
        cfg.mpm_flip_pic_damping_rate = damping_rate
        print(f"[MPM] FLIP/PIC damping rate: {damping_rate:g}/s")
    if redistribution is not None:
        if redistribution < 0:
            raise ValueError("--mpm-particle-redistribution-iterations must be non-negative")
        cfg.mpm_particle_redistribution_iterations = redistribution
        print(f"[MPM] Particle redistribution iterations: {redistribution}")
    j_bounds = getattr(args, "mpm_liquid_j_bounds", None)
    if j_bounds is not None:
        j_min, j_max = (float(v) for v in j_bounds)
        if not (0.0 < j_min < 1.0 < j_max and math.isfinite(j_max)):
            raise ValueError("--mpm-liquid-j-bounds must satisfy 0 < MIN < 1 < MAX")
        cfg.mpm_liquid_j_bounds = (j_min, j_max)
        print(f"[MPM] Liquid volume ratio J clamped to [{j_min:g}, {j_max:g}]")
    sampling_method = getattr(args, "sampling_method", None) or "fixed"

    # Domain randomization / unified sampling mode
    if hasattr(cfg, 'domain_randomization'):
        cfg.domain_randomization.sampling_method = sampling_method
        dr_cfg = cfg.domain_randomization
        print(f"\n[Sampling Method] {dr_cfg.sampling_method}")
        print(f"  - rho_range: {dr_cfg.rho_range} kg/m³")
        print(f"  - mu_range: {dr_cfg.mu_range} Pa·s")
        print(f"  - yield_stress_range: {dr_cfg.yield_stress_range} Pa")
        print(f"  - flow_index_range: {dr_cfg.flow_index_range}")
        
        if env_info.wall_parameter_kind == "slip_length":
            print(f"  - slip_length_range: {dr_cfg.slip_length_range} m")
        else:
            print(f"  - friction_range: {dr_cfg.friction_range}")
        print()
    # --friction 锁定环境摩擦：仅影响实际采样/应用值，不修改 obs 归一化用的 range。
    if args.friction is not None and env_info.wall_parameter_kind == "slip_length":
        raise ValueError("Container tasks use --slip-length; --friction is for Coulomb tasks")
    if args.slip_length is not None and env_info.wall_parameter_kind != "slip_length":
        raise ValueError("--slip-length is only valid for Pouring and Transport")
    if (args.slip_length is not None
            and env_info.wall_parameter_kind == "slip_length"
            and hasattr(cfg, 'domain_randomization')):
        dr_cfg = cfg.domain_randomization
        dr_cfg.force_slip_length = float(args.slip_length)
        print(f"[Env Physics] slip length locked -> force_slip_length={args.slip_length} m "
              f"(obs norm stays at {dr_cfg.slip_length_range})")
    elif args.friction is not None and hasattr(cfg, 'domain_randomization'):
        dr_cfg = cfg.domain_randomization
        dr_cfg.force_friction = float(args.friction)
        print(f"[Env Physics] friction locked -> force_friction={args.friction} "
              f"(obs norm range stays at {dr_cfg.friction_range})")

    # Adaptive Domain Randomization
    if (
        hasattr(cfg, 'domain_randomization')
        and getattr(cfg.domain_randomization, 'sampling_method', None) == 'adaptive_dr'
    ):
        dr_cfg = getattr(cfg, 'domain_randomization', None)
        # Default adaptive_dr behavior: pure adaptive/GMM direct sampling, no shared pool.
        if dr_cfg is not None:
            if getattr(args, 'physics_pool_size', None) is not None:
                dr_cfg.physics_pool_size = int(args.physics_pool_size)
            else:
                dr_cfg.physics_pool_size = 0
        if dr_cfg is not None and getattr(args, 'pool_refresh', None) is not None:
            dr_cfg.physics_pool_refresh_rollouts = max(1, int(args.pool_refresh))
        if getattr(args, 'exploration_ratio', None) is not None:
            dr_cfg.exploration_ratio = float(args.exploration_ratio)
        pool_size = int(getattr(dr_cfg, 'physics_pool_size', 0)) if dr_cfg is not None else 0
        pool_refresh = int(getattr(dr_cfg, 'physics_pool_refresh_rollouts', 1)) if dr_cfg is not None else 1
        print(f"[Adaptive Domain Randomization] 已启用 (GMM-based):")
        print(f"  - exploration_ratio: {dr_cfg.exploration_ratio}")
        print(f"  - buffer_size: {dr_cfg.buffer_size}")
        print(f"  - update_interval: {dr_cfg.update_interval}")
        print(f"  - physics_pool_size: {pool_size}"
              f" ({'OFF: pure adaptive/GMM direct sampling' if pool_size == 0 else 'shared pool'})")
        if pool_size > 0:
            print(f"  - physics_pool_refresh_rollouts: {pool_refresh}")
        print()
    
    # Speed scale
    speed_scale = getattr(args, 'speed_scale', 1.0)
    if speed_scale != 1.0 and hasattr(cfg, 'actions'):
        base = cfg.actions.action_scale_v
        cfg.actions.action_scale_v = tuple(v * speed_scale for v in base)
        print(f"\n[Speed Scale] {speed_scale}x → action_scale_v: {cfg.actions.action_scale_v}")
    
    # Physics observation config
    # 物理观测段恒为 5 维：include_physics_params=False 等价于"5 列全部置 0"，
    # exclude_physics_params 列出被屏蔽的参数（在 env 中于归一化后置 0）。
    if hasattr(cfg, 'observations') and hasattr(cfg.observations, 'policy'):
        obs_cfg = cfg.observations.policy
        obs_cfg.include_physics_params = bool(args.npo_include_physics)
        if hasattr(obs_cfg, 'exclude_physics_params'):
            obs_cfg.exclude_physics_params = list(args.npo_exclude)
        print(
            f"\n[Observation] {format_no_physics_status(args.npo_include_physics, args.npo_exclude)}"
            f"  (physics tail always 5-dim; excluded cols → 0 in normalized space)\n"
        )


def configure_agent_cfg(agent_cfg, args):
    """配置 Agent 参数（physics_dim, FiLM 等）
    
    物理观测段已统一固定为 5 维（被排除的参数在归一化空间中置 0），
    因此 policy 的 physics_dim 始终为 5，确保 PhysicsEncoder / Actor / Critic
    的结构与 --no_physics_obs 设置完全解耦，便于 checkpoint 兼容与对比实验。
    
    Args:
        agent_cfg: Agent 配置对象
        args: 命令行参数
    """
    attach_no_physics_to_args(args)
    agent_cfg.policy.physics_dim = 5  # 恒为 5；屏蔽语义由 env 在归一化后置 0 实现
    init_std = getattr(args, "init_std", None)
    if init_std is not None:
        if not torch.isfinite(torch.tensor(init_std)) or init_std <= 0.0:
            raise ValueError("--init_std must be finite and greater than zero")
        agent_cfg.policy.init_noise_std = init_std
        print(f"[Policy Config] init_noise_std={init_std:g}")
    if not args.npo_include_physics:
        masked_desc = "ALL (entire physics block zeroed in obs)"
    elif args.npo_exclude:
        masked_desc = ", ".join(args.npo_exclude)
    else:
        masked_desc = "none"
    print(
        f"[Policy Config] physics_dim=5 (fixed); masked columns: {masked_desc}"
    )
    
    # FiLM mode
    if getattr(args, 'film', False):
        agent_cfg.policy.use_film = True
        print(f"[Policy Config] FiLM fusion enabled")


def should_restore_optimizer(args) -> bool:
    """Restore optimizer state only for a true in-place continuation."""
    return bool(args.continue_log and args.resume_run_id)


def continuation_progress(
    checkpoint_iteration: int,
    max_iterations: int,
) -> tuple[int, int]:
    """Return the next iteration index and updates remaining to the target."""
    next_iteration = checkpoint_iteration + 1
    return next_iteration, max(0, max_iterations - next_iteration)


def create_env(args, env_info):
    """Create training environment using unified config loading."""
    if args.headless and args.video:
        print("[Headless] --headless takes precedence; disabling --video")
        args.video = False
    set_random_seed(args.seed)
    
    if args.headless:
        set_headless_mode(True)
    
    # 根据环境数量动态分配 Taichi 显存
    device_memory_GB = min(20, max(4, 2 + args.num_envs * 0.015))
    init_taichi(num_envs=args.num_envs, device_memory_GB=device_memory_GB)
    
    # 创建环境配置
    cfg_kwargs = {}
    if args.mpm_grid_size is not None:
        grid_sizes_by_env = {
            "pouring": POURING_MPM_GRID_SIZES,
            "transport": TRANSPORT_MPM_GRID_SIZES,
            "transport2d": TRANSPORT_MPM_GRID_SIZES,
        }
        supported_grid_sizes = grid_sizes_by_env.get(env_info.internal_name)
        if supported_grid_sizes is None:
            raise ValueError(
                "--mpm-grid-size is only supported by Pouring-v0, Transport-v0, "
                "or Transport2D-v0"
            )
        if args.mpm_grid_size not in supported_grid_sizes:
            raise ValueError(
                f"--mpm-grid-size={args.mpm_grid_size} is not supported by "
                f"{env_info.gym_id}; choose one of {supported_grid_sizes}"
            )
        cfg_kwargs["mpm_grid_size"] = args.mpm_grid_size
    cfg = env_info.env_cfg_cls(**cfg_kwargs)
    if args.decimation is not None:
        if args.decimation <= 0:
            raise ValueError("--decimation must be positive")
        cfg.decimation = args.decimation
        if env_info.internal_name == "transport":
            cfg.rewards.time_penalty.weight *= args.decimation / 50.0
            print(f"[Control] decimation={cfg.decimation}; time penalty weight={cfg.rewards.time_penalty.weight:g}")
    configure_env_cfg(cfg, args, env_info)
    
    # 构建环境参数
    env_kwargs = {
        "num_envs": args.num_envs,
        "seed": args.seed,
        "device": "cuda",
        "cfg": cfg,
        "renderer_type": None if args.headless else args.renderer_type,
    }
    
    # Fluid environments accept the material as a runtime override.
    if env_info.supports_material_override and args.material:
        env_kwargs["material"] = args.material
    
    # Gather 环境需要 target_particles_path
    if env_info.internal_name == "gather":
        target_path = _project_root / "source" / "rheo_asset" / "targets" / "gather_target.npz"
        if target_path.exists():
            env_kwargs["target_particles_path"] = str(target_path)
            print(f"[{env_info.internal_name}] 加载目标粒子分布: {target_path}")
        else:
            print(f"[Warning] 未找到目标粒子分布文件: {target_path}")
    
    # Render mode
    if args.video:
        render_mode = 'rgb_array'
    elif args.headless:
        render_mode = None
    else:
        render_mode = 'human'
    env_kwargs["render_mode"] = render_mode
    
    env = gym.make(env_info.gym_id, **env_kwargs)
    return env


def main():
    args = parse_args()

    # Select one physical GPU before any environment or Taichi initialization.
    # CUDA remaps the selected physical card to logical cuda:0 inside this process,
    # which matches the existing environment and runner device configuration.
    if args.gpu is not None:
        if args.gpu < 0:
            raise ValueError(f"--gpu must be non-negative, got {args.gpu}")
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[GPU] Using physical GPU {args.gpu} (process-local cuda:0)")
    
    # 从 registry 获取环境配置类（统一接口，不硬编码环境名称）
    env_info = get_env_cfgs(args.env)
    print(f"[Config] Loaded config for: {env_info.gym_id}")
    
    # 确定实验名称
    if args.experiment_name:
        experiment_name = args.experiment_name
    elif env_info.internal_name == "gather":
        experiment_name = "gather"
    else:
        experiment_name = f"{env_info.internal_name}_{args.material}"
    
    # ==================== Resume Logic ====================
    checkpoint_path = args.checkpoint
    resume_iteration = 0
    resume_run_dir = None
    
    if args.resume_run_id:
        try:
            resume_run_dir = find_run_dir(args.log_dir, experiment_name, args.resume_run_id)
            ckpt_path, resume_iteration = find_latest_checkpoint(resume_run_dir)
            checkpoint_path = str(ckpt_path)
            
            print(f"\n{'='*60}")
            print(f"Resume Training from Run: {args.resume_run_id}")
            print(f"{'='*60}")
            print(f"Found checkpoint: {ckpt_path.name}")
            print(f"Source experiment: {resume_run_dir.parent.name}")
            print(f"Source run directory: {resume_run_dir}")
            print(f"Resume from iteration: {resume_iteration}")
            
            if args.continue_log:
                print(f"Mode: Continue in same log directory (TensorBoard will append)")
            else:
                print(f"Mode: New run with loaded weights (default)")
            print(f"{'='*60}\n")
            
        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            print(f"\nAvailable runs for '{experiment_name}':")
            runs = list_available_runs(args.log_dir, experiment_name)
            if runs:
                for run_id, has_ckpt in runs:
                    ckpt_status = "✓ has checkpoints" if has_ckpt else "✗ no checkpoints"
                    print(f"  - {run_id} ({ckpt_status})")
            else:
                print(f"  (none found in {args.log_dir}/{experiment_name}/)")
            sys.exit(1)
    
    # ==================== Print Config ====================
    print(f"\n{'='*60}")
    print(f"RheoAgent PPO Training (rsl_rl)")
    print(f"{'='*60}")
    print(f"Environment: {env_info.gym_id}")
    if env_info.supports_material_override:
        print(f"Material: {args.material}")
    effective_sampling_method = getattr(args, "sampling_method", None) or "fixed"
    print(f"Sampling method: {effective_sampling_method}")
    print(f"Domain Randomization: {'启用' if effective_sampling_method != 'fixed' else '关闭'}")
    print(f"Adaptive DR (GMM): {'启用' if effective_sampling_method == 'adaptive_dr' else '关闭'}")
    print(f"Num envs: {args.num_envs}")
    print(f"Max iterations: {args.max_iterations}")
    if args.slip_length is not None:
        print(f"Slip length lambda (env): {args.slip_length} m")
    if args.friction is not None:
        print(f"Friction (env): {args.friction}")
    attach_no_physics_to_args(args)
    print(f"Speed scale: {getattr(args, 'speed_scale', 1.0)}x")
    print(f"Physics obs: {format_no_physics_status(args.npo_include_physics, args.npo_exclude)}")
    print(f"FiLM fusion: {'启用' if getattr(args, 'film', False) else '关闭 (Concat)'}")
    if checkpoint_path:
        print(f"Resume from checkpoint: {checkpoint_path}")
        print(f"Resume iteration: {resume_iteration}")
        if args.reset_std_on_resume or args.init_std is not None:
            reset_std = args.init_std
            print(
                "Reset checkpoint action std: enabled"
                + (f" ({reset_std:g})" if reset_std is not None else " (task init_noise_std)")
            )
    print(f"{'='*60}\n")
    
    # Create environment
    print("Creating environment...")
    env = create_env(args, env_info)
    
    # Container tasks build their target observation internally.
    unwrapped = env.unwrapped if hasattr(env, 'unwrapped') else env
    if (not env_info.internal_target_observation
            and hasattr(unwrapped, 'target_particles') and unwrapped.target_particles is None):
        print(f"\nWarning: Target particles not loaded!")
        gen = {"gather": "generate_gather_target.py", "sweepoff": "generate_sweepoff_target.py"}.get(
            env_info.internal_name, "generate_pour_target.py")
        print(f"Run: python script/{gen} --material {args.material}\n")
    
    # Video recording
    if args.video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_exp_name = f"{env_info.internal_name}_{args.material}_{timestamp}"
        video_log_dir = Path(args.log_dir) / video_exp_name
        
        video_kwargs = {
            "video_folder": str(video_log_dir / "videos" / "train"),
            "step_trigger": lambda step: step % args.video_interval == 0,
            "video_length": args.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    
    # Wrap environment for rsl_rl
    print("Wrapping environment for rsl_rl...")
    env = RslRlVecEnvWrapper(env)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 从环境包获取 Agent 配置（不硬编码配置类）
    agent_cfg = env_info.agent_cfg_cls(
        seed=args.seed,
        device=str(device),
        max_iterations=args.max_iterations,
        experiment_name=experiment_name,
    )
    if args.ppo_rollout_steps is not None:
        agent_cfg.num_steps_per_env = args.ppo_rollout_steps
    elif args.decimation is not None:
        agent_cfg.num_steps_per_env = max(1, round(agent_cfg.num_steps_per_env * 50 / args.decimation))
    configure_agent_cfg(agent_cfg, args)
    
    # ==================== Setup Log Directory ====================
    if args.continue_log and resume_run_dir is not None:
        log_dir = str(resume_run_dir)
        print(f"[Continue Mode] Using existing log directory: {log_dir}")
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_root = os.path.join(os.path.abspath(args.log_dir), experiment_name)
        log_dir = os.path.join(log_root, timestamp)
        print(f"[New Run] Log directory: {log_dir}")
    
    # Build train config with model class from environment package
    train_cfg = agent_cfg.to_dict()
    train_cfg["policy"]["class_name"] = env_info.model_cls
    
    # Create runner
    from rheo.agents.on_policy_runner import RheoOnPolicyRunner

    runner = RheoOnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=log_dir,
        device=str(device),
    )
    
    # 设置日志目录到环境（用于保存热力图等）
    if hasattr(unwrapped, 'set_log_dir'):
        unwrapped.set_log_dir(log_dir)

    # 告知环境 PPO 的 rollout 长度（用于物性池按 rollout 周期刷新）
    if hasattr(unwrapped, 'set_rollout_length'):
        unwrapped.set_rollout_length(getattr(agent_cfg, 'num_steps_per_env', 24))

    # 传递 TensorBoard writer 给环境（用于记录 physics pool 分布）
    if hasattr(unwrapped, 'set_tb_writer') and hasattr(runner, 'writer'):
        unwrapped.set_tb_writer(runner.writer)

    # Load checkpoint if provided
    if checkpoint_path:
        print(f"Loading checkpoint: {checkpoint_path}")
        restore_optimizer = should_restore_optimizer(args)
        runner.load(
            checkpoint_path,
            load_optimizer=restore_optimizer,
            restore_env_state=restore_optimizer,
        )
        if args.reset_std_on_resume or args.init_std is not None:
            reset_std = agent_cfg.policy.init_noise_std
            runner.reset_policy_noise_std(reset_std)
            print(f"Policy action std: reset to {reset_std:g}")
        print(
            "Optimizer state: "
            + ("restored" if restore_optimizer else "reset for new run")
        )
        
        loaded_iteration = getattr(runner, 'current_learning_iteration', 0)
        
        if args.continue_log and resume_run_dir is not None:
            next_iteration, _ = continuation_progress(
                resume_iteration,
                args.max_iterations,
            )
            runner.current_learning_iteration = next_iteration
            print(f"[Continue Mode] Next iteration: {next_iteration}")
        else:
            runner.current_learning_iteration = 0
            if loaded_iteration > 0:
                print(f"[New Run Mode] Reset iteration counter to 0 (model weights from checkpoint at iter {loaded_iteration})")
            else:
                print(f"[New Run Mode] Starting from iteration 0")
    
    # ==================== Calculate Learning Iterations ====================
    if args.continue_log and resume_run_dir is not None:
        next_iteration, remaining_iterations = continuation_progress(
            resume_iteration,
            args.max_iterations,
        )
        if remaining_iterations == 0:
            print(f"\n[WARNING] Already reached max_iterations ({args.max_iterations}). "
                  f"Increase --max_iterations to continue training.")
            env.close()
            return
        print(f"[Continue Mode] Remaining iterations: {remaining_iterations} "
              f"(next: {next_iteration}, target: {args.max_iterations})")
        num_learning_iterations = remaining_iterations
    else:
        num_learning_iterations = args.max_iterations
        if checkpoint_path:
            print(f"[New Run Mode] Training {num_learning_iterations} iterations from step 0")
    
    # Start training
    print(f"\n{'='*60}")
    print(f"Starting training...")
    if checkpoint_path:
        print(f"Loaded weights from: {Path(checkpoint_path).name}")
    print(f"{'='*60}\n")
    
    runner.learn(num_learning_iterations=num_learning_iterations, init_at_random_ep_len=False)
    
    # Done
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Log directory: {log_dir}")
    print(f"{'='*60}\n")
    
    env.close()


if __name__ == "__main__":
    main()
