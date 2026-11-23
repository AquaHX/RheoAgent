# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained PPO agent with rsl_rl.

Usage:
    # 基本播放
    python play.py --checkpoint logs/.../model_1000.pt --material HONEY
    
    # 录制 MP4（默认 30fps, 1x 速度）
    python play.py --checkpoint logs/.../model_1000.pt --video
    
    # 录制 GIF
    python play.py --checkpoint logs/.../model_1000.pt --video gif
    
    # 录制 2 倍速 MP4
    python play.py --checkpoint logs/.../model_1000.pt --video --speed 2.0
    
    # 录制 60fps 慢动作
    python play.py --checkpoint logs/.../model_1000.pt --video --video_fps 60 --speed 0.5
    
    # Domain randomization + 录制
    python play.py --checkpoint logs/.../model_1000.pt --sampling_method domain_rand --video
    
    # Blind 模式
    python play.py --checkpoint logs/.../model_1000.pt --material WATER --blind HONEY
    
    # FiLM 模型
    python play.py --checkpoint logs/.../model_1000.pt --film --sampling_method domain_rand
"""

import argparse
import math
import csv
import os
import sys
import time
import torch
import numpy as np
from pathlib import Path
from datetime import datetime

# Add source to path
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent.parent.parent
if str(_project_root / "source") not in sys.path:
    sys.path.insert(0, str(_project_root / "source"))

import gymnasium as gym

from physics_obs_cli import (
    attach_no_physics_to_args,
    format_no_physics_status,
    zero_excluded_in_full5,
    friction_column_in_full5,
)

from rheo import init_taichi
from rheo.utils.misc import set_random_seed, set_headless_mode
from rheo.utils.physics_normalization import (
    get_friction_range,
    get_physics_midpoints,
    normalize_physics_numpy,
)
from rheo.macros import MU, RHO, YIELD_STRESS, FLOW_INDEX
from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
from rheo_env.transport.route_sampling import centered_route_x_pairs
from rheo_env.transport.transport_env_cfg import TRANSPORT_MPM_GRID_SIZES
from rheo_env.utils import get_env_cfgs
from rheo_env.pouring.mdp.rewards import compute_target_particle_ratio


# Positions are in simulation coordinates; the renderer adds scene_translation.
POURING_CAMERA_POS = (0.4611815693186944, 0.24, -1.0651844854358763)
POURING_CAMERA_LOOKAT = (0.4690002723339675, 0.2963479643045117, 0.4985430864253315)
POURING_CAMERA_FOV_DEG = 28.0


def _quat_mul_np(q, r):
    """Multiply two quaternions stored in wxyz order."""
    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    return np.array([
        q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3],
        q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2],
        q[0] * r[2] - q[1] * r[3] + q[2] * r[0] + q[3] * r[1],
        q[0] * r[3] + q[1] * r[2] - q[2] * r[1] + q[3] * r[0],
    ], dtype=np.float64)


def _quat_inv_np(q):
    """Invert a quaternion stored in wxyz order."""
    q = np.asarray(q, dtype=np.float64)
    denom = float(np.dot(q, q))
    if denom <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64) / denom


def signed_rotation_about_axis_degrees(initial_quat, final_quat, axis_index):
    """Return signed world-axis rotation from initial to final orientation."""
    if axis_index not in (0, 1, 2):
        raise ValueError(f"axis_index must be 0, 1, or 2, got {axis_index}")
    relative = _quat_mul_np(final_quat, _quat_inv_np(initial_quat))
    relative /= max(float(np.linalg.norm(relative)), 1e-12)
    angle = 2.0 * np.arctan2(relative[axis_index + 1], relative[0])
    return float((np.degrees(angle) + 180.0) % 360.0 - 180.0)


def parse_args():
    parser = argparse.ArgumentParser(description="Play trained PPO agent")
    
    # Environment
    parser.add_argument("--env", type=str, default="Pouring-v0", help="Environment ID (Pouring-v0, Gathering-v0)")
    parser.add_argument("--material", type=str, default="WATER", help="Material type (for Pouring)")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments")
    parser.add_argument(
        "--mpm-liquid-j-bounds", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
        help="Clamp the liquid volume ratio J to [MIN, MAX] (e.g. 0.5 2) to stop NaN from isolated "
             "yield-stress droplets on fine grids; omitted keeps J free as in the paper runs",
    )
    parser.add_argument(
        "--weak-form-wall-force", action="store_true",
        help="Pouring: use the weak-form HB cup-wall shear (impulse spread by the quadratic B-spline "
             "over 1.5dx and divided by node mass); omitted keeps the paper's 0.75dx wall traction",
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
        choices=TRANSPORT_MPM_GRID_SIZES,
        default=None,
        help="Transport/Transport2D MPM resolution; must match the evaluated setup",
    )
    parser.add_argument("--control-hz", type=float, default=None,
                        help="Override policy control frequency in Hz")
    parser.add_argument(
        "--initial_npz",
        type=str,
        default=None,
        help="Override initial particle distribution npz for bodies[0] only; target distribution unchanged",
    )
    parser.add_argument(
        "--fixed-route-distance",
        "--fixed_route_distance",
        dest="fixed_route_distance",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "[Transport/Transport2D] Fix a left-to-right route of this length. "
            "The endpoints are aligned with a table edge and symmetric about "
            "the table center."
        ),
    )
    
    # Checkpoint
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    
    # Observation - Physics Parameter Exclusion（与 train.py 一致）
    parser.add_argument(
        "--no_physics_obs",
        nargs="*",
        default=None,
        metavar="KEY",
        help="同 train.py：可列多个要排除的物参键；裸 --no_physics_obs 或 all=不要物参块",
    )
    
    # Speed scale
    parser.add_argument("--speed_scale", type=float, default=1.0,
                        help="Multiplier for action_scale_v (all 6 dims: linear + angular). "
                             "Must match train.py, which scales every component, so the "
                             "policy's action mapping is identical at eval time.")
    
    # FiLM (Feature-wise Linear Modulation)
    parser.add_argument("--film", action="store_true",
                        help="Model was trained with FiLM fusion (must match training config)")
    
    # Play settings
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to play")
    parser.add_argument("--real_time", action="store_true", help="Run in real-time")
    parser.add_argument("--stochastic_eval", action="store_true",
                        help="Use stochastic training-style policy.act() instead of deterministic act_inference().")
    parser.add_argument(
        "--record_actions",
        nargs="?",
        const="auto",
        default=None,
        metavar="CSV",
        help=(
            "Record final scaled actions after env boundary clipping and action_scale_v. "
            "Use bare --record_actions for an auto CSV path next to the checkpoint, "
            "or pass a CSV path explicitly."
        ),
    )
    parser.add_argument(
        "--plot_trajectory",
        nargs="?",
        const="auto",
        default=None,
        metavar="PNG",
        help=(
            "[Pouring only] Plot the cup rotation-center trajectory in a 2D motion plane. "
            "Use bare --plot_trajectory for an auto PNG path next to the checkpoint, "
            "or pass a PNG path explicitly."
        ),
    )
    parser.add_argument(
        "--trajectory_plane",
        type=str,
        default="xy",
        choices=["xy", "xz", "yz"],
        help="Plane used by --plot_trajectory. Default xy matches the current pouring setup.",
    )
    parser.add_argument(
        "--trajectory_env",
        type=int,
        default=0,
        help="Environment id to plot for --plot_trajectory.",
    )
    parser.add_argument(
        "--print_final_pose",
        action="store_true",
        help=(
            "Print each completed episode's terminal cup position and signed rotation "
            "about the enabled angular action axis, relative to its initial orientation."
        ),
    )
    parser.add_argument(
        "--ablate_agent_pos_x",
        "--ablate-agent-pos-x",
        dest="ablate_agent_pos_x",
        action="store_true",
        help=(
            "Ablate only the actor's normalized agent-position x observation by setting "
            "it to 0 (world x=0.5); the simulated agent position is unchanged."
        ),
    )
    parser.add_argument("--headless", action="store_true",
                        help="Run in headless mode (no rendering, for server environments)")
    parser.add_argument(
        "--renderer-type", dest="renderer_type", choices=("gl", "blender"), default="gl",
        help="Renderer backend. Ignored when --headless is set (default: gl).",
    )
    
    # Domain Randomization
    parser.add_argument("--sampling_method", default="fixed",
                        choices=["fixed", "domain_rand", "lhs", "sobol", "adaptive_dr"])
    
    # Physics parameter override
    parser.add_argument("--friction", type=float, default=None, metavar="VALUE",
                        help="[Gather/SweepOff] Lock Coulomb friction in the simulator. "
                             "Only affects sampling/applied value; obs normalization still uses "
                             "the cfg's friction_range (the range used at training time).")
    parser.add_argument("--slip-length", "--slip_length", dest="slip_length", type=float,
                        default=None, metavar="METERS",
                        help="[Pouring/Transport] Lock the container-wall Navier slip length b in meters. "
                             "Observation normalization keeps the configured training range.")
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--yield-stress", dest="yield_stress", type=float, default=None)
    parser.add_argument("--flow-index", dest="flow_index", type=float, default=None)

    # Initial position override (Pouring only): 固定 agent 杯子 / target 玻璃杯的初始位置
    parser.add_argument("--agent_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="[Pouring] Fix the agent cup initial position (x y z). "
                             "Overrides agent position randomization.")
    parser.add_argument("--target_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="[Pouring] Fix the target glass initial position (x y z). "
                             "Overrides target position randomization.")
    
    # Physics observation ablation (for mismatch analysis)
    parser.add_argument("--blind", type=str, default=None, metavar="MATERIAL",
                        help="Blind mode: feed specified material's physics params to observation (deceive the network)")
    parser.add_argument("--blind_friction", type=float, default=None, metavar="VALUE",
                        help="[Gather/SweepOff] Override Coulomb friction seen by the policy")
    parser.add_argument("--blind-slip-length", "--blind_slip_length",
                        dest="blind_slip_length", type=float,
                        default=None, metavar="METERS",
                        help="[Pouring] Override the slip-length value seen by the policy")
    
    # Video recording
    parser.add_argument(
        "--follow-camera",
        action="store_true",
        help="[Transport] Follow the bowl with an elevated front camera looking into it.",
    )
    parser.add_argument(
        "--render-particle",
        action="store_true",
        help="Render MPM particles as spheres instead of the continuous liquid surface.",
    )
    parser.add_argument(
        "--show-robot",
        action="store_true",
        help="Overlay the kinematic UR7e model on Pouring or Transport (GL renderer).",
    )
    parser.add_argument("--video", type=str, nargs="?", const="mp4", default=None,
                        choices=["mp4", "gif"],
                        help="Record video (default: mp4)")
    parser.add_argument("--render-resolution", dest="render_resolution", type=int, nargs=2, default=None, metavar=("W", "H"),
                        help="GL render / video resolution (default: task RendererCfg, 960x540)")
    parser.add_argument("--keep-effector-motion-on-reset", dest="keep_effector_motion_on_reset", action="store_true",
                        help="Old behaviour: carry the effector velocity and latest_pos over into a new episode "
                             "(default: zero them at reset, as the paper collectors do)")
    parser.add_argument("--cup-opacity", dest="cup_opacity", type=float, default=None,
                        help="Render the containers with this opacity (0-1) so the liquid inside shows through (render only). Pouring: pouring cup and receiver. Transport: the bowl, also recoloured white like the pouring cup.")
    parser.add_argument("--fluid-color", dest="fluid_color", nargs="+", default=None, metavar="HEX [ALPHA]",
                        help="Render the liquid in this colour, e.g. '#3489a0 0.6' (render only; ALPHA as in macros.COLOR, default 0.6)")
    parser.add_argument("--camera-pos", dest="camera_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Override the GL camera position (m, render only)")
    parser.add_argument("--camera-lookat", dest="camera_lookat", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Override the GL camera look-at point (m, render only)")
    parser.add_argument("--camera-fov", dest="camera_fov", type=float, default=None,
                        help="Override the GL camera vertical field of view (deg, render only)")
    parser.add_argument("--hide-region", dest="hide_region", action="store_true",
                        help="Do not draw the target-region mesh (render only; region detection is unchanged)")
    parser.add_argument("--video_fps", type=int, default=30,
                        help="Video frame rate (default: 30)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Video speed multiplier: 2.0=2x fast, 0.5=slow-mo (default: 1.0)")
    parser.add_argument(
        "--video_output",
        type=str,
        default=None,
        metavar="PATH",
        help="Write the recorded video to this exact path instead of checkpoint/GIF.",
    )
    
    return parser.parse_args()


def resolve_wall_parameter_args(args, env_info):
    """Resolve task-specific CLI names onto the shared fifth physics slot."""
    uses_slip_length = env_info.wall_parameter_kind == "slip_length"
    if uses_slip_length:
        if args.friction is not None:
            raise ValueError(
                "This task uses wall slip length b; replace --friction with --slip-length"
            )
        if args.blind_friction is not None:
            raise ValueError(
                "This task uses wall slip length b; replace --blind_friction with "
                "--blind-slip-length"
            )
        args.wall_parameter_value = args.slip_length
        args.blind_wall_parameter_value = args.blind_slip_length
        args.wall_parameter_label = "Wall slip length b"
        args.wall_parameter_short_label = "b"
        args.wall_parameter_key = "slip_length"
        args.wall_parameter_unit = " m"
    else:
        if args.slip_length is not None:
            raise ValueError("--slip-length is only valid for Pouring and Transport")
        if args.blind_slip_length is not None:
            raise ValueError("--blind-slip-length is only valid for Pouring and Transport")
        args.wall_parameter_value = args.friction
        args.blind_wall_parameter_value = args.blind_friction
        args.wall_parameter_label = "Coulomb friction"
        args.wall_parameter_short_label = "Fr"
        args.wall_parameter_key = "friction"
        args.wall_parameter_unit = ""


def format_task_physics_obs_status(args, env_info) -> str:
    status = format_no_physics_status(args.npo_include_physics, args.npo_exclude)
    if env_info.wall_parameter_kind == "slip_length":
        status = status.replace("wall_parameter", "slip_length").replace(
            "friction", "slip_length"
        )
    return status


def get_nominal_physics_tensor(device: torch.device, num_envs: int, cfg=None) -> torch.Tensor:
    """Get the current DR midpoint in normalized physics space."""
    midpoint = get_physics_midpoints(cfg)
    normalized = normalize_physics_numpy(midpoint, cfg=cfg)
    nominal_tensor = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    return nominal_tensor.unsqueeze(0).expand(num_envs, -1)


def get_material_physics_tensor(material_name: str, device: torch.device, num_envs: int, cfg=None) -> torch.Tensor:
    """Get normalized physics parameters tensor for a specific material."""
    import rheo.macros as macros
    
    material_id = getattr(macros, material_name.upper(), None)
    if material_id is None:
        print(f"[Warning] Unknown material: {material_name}, using WATER")
        material_id = macros.WATER
    
    rho = RHO.get(material_id, 1000.0)
    mu = MU.get(material_id, 0.001)
    yield_stress = YIELD_STRESS.get(material_id, 0.0)
    flow_index = FLOW_INDEX.get(material_id, 1.0)
    midpoint = get_physics_midpoints(cfg)
    wall_value = float(midpoint[4])
    normalized = normalize_physics_numpy(
        [rho, mu, yield_stress, flow_index, wall_value],
        cfg=cfg,
    )
    
    is_slip_model = getattr(
        getattr(cfg, "actions", None),
        "kinematic_boundary_friction_model",
        "",
    ) in ("navier", "hb_wall_traction")
    wall_label = "wall_slip_length" if is_slip_model else "friction"
    unit = " m" if is_slip_model else ""
    print(f"   Material {material_name}: rho={rho:.1f}, mu={mu:.4f}, "
          f"yield_stress={yield_stress:.1f}, flow_index={flow_index:.2f}, "
          f"{wall_label}={wall_value:.6g}{unit} "
          f"(range={get_friction_range(cfg)}{unit})")
    print(f"   Normalized: [{', '.join(f'{value:.3f}' for value in normalized)}]")
    
    physics_tensor = torch.tensor(
        normalized,
        dtype=torch.float32, device=device
    )
    return physics_tensor.unsqueeze(0).expand(num_envs, -1)


def save_video(frames, filepath, fps, fmt):
    """保存视频/GIF"""
    if not frames:
        print("[Video] 没有帧可保存")
        return
    
    try:
        import imageio
        
        if fmt == 'gif':
            duration_ms = 1000.0 / fps
            imageio.mimsave(filepath, frames, duration=duration_ms, loop=0)
        else:
            writer = imageio.get_writer(filepath, fps=fps, codec='libx264',
                                        pixelformat='yuv420p', quality=8)
            for frame in frames:
                writer.append_data(frame)
            writer.close()
        
        duration = len(frames) / fps
        print(f"\n[Video] 已保存: {filepath}")
        print(f"        帧数: {len(frames)}, FPS: {fps}, 时长: {duration:.1f}s")
        
    except ImportError:
        print("[Video] 需要安装 imageio: pip install imageio imageio-ffmpeg")
    except Exception as e:
        print(f"[Video] 保存失败: {e}")


def resolve_action_log_path(args, env_info) -> Path | None:
    if args.record_actions is None:
        return None

    if args.record_actions != "auto":
        path = Path(args.record_actions).expanduser()
        if path.suffix.lower() != ".csv":
            path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = path / f"actions_{timestamp}.csv"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    checkpoint_dir = Path(args.checkpoint).expanduser().resolve().parent
    action_dir = checkpoint_dir / "actions"
    action_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name = env_info.internal_name
    material = args.material.upper() if args.material else "material"
    return action_dir / f"{env_name}_{material}_{timestamp}_actions.csv"


def capture_applied_action_for_log(unwrapped, actions) -> torch.Tensor:
    """Resolve the action exactly as the environment will before auto-reset."""
    if isinstance(actions, torch.Tensor):
        action_tensor = actions.to(dtype=torch.float32, device=unwrapped.device)
    else:
        action_tensor = torch.as_tensor(
            actions, dtype=torch.float32, device=unwrapped.device
        )
    if action_tensor.dim() == 1:
        action_tensor = action_tensor.unsqueeze(0)
    action_tensor, _ = unwrapped._prepare_action(action_tensor)
    action_tensor = unwrapped._clip_action_at_boundary(action_tensor)
    return action_tensor.detach().clone()


def resolve_trajectory_plot_path(args, env_info) -> Path | None:
    if args.plot_trajectory is None:
        return None

    if args.plot_trajectory != "auto":
        path = Path(args.plot_trajectory).expanduser()
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".pdf"):
            path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = path / f"trajectory_{timestamp}.png"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    checkpoint_dir = Path(args.checkpoint).expanduser().resolve().parent
    traj_dir = checkpoint_dir / "trajectory"
    traj_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name = env_info.internal_name
    material = args.material.upper() if args.material else "material"
    return traj_dir / f"{env_name}_{material}_{timestamp}_trajectory.png"


def configure_env_cfg(cfg, args, env_info):
    """配置环境参数（domain randomization, physics obs 等）"""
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
    if getattr(args, "weak_form_wall_force", False):
        if env_info.internal_name != "pouring":
            raise ValueError("--weak-form-wall-force requires Pouring-v0")
        cfg.actions.kinematic_boundary_weak_form_wall_force = True
        print("[MPM] Weak-form HB wall shear enabled (B-spline band 1.5dx)")
    j_bounds = getattr(args, "mpm_liquid_j_bounds", None)
    if j_bounds is not None:
        j_min, j_max = (float(v) for v in j_bounds)
        if not (0.0 < j_min < 1.0 < j_max and math.isfinite(j_max)):
            raise ValueError("--mpm-liquid-j-bounds must satisfy 0 < MIN < 1 < MAX")
        cfg.mpm_liquid_j_bounds = (j_min, j_max)
        print(f"[MPM] Liquid volume ratio J clamped to [{j_min:g}, {j_max:g}]")
    renderer = getattr(getattr(cfg, "scene", None), "renderer", None)
    if renderer is not None and hasattr(renderer, "render_particle"):
        renderer.render_particle = bool(getattr(args, "render_particle", False))
        mode = "particle" if renderer.render_particle else "continuous surface"
        print(f"[Render] {mode} mode enabled")
    if renderer is not None and env_info.internal_name == "transport" and getattr(args, "follow_camera", False):
        # Offset from the bowl: 0.30 m up, 0.36 m in front (about 40 deg down).
        lookat = tuple(float(v) for v in cfg.actions.init_pos)
        renderer.camera_lookat = lookat
        renderer.camera_pos = (lookat[0], lookat[1] + 0.30, lookat[2] - 0.36)
        renderer.fov = 40.0
        renderer.camera_follow_agent = True
        print(f"[Render] Transport follow camera: offset (0, 0.30, -0.36) m, fov {renderer.fov:.0f} deg")
    if renderer is not None and env_info.internal_name == "pouring":
        renderer.camera_pos = POURING_CAMERA_POS
        renderer.camera_lookat = POURING_CAMERA_LOOKAT
        renderer.fov = POURING_CAMERA_FOV_DEG
        print(
            "[Camera] Pouring initial view: "
            f"pos={renderer.camera_pos}, lookat={renderer.camera_lookat}, "
            f"fov={renderer.fov:.1f} deg"
        )
    if renderer is not None and getattr(args, "camera_pos", None) is not None:
        renderer.camera_pos = tuple(args.camera_pos)
        renderer.camera_follow_agent = False
    if renderer is not None and getattr(args, "camera_lookat", None) is not None:
        renderer.camera_lookat = tuple(args.camera_lookat)
    if renderer is not None and getattr(args, "camera_fov", None) is not None:
        renderer.fov = float(args.camera_fov)
    if renderer is not None and any(getattr(args, k, None) is not None for k in ("camera_pos", "camera_lookat", "camera_fov")):
        print(f"[Camera] override pos={renderer.camera_pos}, lookat={renderer.camera_lookat}, fov={renderer.fov}")
    if renderer is not None and env_info.internal_name in {"pouring", "transport"}:
        renderer.robot_visualization.enable = bool(args.show_robot)
        if args.show_robot:
            print(f"[Render] UR7e overlay enabled for {env_info.internal_name}")

    if hasattr(cfg, 'domain_randomization'):
        cfg.domain_randomization.sampling_method = args.sampling_method
        dr = cfg.domain_randomization
        overrides = (("rho_range", getattr(args, "rho", None)), ("mu_range", getattr(args, "mu", None)), ("yield_stress_range", getattr(args, "yield_stress", None)), ("flow_index_range", getattr(args, "flow_index", None)))
        if args.sampling_method == "fixed":
            # 'fixed' 采样忽略范围、使用 --material 宏的物性；范围同时是物参观测的归一化基准，不能收窄。
            # 指定值在 env 建好后与每次 reset 后直接写入模拟器（apply_fixed_physics），与正式采集器一致。
            args.fixed_physics = {name[:-6]: float(value) for name, value in overrides if value is not None}
        else:
            for name, value in overrides:
                if value is not None:
                    setattr(dr, name, (float(value), float(value)))
        if args.sampling_method != "fixed":
            print(f"[Domain Rand] ρ: {dr.rho_range}, μ: {dr.mu_range}")
            if env_info.wall_parameter_kind == "slip_length":
                print(f"[Domain Rand] slip_length_range: {dr.slip_length_range} m")
            else:
                print(f"[Domain Rand] friction_range: {dr.friction_range}")

    # The shared fifth observation slot is task-adapted: slip length for Pouring,
    # Coulomb friction elsewhere. Its configured range remains the normalization basis.
    if args.wall_parameter_value is not None and hasattr(cfg, 'domain_randomization'):
        dr = cfg.domain_randomization
        if env_info.wall_parameter_kind == "slip_length":
            dr.force_slip_length = float(args.wall_parameter_value)
            range_name = "slip_length_range"
        else:
            dr.force_friction = float(args.wall_parameter_value)
            range_name = "friction_range"
        range_value = getattr(dr, range_name)
        print(
            f"[Env Physics] {args.wall_parameter_label} locked -> "
            f"{args.wall_parameter_value}{args.wall_parameter_unit} "
            f"(obs norm range stays at {range_name}={range_value})"
        )
    
    # Speed scale —— 缩放全部分量（线速度 + 角速度），与 train.py 保持一致。
    # 训练时 train.py 对 action_scale_v 全 6 维统一乘 speed_scale，故 eval 必须同样处理，
    # 否则角速度 ω_y 的动作映射会与训练不符（策略转向能力被打折）。
    speed_scale = getattr(args, 'speed_scale', 1.0)
    if speed_scale != 1.0 and hasattr(cfg, 'actions'):
        base = cfg.actions.action_scale_v
        cfg.actions.action_scale_v = tuple(v * speed_scale for v in base)
        print(f"[Speed Scale] {speed_scale}x → action_scale_v: {cfg.actions.action_scale_v}")
    
    attach_no_physics_to_args(args)
    # Physics observation config
    # 物理观测段恒为 5 维：include_physics_params=False 等价于"5 列全部置 0"，
    # exclude_physics_params 列出被屏蔽的参数（env 在归一化后置 0）。
    if hasattr(cfg, 'observations') and hasattr(cfg.observations, 'policy'):
        obs_cfg = cfg.observations.policy
        obs_cfg.include_physics_params = bool(args.npo_include_physics)
        if hasattr(obs_cfg, 'exclude_physics_params'):
            obs_cfg.exclude_physics_params = list(args.npo_exclude)
        print(
            f"[Observation] {format_task_physics_obs_status(args, env_info)}"
            f"  (physics tail always 5-dim; excluded cols → 0 in normalized space)"
        )


def apply_material_override(cfg, material_name: str):
    """覆盖配置中的所有 body.material（字符串）"""
    if not material_name:
        return
    mat = material_name.upper()
    # cfg.bodies (base) + cfg.scene.bodies (if exists) 都尽量同步，避免 __post_init__ 前后不一致
    for bodies_attr in ["bodies", "scene"]:
        if bodies_attr == "bodies":
            bodies = getattr(cfg, "bodies", None)
            if bodies:
                for b in bodies:
                    if hasattr(b, "material"):
                        b.material = mat
        else:
            scene = getattr(cfg, "scene", None)
            scene_bodies = getattr(scene, "bodies", None) if scene is not None else None
            if scene_bodies:
                for b in scene_bodies:
                    if hasattr(b, "material"):
                        b.material = mat


def apply_initial_distribution_override(cfg, npz_path: str):
    """覆盖初始流体分布文件（scene.bodies[0]/bodies[0]），不改变 target 分布。"""
    if not npz_path:
        return

    resolved = str(Path(npz_path).expanduser().resolve())
    updated = False

    bodies = getattr(cfg, "bodies", None)
    if bodies:
        for b in bodies:
            if hasattr(b, "file"):
                b.file = resolved
                updated = True

    scene = getattr(cfg, "scene", None)
    scene_bodies = getattr(scene, "bodies", None) if scene is not None else None
    if scene_bodies:
        for b in scene_bodies:
            if hasattr(b, "file"):
                b.file = resolved
                updated = True

    if updated:
        print(f"[Init Dist] initial distribution overridden -> {resolved}")
    else:
        print(f"[Init Dist] warning: no body file field found for override: {resolved}")


def configure_position_override(cfg, args):
    """[Pouring] 固定 agent 杯子 / target 玻璃杯的初始位置。"""
    if args.agent_pos is not None:
        ax, ay, az = args.agent_pos
        actions_cfg = getattr(cfg, "actions", None)
        if actions_cfg is not None and hasattr(actions_cfg, "randomize_agent_pos"):
            actions_cfg.randomize_agent_pos = True
            actions_cfg.agent_pos_range_x = (ax, ax)
            actions_cfg.agent_pos_range_y = (ay, ay)
            actions_cfg.agent_pos_range_z = (az, az)
            if hasattr(actions_cfg, "init_pos"):
                actions_cfg.init_pos = (ax, ay, az)
            print(f"[Init Pos] agent cup fixed at ({ax:.3f}, {ay:.3f}, {az:.3f})")
        else:
            print("[Init Pos] WARNING: cfg.actions has no agent position fields; --agent_pos ignored")

    if args.target_pos is not None:
        tx, ty, tz = args.target_pos
        scene_cfg = getattr(cfg, "scene", None)
        if scene_cfg is not None and hasattr(scene_cfg, "randomize_target_pos"):
            scene_cfg.randomize_target_pos = True
            scene_cfg.target_pos_range_x = (tx, tx)
            scene_cfg.target_pos_range_y = ty
            scene_cfg.target_pos_range_z = (tz, tz)
            if hasattr(scene_cfg, "statics") and scene_cfg.statics:
                scene_cfg.statics[0].pos = (tx, ty, tz)
            print(f"[Init Pos] target glass fixed at ({tx:.3f}, {ty:.3f}, {tz:.3f})")
        else:
            print("[Init Pos] WARNING: cfg.scene has no target position fields; --target_pos ignored")


def configure_fixed_transport_route(cfg, args, env_info):
    """Enable a centered, horizontal, left-to-right Transport route."""
    distance = args.fixed_route_distance
    if distance is None:
        return
    if env_info.internal_name not in {"transport", "transport2d"}:
        raise ValueError(
            "--fixed-route-distance is only supported by Transport-v0 and "
            "Transport2D-v0"
        )

    task_cfg = cfg.task
    distance = float(distance)
    clearance = float(task_cfg.wall_endpoint_clearance)
    if not np.isfinite(distance) or distance <= 2.0 * clearance:
        raise ValueError(
            "--fixed-route-distance must be finite and exceed twice the wall "
            f"endpoint clearance ({2.0 * clearance:g} m)"
        )
    table_center = cfg.scene.statics[0].pos
    start_x, target_x = centered_route_x_pairs(
        num_routes=1,
        distance=distance,
        position_range_x=tuple(task_cfg.route_position_range_x),
        center_x=table_center[0],
    )
    route_y = float(task_cfg.target_height)
    route_y_range = getattr(task_cfg, "route_position_range_y", None)
    if route_y_range is not None:
        route_y_range = tuple(map(float, route_y_range))
        if not route_y_range[0] <= route_y <= route_y_range[1]:
            raise ValueError(
                "Transport target_height must lie inside route_position_range_y"
            )
    if env_info.internal_name == "transport":
        center_z = float(table_center[2])
        route_z_range = tuple(map(float, task_cfg.route_position_range_z))
        if not route_z_range[0] <= center_z <= route_z_range[1]:
            raise ValueError(
                "Transport table center z must lie inside route_position_range_z"
            )

    task_cfg.fixed_route_distance = distance
    print(
        "[Route] Fixed centered route: "
        f"start_x={start_x[0]:.3f}, target_x={target_x[0]:.3f}, "
        f"distance={distance:.3f} m, height={route_y:.3f}"
    )


def configure_agent_cfg(agent_cfg, args):
    """配置 Agent 参数（physics_dim, FiLM 等）

    Policy 的 physics_dim 恒为 5（与 env 端的物理段维度保持一致），
    被排除/屏蔽的参数由 env 在归一化后置 0，网络结构与 --no_physics_obs 解耦。
    """
    attach_no_physics_to_args(args)
    agent_cfg.policy.physics_dim = 5  # 恒为 5
    if not args.npo_include_physics:
        masked_desc = "ALL (entire physics block zeroed in obs)"
    elif args.npo_exclude:
        masked_desc = ", ".join(args.npo_exclude)
    else:
        masked_desc = "none"
    print(
        f"[Policy Config] physics_dim=5 (fixed); masked columns: {masked_desc}"
    )
    
    if getattr(args, 'film', False):
        agent_cfg.policy.use_film = True
        print(f"[Policy Config] FiLM fusion enabled")
    else:
        agent_cfg.policy.use_film = False
        print(f"[Policy Config] Concat fusion (default)")


def resolve_play_simulator(unwrapped):
    """Return the simulator owned by either a shared or standalone environment."""
    taichi_env = getattr(unwrapped, "taichi_env", None)
    if taichi_env is not None:
        return taichi_env.simulator
    solver = getattr(unwrapped, "solver", None)
    if solver is not None:
        return solver
    raise AttributeError("play environment exposes neither taichi_env nor solver")


def decision_step_duration(unwrapped, decimation: int) -> float:
    """Return simulated seconds advanced by one policy action."""
    sim = resolve_play_simulator(unwrapped)
    return float(sim.dt * sim.n_substeps * decimation)


def main():
    args = parse_args()

    if args.headless and args.video:
        print("[Headless] --headless takes precedence; disabling --video")
        args.video = None
    
    # 从 registry 获取环境配置类（统一接口）
    env_info = get_env_cfgs(args.env)
    resolve_wall_parameter_args(args, env_info)
    
    print(f"\n{'='*60}")
    print(f"RheoAgent PPO Play")
    print(f"{'='*60}")
    print(f"Environment: {env_info.gym_id}")
    print(f"Checkpoint: {args.checkpoint}")
    if env_info.supports_material_override:
        print(f"Material (env): {args.material}")
    print(f"Num envs: {args.num_envs}")
    print(f"Sampling method: {args.sampling_method}")
    print(f"Speed scale: {getattr(args, 'speed_scale', 1.0)}x")
    if args.wall_parameter_value is not None:
        print(
            f"{args.wall_parameter_label} (env): "
            f"{args.wall_parameter_value:.6g}{args.wall_parameter_unit}"
        )
    if args.agent_pos is not None:
        print(f"Agent pos: {tuple(args.agent_pos)}")
    if args.target_pos is not None:
        print(f"Target pos: {tuple(args.target_pos)}")
    if args.fixed_route_distance is not None:
        print(f"Fixed route distance: {args.fixed_route_distance:g} m")
    if args.ablate_agent_pos_x:
        print("Agent observation ablation: normalized agent_pos.x -> 0 (simulated pose unchanged)")
    attach_no_physics_to_args(args)
    print(f"Physics obs: {format_task_physics_obs_status(args, env_info)}")
    print(f"FiLM fusion: {'启用' if getattr(args, 'film', False) else '关闭 (Concat)'}")
    if args.blind:
        print(f"Blind Mode: 欺骗材料 = {args.blind}")
        if not args.npo_include_physics:
            print(f"  [警告] 模型无物理参数观测，Blind 模式无效")
    if args.blind_wall_parameter_value is not None:
        print(
            f"Blind {args.wall_parameter_label}: "
            f"{args.blind_wall_parameter_value:.6g}{args.wall_parameter_unit}"
        )
        if not args.npo_include_physics:
            print(f"  [警告] 模型无物理参数观测，Blind 模式无效")
    print(f"Headless: {'启用' if args.headless else '关闭'}")
    print(f"Action mode: {'stochastic policy.act()' if args.stochastic_eval else 'deterministic act_inference()'}")
    if args.video:
        speed_str = f"{args.speed}x" if args.speed != 1.0 else "1x (realtime)"
        print(f"Video: {args.video.upper()}, {args.video_fps} FPS, speed: {speed_str}")
    print(f"{'='*60}\n")
    
    if args.headless:
        set_headless_mode(True)
    
    set_random_seed(args.seed)
    init_taichi(num_envs=args.num_envs)
    
    # 创建环境配置
    cfg_kwargs = {}
    if args.mpm_grid_size is not None:
        if env_info.internal_name not in {"transport", "transport2d"}:
            raise ValueError(
                "--mpm-grid-size is only supported by Transport-v0 or Transport2D-v0"
            )
        cfg_kwargs["mpm_grid_size"] = args.mpm_grid_size
    cfg = env_info.env_cfg_cls(**cfg_kwargs)
    if args.control_hz is not None:
        base_dt = float(getattr(cfg, "simulator_step_time", 2.0e-3))
        if args.control_hz <= 0:
            raise ValueError("--control-hz must be positive")
        cfg.decimation = max(1, int(round(1.0 / (args.control_hz * base_dt))))
        print(f"[Control] decimation={cfg.decimation} ({1.0/(base_dt*cfg.decimation):g} Hz)")
    configure_fixed_transport_route(cfg, args, env_info)
    configure_env_cfg(cfg, args, env_info)
    if args.render_resolution is not None:
        for holder in (cfg, getattr(cfg, "scene", None)):
            rcfg = getattr(holder, "renderer", None) if holder is not None else None
            if rcfg is not None:
                rcfg.resolution = tuple(args.render_resolution)
        print(f"[Render] resolution {tuple(args.render_resolution)}")
    # 新回合清零 effector 速度并同步 latest_pos（与论文采集器一致；只影响 play）
    cfg.reset_effector_motion = not args.keep_effector_motion_on_reset
    if args.cup_opacity is not None and env_info.internal_name in {"pouring", "transport"}:
        for holder in (cfg, getattr(cfg, "scene", None)):
            rcfg = getattr(holder, "renderer", None) if holder is not None else None
            if rcfg is None:
                continue
            if env_info.internal_name == "pouring":
                rcfg.static_opacity = {0: args.cup_opacity}    # 黑色接液杯
                rcfg.effector_opacity = {0: args.cup_opacity}  # 白色倒液杯
            else:
                rcfg.effector_colors = {**dict(rcfg.effector_colors), 0: (0.95, 0.95, 0.94, 0.4)}  # 碗：与白色倒液杯同色
                rcfg.effector_opacity = {0: args.cup_opacity}
                rcfg.show_kinematic_boundary = False  # 调试红点在半透明碗下会露出
        print(f"[Render] container opacity {args.cup_opacity}")
    if args.fluid_color:
        h = args.fluid_color[0].lstrip("#")
        alpha = float(args.fluid_color[1]) if len(args.fluid_color) > 1 else 0.6
        rgba = tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)) + (alpha,)
        for holder in (cfg, getattr(cfg, "scene", None)):
            rcfg = getattr(holder, "renderer", None) if holder is not None else None
            if rcfg is not None:
                rcfg.fluid_color = rgba
        print(f"[Render] fluid colour {rgba}")
    if args.hide_region and getattr(getattr(cfg, "scene", None), "region", None) is not None:
        cfg.scene.region.visual = False
        print("[Render] target-region mesh hidden")
    if env_info.internal_name == "pouring" and (args.agent_pos or args.target_pos):
        configure_position_override(cfg, args)
    # Apply the selected fluid material to every fluid task.
    if env_info.supports_material_override:
        apply_material_override(cfg, args.material)
    if args.initial_npz is not None:
        apply_initial_distribution_override(cfg, args.initial_npz)
    
    render_mode = None if args.headless else "human"
    
    env_kwargs = {
        "num_envs": args.num_envs, 
        "seed": args.seed,
        "device": "cuda", 
        "render_mode": render_mode,
        "cfg": cfg,
        "renderer_type": None if args.headless else args.renderer_type,
    }
    
    # Fluid environments also accept the material as a runtime override.
    if env_info.supports_material_override:
        env_kwargs["material"] = args.material
    
    env = gym.make(env_info.gym_id, **env_kwargs)
    env = RslRlVecEnvWrapper(env)
    device = torch.device("cuda")
    unwrapped = env.unwrapped
    env_cfg = unwrapped.cfg
    
    # 从环境包获取 Agent 配置
    decimation = getattr(env_cfg, 'decimation', 1)
    max_ep_len = env_cfg.max_episode_length
    num_steps_per_env = max_ep_len // decimation
    
    agent_cfg = env_info.agent_cfg_cls(seed=args.seed, device=str(device), num_steps_per_env=num_steps_per_env)
    configure_agent_cfg(agent_cfg, args)
    
    train_cfg = agent_cfg.to_dict()
    train_cfg["policy"]["class_name"] = env_info.model_cls
    
    from rsl_rl.runners import OnPolicyRunner
    runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=None, device=str(device))
    runner.load(args.checkpoint)
    if args.stochastic_eval:
        runner.train_mode()
        runner.alg.policy.to(device)
        policy = runner.alg.policy.act
    else:
        policy = runner.get_inference_policy(device=device)
    
    print(f"[INFO] Loaded checkpoint")
    
    sim = resolve_play_simulator(unwrapped)
    dt_decision = decision_step_duration(unwrapped, decimation)
    
    if args.video:
        unwrapped.start_video_recording(fps=args.video_fps, speed=args.speed)
        skip = unwrapped._video_frame_skip
        speed_info = f", speed: {args.speed}x" if args.speed != 1.0 else ""
        print(f"[Video] 录制模式: 每 {skip} 物理步采集1帧, 输出 {args.video_fps} FPS{speed_info}")
    
    def apply_fixed_physics(env_ids):
        """Write --rho/--mu/--yield-stress/--flow-index into the simulator for the given lanes (fixed sampling)."""
        values = getattr(args, "fixed_physics", None)
        if not values or len(env_ids) == 0:
            return False
        ids = np.asarray(env_ids, dtype=np.int32)
        props = sim.get_physical_props()
        kw = {k: np.full(len(ids), values.get(k, float(np.asarray(props[k])[ids][0])), dtype=np.float32)
              for k in ("rho", "mu", "yield_stress", "flow_index")}
        sim.set_physical_props(env_ids=ids, **kw)
        return True

    if apply_fixed_physics(np.arange(args.num_envs)):
        print(f"[Physics] fixed material written to simulator: {args.fixed_physics}")
    obs = env.get_observations()
    episode = 0
    timestep = 0
    env_episode_ids = np.zeros(args.num_envs, dtype=np.int32)
    env_rewards = np.zeros(args.num_envs, dtype=np.float32)
    env_steps = np.zeros(args.num_envs, dtype=np.int32)
    env_collection_rates = np.zeros(args.num_envs, dtype=np.float32)
    env_peak_rates = np.zeros(args.num_envs, dtype=np.float32)
    all_episode_lengths = []
    all_episode_collection_rates = []
    all_episode_peak_rates = []
    all_episode_physics = []
    fps_counter = 0
    fps_start_time = time.time()

    action_log_file = None
    action_writer = None
    action_log_path = resolve_action_log_path(args, env_info)
    if action_log_path is not None:
        action_dim = int(getattr(getattr(env_cfg, "actions", None), "action_dim", 6))
        action_scale_v = np.asarray(
            getattr(getattr(env_cfg, "actions", None), "action_scale_v", (1.0,) * action_dim),
            dtype=np.float32,
        )
        if action_scale_v.shape[0] != action_dim:
            raise ValueError(
                f"action_scale_v length ({action_scale_v.shape[0]}) != action_dim ({action_dim})"
            )
        action_log_file = action_log_path.open("w", newline="")
        action_writer = csv.writer(action_log_file)
        action_writer.writerow(
            [
                "global_step",
                "env_id",
                "env_episode",
                "env_step",
                "completed_episodes",
                "done",
                *[f"final_action_{i}" for i in range(action_dim)],
            ]
        )
        print(f"[ActionLog] Recording final scaled actions to: {action_log_path}")
    
    def get_physics():
        props = sim.get_physical_props()
        rho = props['rho']
        mu = props['mu']
        yield_stress = props['yield_stress']
        flow_index = props['flow_index']
        
        wall_parameter = np.full(args.num_envs, 0.5, dtype=np.float32)
        
        # gather / sweepoff：摩擦力作用于桌面（statics[0]）
        if env_info.internal_name in ["gather", "sweepoff"]:
            if len(unwrapped.taichi_env.statics) > 0:
                wall_parameter = unwrapped.taichi_env.statics[0].get_friction(env_ids=None)
                if np.isscalar(wall_parameter):
                    wall_parameter = np.full(args.num_envs, wall_parameter, dtype=np.float32)
        else:
            # Container tasks apply slip length at the agent boundary.
            agent = getattr(unwrapped, "agent", None)
            if env_info.wall_parameter_kind == "slip_length":
                if "slip_length" in props:
                    wall_parameter = props["slip_length"]
                else:
                    wall_parameter = sim.get_slip_length(env_ids=None)
            elif agent is not None and len(agent.effectors) > 0:
                effector = agent.effectors[0]
                if hasattr(effector, 'mesh') and effector.mesh is not None:
                    wall_parameter = effector.mesh.get_friction(env_ids=None)
        
        return rho, mu, yield_stress, flow_index, wall_parameter
    
    def get_collection_rates():
        task_rates = getattr(unwrapped, "get_collection_rates", None)
        if task_rates is not None:
            rates = task_rates()
            if isinstance(rates, torch.Tensor):
                rates = rates.detach().cpu().numpy()
            return (np.asarray(rates, dtype=np.float32) * 100.0).reshape(-1)

        rates = np.zeros(args.num_envs, dtype=np.float32)
        
        if hasattr(unwrapped, 'region_manager') and unwrapped.region_manager is not None:
            simulator = unwrapped.taichi_env.simulator
            all_x_np = simulator.get_x()
            all_used_np = simulator.get_used()
            all_x = torch.from_numpy(all_x_np).float().cuda()
            all_used = torch.from_numpy(all_used_np).int().cuda()
            counts_inside = unwrapped.region_manager.count_particles_inside_batch(all_x, all_used)
            total_particles = (all_used > 0).sum(dim=1).float()
            ratios = torch.where(
                total_particles > 0,
                counts_inside.float() / total_particles,
                torch.zeros_like(counts_inside, dtype=torch.float32)
            )
            rates = (ratios.cpu().numpy() * 100).astype(np.float32)
        else:
            for i in range(args.num_envs):
                rates[i] = compute_target_particle_ratio(
                    unwrapped, env_id=i, region_radius=0.07, region_height=0.15
                ) * 100
        
        return rates

    def _rotate_by_quat_np(v, q):
        return _quat_mul_np(
            _quat_mul_np(q, np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)),
            _quat_inv_np(q),
        )[1:]

    agent_axis_spin_rad = np.zeros(args.num_envs, dtype=np.float64)

    def _get_agent_ckpt_np():
        agent = getattr(unwrapped, "agent", None)
        if agent is None or len(getattr(agent, "effectors", [])) == 0:
            return None

        effector = agent.effectors[0]
        if not hasattr(effector, "get_ckpt"):
            return None

        try:
            ckpt = effector.get_ckpt(env_ids=None, device=device)
        except TypeError:
            ckpt = effector.get_ckpt(env_ids=None)

        out = {}
        for key in ("pos", "quat", "v", "w"):
            val = ckpt.get(key)
            if val is None:
                return None
            out[key] = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
        return out

    plane_axes = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
    plane_axis_a, plane_axis_b, plane_normal_axis = plane_axes[args.trajectory_plane]
    axis_labels = ("x", "y", "z")

    final_pose_records = []
    terminal_pose_cache = {}
    terminal_collection_rate_cache = {}
    episode_initial_quats = None
    rotation_axis_indices = []
    final_pose_enabled = bool(args.print_final_pose)
    if final_pose_enabled:
        initial_ckpt = _get_agent_ckpt_np()
        if initial_ckpt is None:
            print("[FinalPose] Agent pose is unavailable; terminal pose reporting disabled.")
            final_pose_enabled = False
        else:
            episode_initial_quats = np.asarray(initial_ckpt["quat"], dtype=np.float64).copy()
            if episode_initial_quats.ndim == 1:
                episode_initial_quats = episode_initial_quats.reshape(1, -1)
            angular_scales = np.asarray(
                getattr(env_cfg.actions, "action_scale_v", (0.0,) * 6),
                dtype=np.float64,
            )[3:6]
            rotation_axis_indices = np.flatnonzero(np.abs(angular_scales) > 1e-12).tolist()
            enabled_axes = ", ".join(axis_labels[index].upper() for index in rotation_axis_indices)
            print(
                "[FinalPose] Terminal pose reporting enabled; angular action axis: "
                f"{enabled_axes or 'none'}"
            )

    original_pre_reset = unwrapped._on_step_pre_reset

    def capture_terminal_state(done_env_ids, done_mask, invalid_env_mask=None):
        """Cache terminal metrics before env.step() resets completed lanes."""
        terminal_rates = get_collection_rates()
        terminal_collection_rate_cache.clear()
        for done_env_id in done_env_ids:
            done_env_id = int(done_env_id)
            terminal_collection_rate_cache[done_env_id] = float(terminal_rates[done_env_id])

        if final_pose_enabled:
            terminal_ckpt = _get_agent_ckpt_np()
            if terminal_ckpt is not None:
                positions = np.asarray(terminal_ckpt["pos"])
                quaternions = np.asarray(terminal_ckpt["quat"])
                if positions.ndim == 1:
                    positions = positions.reshape(1, -1)
                if quaternions.ndim == 1:
                    quaternions = quaternions.reshape(1, -1)
                for done_env_id in done_env_ids:
                    done_env_id = int(done_env_id)
                    terminal_pose_cache[done_env_id] = {
                        "pos": positions[done_env_id].astype(np.float64).copy(),
                        "quat": quaternions[done_env_id].astype(np.float64).copy(),
                    }
        return original_pre_reset(done_env_ids, done_mask, invalid_env_mask)

    unwrapped._on_step_pre_reset = capture_terminal_state

    trajectory_env = int(args.trajectory_env)
    trajectory_records = []
    trajectory_path = resolve_trajectory_plot_path(args, env_info)
    if trajectory_path is not None:
        if env_info.internal_name != "pouring":
            print("[Trajectory] --plot_trajectory is only supported for Pouring-v0; disabled.")
            trajectory_path = None
        elif args.num_episodes > 1:
            print(
                "[Trajectory] Recording only the first episode for the selected env "
                f"(--trajectory_env={trajectory_env}) to avoid stitching reset jumps."
            )
    if trajectory_path is not None:
        if not (0 <= trajectory_env < args.num_envs):
            raise ValueError(
                f"--trajectory_env={trajectory_env} out of range for num_envs={args.num_envs}"
            )
        print(
            f"[Trajectory] Recording Pouring E{trajectory_env} cup rotation-center trajectory "
            f"in {args.trajectory_plane.upper()} plane to: {trajectory_path}"
        )

    trajectory_initial_heading = [None]

    def _plane_heading_from_quat(q):
        q = q.astype(np.float64)
        q = q / max(np.linalg.norm(q), 1e-12)
        # The pouring cup rotates in the selected plane, so its local +Y axis
        # gives a stable in-plane heading. We subtract the first sample later so
        # the upright initial pose is 0 deg instead of an arbitrary mesh heading.
        cup_axis_world = _rotate_by_quat_np(np.array([0.0, 1.0, 0.0], dtype=np.float64), q)
        a = float(cup_axis_world[plane_axis_a])
        b = float(cup_axis_world[plane_axis_b])
        if abs(a) + abs(b) <= 1e-12:
            return 0.0
        return float(np.arctan2(b, a))

    def record_trajectory_sample(step_index, done_mask=None):
        if trajectory_path is None:
            return
        if env_episode_ids[trajectory_env] != 0:
            return
        if done_mask is not None:
            done_arr = np.asarray(done_mask).reshape(-1)
            if trajectory_env < done_arr.shape[0] and bool(done_arr[trajectory_env]):
                return
        ckpt = _get_agent_ckpt_np()
        if ckpt is None:
            return
        pos = ckpt["pos"]
        quat = ckpt["quat"]
        lin_vel = ckpt["v"]
        ang_vel = ckpt["w"]
        if pos.ndim == 1:
            pos = pos.reshape(1, -1)
        if quat.ndim == 1:
            quat = quat.reshape(1, -1)
        if lin_vel.ndim == 1:
            lin_vel = lin_vel.reshape(1, -1)
        if ang_vel.ndim == 1:
            ang_vel = ang_vel.reshape(1, -1)
        if (
            trajectory_env >= pos.shape[0]
            or trajectory_env >= quat.shape[0]
            or trajectory_env >= lin_vel.shape[0]
            or trajectory_env >= ang_vel.shape[0]
        ):
            return
        p = pos[trajectory_env].astype(np.float64)
        q = quat[trajectory_env].astype(np.float64)
        v = lin_vel[trajectory_env].astype(np.float64)
        w = ang_vel[trajectory_env].astype(np.float64)
        linear_speed_plane = float(np.linalg.norm([v[plane_axis_a], v[plane_axis_b]]))
        angular_speed_plane = float(abs(w[plane_normal_axis]))
        heading = _plane_heading_from_quat(q)
        if trajectory_initial_heading[0] is None:
            trajectory_initial_heading[0] = heading
        relative_angle = float(
            np.arctan2(
                np.sin(heading - trajectory_initial_heading[0]),
                np.cos(heading - trajectory_initial_heading[0]),
            )
        )
        trajectory_records.append(
            {
                "step": int(step_index),
                "episode": int(env_episode_ids[trajectory_env]),
                "a": float(p[plane_axis_a]),
                "b": float(p[plane_axis_b]),
                "normal": float(p[plane_normal_axis]),
                "angle_rad": relative_angle,
                "linear_speed": linear_speed_plane,
                "angular_speed": angular_speed_plane,
            }
        )

    def save_trajectory_plot():
        if trajectory_path is None:
            return
        if len(trajectory_records) < 2:
            print("[Trajectory] Not enough samples to plot")
            return

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        steps = np.asarray([r["step"] for r in trajectory_records], dtype=np.float64)
        a_vals = np.asarray([r["a"] for r in trajectory_records], dtype=np.float64)
        b_vals = np.asarray([r["b"] for r in trajectory_records], dtype=np.float64)
        angle_vals = np.unwrap(np.asarray([r["angle_rad"] for r in trajectory_records], dtype=np.float64))
        angle_deg = np.degrees(angle_vals)
        angle_magnitude = np.abs(angle_deg)
        angular_speed = np.asarray([r["angular_speed"] for r in trajectory_records], dtype=np.float64)
        linear_speed = np.asarray([r["linear_speed"] for r in trajectory_records], dtype=np.float64)
        endpoint_distance = float(np.hypot(a_vals[-1] - a_vals[0], b_vals[-1] - b_vals[0]))
        print(
            f"[Trajectory] Samples: {len(trajectory_records)}, "
            f"start-end distance in {args.trajectory_plane.upper()} plane: {endpoint_distance:.5f} m"
        )

        def metric_path(suffix):
            return trajectory_path.with_name(
                f"{trajectory_path.stem}_{suffix}{trajectory_path.suffix}"
            )

        def plot_colored_trajectory(metric, title, colorbar_label, out_path, cmap):
            fig, ax = plt.subplots(figsize=(7.2, 6.2))
            points = np.column_stack([a_vals, b_vals]).reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            segment_metric = 0.5 * (metric[:-1] + metric[1:])
            lc = LineCollection(segments, cmap=cmap, linewidth=3.0, alpha=0.95, zorder=2)
            lc.set_array(segment_metric)
            metric_min = float(np.nanmin(metric))
            metric_max = float(np.nanmax(metric))
            if abs(metric_max - metric_min) < 1e-12:
                metric_min -= 1e-6
                metric_max += 1e-6
            lc.set_clim(metric_min, metric_max)
            ax.add_collection(lc)
            ax.scatter([a_vals[0]], [b_vals[0]], color="#2CA02C", s=65, label="start", zorder=4)
            ax.scatter([a_vals[-1]], [b_vals[-1]], color="#D62728", s=65, label="end", zorder=4)

            ax.set_xlabel(f"{axis_labels[plane_axis_a]} position (m)")
            ax.set_ylabel(f"{axis_labels[plane_axis_b]} position (m)")
            ax.set_title(title)
            ax.axis("equal")
            pad = max(np.ptp(a_vals), np.ptp(b_vals), 1e-3) * 0.08
            ax.set_xlim(float(np.nanmin(a_vals) - pad), float(np.nanmax(a_vals) + pad))
            ax.set_ylim(float(np.nanmin(b_vals) - pad), float(np.nanmax(b_vals) + pad))
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            cbar = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(colorbar_label)
            fig.tight_layout()
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(f"[Trajectory] Saved: {out_path}")

        base_title = (
            f"Pouring E{trajectory_env} cup rotation-center trajectory "
            f"in {args.trajectory_plane.upper()} plane"
        )
        plot_colored_trajectory(
            linear_speed,
            f"{base_title} colored by translational speed",
            (
                f"sqrt(v_{axis_labels[plane_axis_a]}^2 + "
                f"v_{axis_labels[plane_axis_b]}^2) (m/s)"
            ),
            metric_path("linear_speed"),
            "magma",
        )
        plot_colored_trajectory(
            angular_speed,
            f"{base_title} colored by angular speed",
            f"|w_{axis_labels[plane_normal_axis]}| (rad/s)",
            metric_path("angular_speed"),
            "plasma",
        )
        plot_colored_trajectory(
            angle_magnitude,
            f"{base_title} colored by rotation angle",
            f"|angle around {axis_labels[plane_normal_axis]} from initial pose| (deg)",
            metric_path("rotation_angle"),
            "viridis",
        )

    def update_agent_axis_spin():
        """按历史累计杯子绕自身中心轴的自旋角。

        使用当前世界角速度在当前杯子中心轴上的投影：
            d_spin = dot(w_world, cup_axis_world) * dt_decision
        因此纯绕世界 X/Z 的倾倒不会被算作绕杯轴自旋。
        """
        ckpt = _get_agent_ckpt_np()
        if ckpt is None:
            return
        quat = ckpt["quat"].astype(np.float64)
        ang_vel = ckpt["w"].astype(np.float64)
        if quat.ndim == 1:
            quat = quat.reshape(1, -1)
        if ang_vel.ndim == 1:
            ang_vel = ang_vel.reshape(1, -1)
        n = min(args.num_envs, quat.shape[0], ang_vel.shape[0])
        for i in range(n):
            q_cur = quat[i]
            q_cur = q_cur / max(np.linalg.norm(q_cur), 1e-12)
            cup_axis_world = _rotate_by_quat_np(np.array([0.0, 1.0, 0.0], dtype=np.float64), q_cur)
            cup_axis_world = cup_axis_world / max(np.linalg.norm(cup_axis_world), 1e-12)
            agent_axis_spin_rad[i] += float(np.dot(ang_vel[i], cup_axis_world)) * dt_decision

    def get_agent_axis_spin_degrees():
        spin_deg = np.degrees(agent_axis_spin_rad).astype(np.float32)
        spin_deg = (spin_deg + 180.0) % 360.0 - 180.0
        return spin_deg
    
    attach_no_physics_to_args(args)
    has_physics_obs = args.npo_include_physics
    # 物理 tail 恒为 5 维（被屏蔽的列在归一化空间中为 0）
    phys_dim = int(getattr(unwrapped, "_physics_dim", 5))
    tail_start = int(getattr(unwrapped, "_obs_dim", 0)) - phys_dim if phys_dim > 0 else 0
    pose_dim = int(getattr(unwrapped, "_pose_dim", 13))
    agent_pos_obs_start = int(getattr(unwrapped, "_obs_dim", 0)) - phys_dim - pose_dim
    if agent_pos_obs_start < 0:
        raise RuntimeError(
            "Cannot locate agent position in policy observation: "
            f"obs_dim={getattr(unwrapped, '_obs_dim', None)}, "
            f"physics_dim={phys_dim}, pose_dim={pose_dim}"
        )

    blind_physics = None
    blind_wall_parameter_norm = None

    if args.blind and has_physics_obs:
        blind_material = args.blind.upper()
        full5 = get_material_physics_tensor(
            blind_material, device, args.num_envs, cfg=env_cfg
        )
        # 与 env 输出保持一致：被屏蔽的列在归一化空间中为 0
        blind_physics = zero_excluded_in_full5(full5, args.npo_exclude)
        if args.sampling_method != "fixed":
            actual_params = "随机化物理参数"
        else:
            actual_params = f"{args.material} 原始参数"
        print(f"\n⚠️  BLIND MODE: 欺骗神经网络")
        print(f"   网络看到的参数: {blind_material} 材料参数 (obs 维数与训练一致: {phys_dim})")
        print(f"   环境实际参数: {actual_params}\n")
    elif args.blind and not has_physics_obs:
        print(f"\n⚠️  [警告] Blind 模式已指定但模型无物理参数观测，Blind 模式将被忽略\n")

    if args.blind_wall_parameter_value is not None and has_physics_obs:
        fr_col = friction_column_in_full5(args.npo_exclude)
        if fr_col is not None:
            blind_values = get_physics_midpoints(env_cfg)
            blind_values[4] = args.blind_wall_parameter_value
            blind_wall_parameter_norm = float(
                normalize_physics_numpy(blind_values, cfg=env_cfg)[4]
            )
            wall_range = get_friction_range(env_cfg)
            print(f"\n⚠️  BLIND {args.wall_parameter_label.upper()} MODE: 欺骗神经网络")
            print(f"   网络看到的 {args.wall_parameter_label}: {args.blind_wall_parameter_value:.6g}"
                  f"{args.wall_parameter_unit} (normalized: {blind_wall_parameter_norm:.3f}, "
                  f"physical range={wall_range}{args.wall_parameter_unit})")
            print(f"   环境实际 {args.wall_parameter_label}: 由环境决定\n")
        else:
            print(f"\n⚠️  [警告] Blind {args.wall_parameter_label} 无效：当前 obs 已排除第五参数\n")
    elif args.blind_wall_parameter_value is not None and not has_physics_obs:
        print(f"\n⚠️  [警告] Blind {args.wall_parameter_label} 已指定但模型无物理参数观测，将被忽略\n")
    
    print(f"\n开始播放 {args.num_episodes} episodes... (Ctrl+C 退出)\n")
    
    rho, mu, yield_stress, flow_index, wall_parameter = get_physics()
    agent_spin_deg = get_agent_axis_spin_degrees()
    for i in range(args.num_envs):
        print(f"E{i} 初始参数: Rho={rho[i]:.0f}, Mu={mu[i]:.4f}, "
              f"YS={yield_stress[i]:.2f}, FI={flow_index[i]:.2f}, "
              f"{args.wall_parameter_short_label}={wall_parameter[i]:.6g}{args.wall_parameter_unit}, "
              f"CupSpin={agent_spin_deg[i]:.1f}°")
    record_trajectory_sample(step_index=0)
    
    try:
        while episode < args.num_episodes:
            start_time = time.time()
            
            env_collection_rates = get_collection_rates()
            env_peak_rates = np.maximum(env_peak_rates, env_collection_rates)

            with torch.inference_mode():
                needs_modified_obs = args.ablate_agent_pos_x or (
                    has_physics_obs and (
                        blind_physics is not None or blind_wall_parameter_norm is not None
                    )
                )
                if needs_modified_obs:
                    modified_obs = obs.clone()
                    policy_obs = modified_obs["policy"].clone()
                    if blind_physics is not None and phys_dim > 0:
                        policy_obs[:, tail_start : tail_start + phys_dim] = blind_physics
                    if blind_wall_parameter_norm is not None and phys_dim > 0:
                        fc = friction_column_in_full5(args.npo_exclude)
                        if fc is not None:
                            policy_obs[:, tail_start + fc] = blind_wall_parameter_norm
                    if args.ablate_agent_pos_x:
                        policy_obs[:, agent_pos_obs_start] = 0.0
                    modified_obs["policy"] = policy_obs
                    actions = policy(modified_obs)
                else:
                    actions = policy(obs)
                action_log_sample = (
                    capture_applied_action_for_log(unwrapped, actions)
                    if action_writer is not None
                    else None
                )
                obs, reward, dones, extras = env.step(actions)
                if getattr(args, "fixed_physics", None):
                    _done = (dones.detach().cpu().numpy() if isinstance(dones, torch.Tensor) else np.asarray(dones)).reshape(-1)
                    if apply_fixed_physics(np.flatnonzero(_done)):
                        obs = env.get_observations()
                if action_writer is not None:
                    # Keep rows in the normalized action space here.  Apply
                    # action_scale_v exactly once when writing each row below.
                    action_np = action_log_sample.cpu().numpy()
                    if action_np.ndim == 1:
                        action_np = action_np.reshape(1, -1)
                    dones_np = (
                        dones.detach().cpu().numpy()
                        if isinstance(dones, torch.Tensor)
                        else np.asarray(dones)
                    ).reshape(-1)
                    n = min(args.num_envs, action_np.shape[0])
                    sequence = getattr(unwrapped, "_last_executed_action_sequence", None)
                    if sequence:
                        rows = [x.cpu().numpy() for x in sequence]
                    else:
                        rows = [action_np]
                    for sub_idx, row_actions in enumerate(rows):
                        for env_id in range(n):
                            values = row_actions[env_id] * action_scale_v
                            action_writer.writerow([
                                float(timestep) + sub_idx / max(1, len(rows)), int(env_id),
                                int(env_episode_ids[env_id]), int(env_steps[env_id]),
                                int(episode), int(bool(dones_np[env_id]) and sub_idx == len(rows)-1),
                                *[float(v) for v in values.tolist()],
                            ])
                dones_np_for_trajectory = (
                    dones.detach().cpu().numpy() if isinstance(dones, torch.Tensor) else np.asarray(dones)
                )
                update_agent_axis_spin()
                record_trajectory_sample(
                    step_index=timestep + 1,
                    done_mask=dones_np_for_trajectory,
                )
            
            reward_np = reward.cpu().numpy() if isinstance(reward, torch.Tensor) else np.asarray(reward)
            if reward_np.ndim > 1:
                reward_np = reward_np.squeeze(-1)
            env_rewards += reward_np
            env_steps += 1
            timestep += 1
            
            # 累加各子奖励 term（raw 未加权）
            base_env = unwrapped
            terms_raw_cur = getattr(base_env, '_last_reward_terms_raw', None)
            if terms_raw_cur:
                if not hasattr(env, '_play_reward_terms'):
                    env._play_reward_terms = {}
                for tname, tval in terms_raw_cur.items():
                    val_np = tval.cpu().numpy() if isinstance(tval, torch.Tensor) else np.asarray(tval)
                    if val_np.ndim > 1:
                        val_np = val_np.squeeze(-1)
                    if tname not in env._play_reward_terms:
                        env._play_reward_terms[tname] = np.zeros(args.num_envs, dtype=np.float32)
                    env._play_reward_terms[tname] += val_np
            
            fps_counter += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                current_fps = fps_counter / elapsed
                fps_counter = 0
                fps_start_time = time.time()
            
            # 每步打印子奖励明细（与 keyboard.py 格式一致）
            agent_spin_deg = get_agent_axis_spin_degrees()
            for ei in range(args.num_envs):
                term_lines = []
                cur_raw = getattr(base_env, '_last_reward_terms_raw', {})
                play_terms = getattr(env, '_play_reward_terms', {})
                for tname in play_terms:
                    raw_val = cur_raw.get(tname)
                    raw_f = raw_val[ei].item() if isinstance(raw_val, torch.Tensor) else 0.0
                    ep_acc = play_terms[tname][ei]
                    term_lines.append(f"  {tname:28s}  this_step={raw_f:+.6f}  ep_sum={ep_acc:+.4f}")
                
                init_dist = getattr(base_env, '_gather_initial_distance_batch', None)
                last_dist = getattr(base_env, '_gather_last_distance_batch', None)
                dist_info = ""
                if last_dist is not None:
                    cur_d = last_dist[ei].item() if isinstance(last_dist, torch.Tensor) else 0.0
                    init_d = init_dist[ei].item() if init_dist is not None and isinstance(init_dist, torch.Tensor) else cur_d
                    dist_info = f" | dist: init={init_d:.4f} cur={cur_d:.4f} delta={cur_d - init_d:+.4f}"
                
                print(f"\n--- Step {int(env_steps[ei]):5d} | FPS {current_fps:5.1f} | E{ei} R={env_rewards[ei]:+.3f} col={env_collection_rates[ei]:.1f}% cup_spin={agent_spin_deg[ei]:+.1f}°{dist_info} ---")
                if term_lines:
                    print("\n".join(term_lines))
            
            dones_np = dones.cpu().numpy() if isinstance(dones, torch.Tensor) else np.asarray(dones)
            if dones_np.any():
                done_env_ids = np.where(dones_np == 1)[0]
                completed_physics = tuple(
                    np.asarray(values).copy()
                    for values in (rho, mu, yield_stress, flow_index, wall_parameter)
                )
                rho, mu, yield_stress, flow_index, wall_parameter = get_physics()
                reset_pose_ckpt = _get_agent_ckpt_np() if final_pose_enabled else None
                for env_id in done_env_ids:
                    env_id = int(env_id)
                    episode += 1
                    
                    ep_length = int(env_steps[env_id])
                    if env_id not in terminal_collection_rate_cache:
                        raise RuntimeError(
                            f"Missing terminal collection rate for completed env {env_id}"
                        )
                    ep_collection_rate = terminal_collection_rate_cache.pop(env_id)
                    env_collection_rates[env_id] = ep_collection_rate
                    env_peak_rates[env_id] = max(env_peak_rates[env_id], ep_collection_rate)
                    ep_peak_rate = float(env_peak_rates[env_id])
                    all_episode_lengths.append(ep_length)
                    all_episode_collection_rates.append(ep_collection_rate)
                    all_episode_peak_rates.append(ep_peak_rate)
                    
                    rho_cur, mu_cur, ys_cur, fi_cur, fr_cur = completed_physics
                    episode_physics = {
                        'rho': float(rho_cur[env_id]),
                        'mu': float(mu_cur[env_id]),
                        'yield_stress': float(ys_cur[env_id]),
                        'flow_index': float(fi_cur[env_id]),
                        args.wall_parameter_key: float(fr_cur[env_id]),
                    }
                    all_episode_physics.append(episode_physics)

                    if final_pose_enabled:
                        terminal_pose = terminal_pose_cache.pop(env_id, None)
                        if terminal_pose is None:
                            print(
                                f"[FinalPose] Warning: terminal pose unavailable for "
                                f"Ep{episode} E{env_id}"
                            )
                        else:
                            angles = {
                                axis_labels[axis_index]: signed_rotation_about_axis_degrees(
                                    episode_initial_quats[env_id],
                                    terminal_pose["quat"],
                                    axis_index,
                                )
                                for axis_index in rotation_axis_indices
                            }
                            final_pose_records.append({
                                "episode": int(episode),
                                "env_id": env_id,
                                "position": terminal_pose["pos"],
                                "angles": angles,
                            })

                        if reset_pose_ckpt is not None:
                            reset_quats = np.asarray(reset_pose_ckpt["quat"])
                            if reset_quats.ndim == 1:
                                reset_quats = reset_quats.reshape(1, -1)
                            episode_initial_quats[env_id] = reset_quats[env_id]
                    
                    leak_info = ""
                    if ep_peak_rate > ep_collection_rate + 0.5:
                        leak_info = f" ⚠️泄漏: 峰值={ep_peak_rate:.1f}%"
                    agent_spin_deg = get_agent_axis_spin_degrees()
                    print(f"\n[Ep{episode}] E{env_id} 完成: 收集率={ep_collection_rate:5.1f}%, "
                          f"长度={ep_length}, cup_spin={agent_spin_deg[env_id]:+.1f}°{leak_info}")

                    agent_spin_deg = get_agent_axis_spin_degrees()
                    print(f"E{env_id} 新参数: Rho={rho[env_id]:.0f}, Mu={mu[env_id]:.4f}, "
                          f"YS={yield_stress[env_id]:.2f}, FI={flow_index[env_id]:.2f}, "
                          f"{args.wall_parameter_short_label}={wall_parameter[env_id]:.6g}"
                          f"{args.wall_parameter_unit}, "
                          f"CupSpin={agent_spin_deg[env_id]:.1f}°")
                    
                    env_rewards[env_id] = 0.0
                    env_steps[env_id] = 0
                    env_collection_rates[env_id] = 0.0
                    env_peak_rates[env_id] = 0.0
                    agent_axis_spin_rad[env_id] = 0.0
                    env_episode_ids[env_id] += 1
                    # 重置子奖励累计
                    if hasattr(env, '_play_reward_terms'):
                        for acc in env._play_reward_terms.values():
                            acc[env_id] = 0.0
            
            if args.real_time:
                sleep_time = dt_decision - (time.time() - start_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)
    
    except KeyboardInterrupt:
        print("\n\n[中断] 用户停止")

    if action_log_file is not None:
        action_log_file.close()
        print(f"[ActionLog] Saved: {action_log_path}")

    save_trajectory_plot()

    if args.video:
        unwrapped.stop_video_recording()
        video_frames = unwrapped.get_video_frames()
        
        if video_frames:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ext = args.video
            
            if args.video_output:
                video_path = str(Path(args.video_output).expanduser().resolve())
                Path(video_path).parent.mkdir(parents=True, exist_ok=True)
            else:
                checkpoint_dir = os.path.dirname(args.checkpoint)
                gif_dir = os.path.join(checkpoint_dir, "GIF")
                os.makedirs(gif_dir, exist_ok=True)

                video_name = (
                    f"{args.material}"
                    if env_info.wall_parameter_kind == "slip_length"
                    else env_info.internal_name
                )
                if args.blind:
                    video_name += f"_blind_{args.blind.upper()}"
                if args.blind_wall_parameter_value is not None:
                    prefix = "bsl" if env_info.wall_parameter_kind == "slip_length" else "bf"
                    video_name += f"_{prefix}{args.blind_wall_parameter_value:.4f}"
                video_name += f"_{timestamp}"
                video_path = os.path.join(gif_dir, f"{video_name}.{ext}")
            save_video(video_frames, video_path, args.video_fps, ext)
        else:
            print("[Video] 没有收集到帧")
    
    print(f"\n{'='*70}")
    print(f"完成! Episodes: {episode}")
    print(f"{'='*70}")
    if all_episode_lengths:
        mean_ep_len = np.mean(all_episode_lengths)
        std_ep_len = np.std(all_episode_lengths)
        min_ep_len = np.min(all_episode_lengths)
        max_ep_len = np.max(all_episode_lengths)
        print(f"Mean Episode Length: {mean_ep_len:.1f} ± {std_ep_len:.1f} (min: {min_ep_len}, max: {max_ep_len})")
    if all_episode_collection_rates:
        mean_rate = np.mean(all_episode_collection_rates)
        std_rate = np.std(all_episode_collection_rates)
        min_rate = np.min(all_episode_collection_rates)
        max_rate = np.max(all_episode_collection_rates)
        print(f"Mean Collection Rate: {mean_rate:.1f}% ± {std_rate:.1f}% (min: {min_rate:.1f}%, max: {max_rate:.1f}%)")

    if args.print_final_pose:
        print(f"\n{'='*70}")
        print("Terminal Cup Pose")
        print(f"{'='*70}")
        if not final_pose_records:
            print("No completed episode terminal poses were captured.")
        for record in final_pose_records:
            x, y, z = record["position"]
            angle_text = ", ".join(
                f"{axis.upper()}={angle:+.2f}°"
                for axis, angle in record["angles"].items()
            ) or "rotation axis disabled"
            print(
                f"Ep{record['episode']} E{record['env_id']}: "
                f"pos=({x:.6f}, {y:.6f}, {z:.6f}) m, "
                f"rotation_from_initial=({angle_text})"
            )
    
    if all_episode_peak_rates and all_episode_collection_rates:
        print(f"\n{'='*70}")
        print("泄漏分析 (Leak Analysis)")
        print(f"{'='*70}")
        
        final_rates = np.array(all_episode_collection_rates)
        peak_rates = np.array(all_episode_peak_rates)
        leak_amounts = peak_rates - final_rates
        
        incomplete_mask = final_rates < 100.0
        incomplete_count = incomplete_mask.sum()
        
        print(f"\n总 Episodes: {len(final_rates)}")
        print(f"终值收集率 < 100%: {incomplete_count} ({incomplete_count/len(final_rates)*100:.1f}%)")
        
        if incomplete_count > 0:
            incomplete_final = final_rates[incomplete_mask]
            incomplete_peak = peak_rates[incomplete_mask]
            incomplete_leak = leak_amounts[incomplete_mask]
            
            peak_reached_100 = (incomplete_peak >= 99.5).sum()
            print(f"\n在未达100%的 {incomplete_count} 个样本中:")
            print(f"  - 峰值曾达到 ≥99.5%: {peak_reached_100} ({peak_reached_100/incomplete_count*100:.1f}%) → 可能是泄漏")
            print(f"  - 峰值从未达到 99.5%: {incomplete_count - peak_reached_100} ({(incomplete_count - peak_reached_100)/incomplete_count*100:.1f}%) → 倾倒不足")
            
            print(f"\n未达100%样本的统计:")
            print(f"  终值收集率: {incomplete_final.mean():.1f}% ± {incomplete_final.std():.1f}% (min: {incomplete_final.min():.1f}%, max: {incomplete_final.max():.1f}%)")
            print(f"  峰值收集率: {incomplete_peak.mean():.1f}% ± {incomplete_peak.std():.1f}% (min: {incomplete_peak.min():.1f}%, max: {incomplete_peak.max():.1f}%)")
            print(f"  泄漏量 (峰值-终值): {incomplete_leak.mean():.1f}% ± {incomplete_leak.std():.1f}% (min: {incomplete_leak.min():.1f}%, max: {incomplete_leak.max():.1f}%)")
            
            print(f"\n详细列表 (未达100%的样本):")
            print(f"{'Ep':<5} {'终值%':>8} {'峰值%':>8} {'泄漏%':>8} {'状态':<12} {'物理参数'}")
            print("-" * 90)
            
            incomplete_indices = np.where(incomplete_mask)[0]
            for idx in incomplete_indices:
                final = final_rates[idx]
                peak = peak_rates[idx]
                leak = leak_amounts[idx]
                
                if peak >= 99.5:
                    status = "⚠️泄漏"
                elif peak >= 95.0:
                    status = "接近成功"
                else:
                    status = "倾倒不足"
                
                physics = all_episode_physics[idx] if idx < len(all_episode_physics) else {}
                physics_str = (
                    f"μ={physics.get('mu', 0):.2f}, ρ={physics.get('rho', 0):.0f}, "
                    f"ys={physics.get('yield_stress', 0):.1f}, "
                    f"fi={physics.get('flow_index', 0):.2f}, "
                    f"{args.wall_parameter_key}="
                    f"{physics.get(args.wall_parameter_key, 0):.6g}{args.wall_parameter_unit}"
                )
                
                print(f"{idx+1:<5} {final:>7.1f}% {peak:>7.1f}% {leak:>7.1f}% {status:<12} {physics_str}")
        else:
            print("\n✅ 所有样本终值收集率均达到 100%!")
    
    print(f"{'='*70}\n")
    
    env.close()


if __name__ == "__main__":
    main()
