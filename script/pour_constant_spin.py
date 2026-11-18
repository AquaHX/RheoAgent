#!/usr/bin/env python3
# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Run Pouring-v0 with fixed cup positions and constant yaw speed in SI units."""

import argparse
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import torch
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "source"))

from rheo import init_taichi
from rheo.utils.misc import set_headless_mode, set_random_seed
from rheo_env.pouring import PouringEnvCfg


DEFAULT_CAMERA_POS = (0.5, 0.5, 2.5)
DEFAULT_CAMERA_LOOKAT = (0.5, 0.5, 0.5)
DEFAULT_CAMERA_FOV_DEG = 30.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pouring-v0 fixed-position constant-yaw rollout"
    )
    parser.add_argument("--agent-x", type=float, default=None, help="Agent cup X in meters")
    parser.add_argument("--agent-z", type=float, default=None, help="Agent cup Z in meters")
    parser.add_argument("--target-x", type=float, default=None, help="Target cup X in meters")
    parser.add_argument("--target-z", type=float, default=None, help="Target cup Z in meters")
    parser.add_argument("--omega", type=float, required=True, help="Yaw angular speed in rad/s")
    parser.add_argument("--duration", type=float, required=True,
                        help="Yaw spin duration in seconds")
    parser.add_argument("--post-duration-seconds", type=float, default=None,
                        help="Ignore episode termination and stop after --duration plus this "
                             "many seconds of zero-action hold")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Optional safety cap for total rollout time in seconds")
    parser.add_argument("--settle-seconds", type=float, default=0.0,
                        help="Zero-action settling time before spin, in seconds")
    parser.add_argument("--material", type=str, default="WATER", help="Fluid material")
    parser.add_argument("--wall-slip-length", type=float, default=None,
                        help="Fixed cup-wall slip length in meters; zero is no-slip")
    parser.add_argument(
        "--wall-subgrid-coefficient",
        type=float,
        default=None,
        help="Fixed cup-interior unresolved diffusion coefficient; zero disables it",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="cuda", choices=["cuda"],
        help="Torch device; the current Taichi backend requires CUDA",
    )
    parser.add_argument("--video", action="store_true", help="Save rollout video to ~/")
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-seconds", type=float, default=None,
                        help="Stop and save video after this many seconds from recording start")
    parser.add_argument("--video-speed", type=float, default=1.0,
                        help="Video playback speed multiplier")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional video output path. Default: ~/pour_constant_spin_*.mp4")
    parser.add_argument("--headless", action="store_true",
                        help="Run without rendering; takes precedence over --video.")
    parser.add_argument(
        "--renderer-type", dest="renderer_type", choices=("gl", "blender"), default="gl",
        help="Renderer backend. Ignored when --headless is set (default: gl).",
    )
    parser.add_argument("--topdown-camera", action="store_true",
                        help="Look vertically down at the agent XZ movement plane")
    parser.add_argument("--camera-height", type=float, default=1.0,
                        help="Top-down camera height above lookat, in meters")
    parser.add_argument("--camera-pos", type=float, nargs=3, default=None,
                        help="Manual camera position in meters: x y z")
    parser.add_argument("--camera-lookat", type=float, nargs=3, default=None,
                        help="Manual camera lookat in meters: x y z")
    parser.add_argument("--camera-fov", type=float, default=None,
                        help="Override renderer field of view in degrees")
    parser.add_argument("--wait-space-start", action="store_true",
                        help="Wait for Space in the visualization window before recording/running")
    parser.add_argument("--respect-action-scale", action="store_true",
                        help="Do not resize yaw action_scale_v to match --omega")
    parser.add_argument("--clip-action", action="store_true",
                        help="With --respect-action-scale, clip normalized yaw action to [-1, 1]")
    return parser.parse_args()


def replace_xz(pos, x, z):
    pos = list(pos)
    if x is not None:
        pos[0] = float(x)
    if z is not None:
        pos[2] = float(z)
    return tuple(pos)


def configure_cfg(args):
    cfg = PouringEnvCfg()

    cfg.scene.randomize_target_pos = False
    cfg.actions.randomize_agent_pos = False

    cfg.actions.init_pos = replace_xz(cfg.actions.init_pos, args.agent_x, args.agent_z)
    cfg.scene.statics[0].pos = replace_xz(
        cfg.scene.statics[0].pos, args.target_x, args.target_z
    )

    if not args.respect_action_scale and abs(float(args.omega)) > 1e-9:
        omega_abs = abs(float(args.omega))
        action_scale = list(cfg.actions.action_scale_v)
        action_scale[5] = omega_abs
        cfg.actions.action_scale_v = tuple(action_scale)
        print(f"[Config] yaw action_scale_v[5] set to {omega_abs:.6f} rad/s")

    slip_length = (
        cfg.actions.kinematic_boundary_slip_length
        if args.wall_slip_length is None
        else float(args.wall_slip_length)
    )
    if slip_length < 0.0:
        raise ValueError("--wall-slip-length must be non-negative")
    cfg.actions.kinematic_boundary_slip_length = slip_length
    if getattr(cfg, "agent", None) is not None:
        cfg.agent.kinematic_boundary_slip_length = slip_length
    print(f"[Config] fixed wall slip length={slip_length:.6g} m")

    subgrid_coefficient = (
        cfg.actions.kinematic_boundary_subgrid_diffusion_coefficient
        if getattr(args, "wall_subgrid_coefficient", None) is None
        else float(args.wall_subgrid_coefficient)
    )
    if subgrid_coefficient < 0.0:
        raise ValueError("--wall-subgrid-coefficient must be non-negative")
    cfg.actions.kinematic_boundary_subgrid_diffusion_coefficient = (
        subgrid_coefficient
    )
    # Recompile nested action/scene settings into the runtime AgentCfg after
    # all CLI overrides, preserving the config class's canonical wiring path.
    cfg.__post_init__()
    print(
        "[Config] wall subgrid diffusion coefficient="
        f"{subgrid_coefficient:.6g}"
    )

    cfg.scene.renderer.render_particle = True
    cfg.scene.renderer.camera_pos = DEFAULT_CAMERA_POS
    cfg.scene.renderer.camera_lookat = DEFAULT_CAMERA_LOOKAT
    cfg.scene.renderer.fov = DEFAULT_CAMERA_FOV_DEG

    if args.camera_fov is not None:
        cfg.scene.renderer.fov = float(args.camera_fov)

    if args.camera_pos is not None:
        cfg.scene.renderer.camera_pos = tuple(float(v) for v in args.camera_pos)
    if args.camera_lookat is not None:
        cfg.scene.renderer.camera_lookat = tuple(float(v) for v in args.camera_lookat)

    if args.topdown_camera:
        lookat = np.asarray(
            cfg.scene.renderer.camera_lookat
            if cfg.scene.renderer.camera_lookat is not None
            else cfg.actions.init_pos,
            dtype=np.float32,
        )
        lookat[0] = cfg.actions.init_pos[0]
        lookat[2] = cfg.actions.init_pos[2]
        camera_pos = lookat.copy()
        camera_pos[1] = lookat[1] + float(args.camera_height)
        # Avoid exactly vertical camera basis degeneracy in some GL backends.
        camera_pos[2] += 1e-4
        cfg.scene.renderer.camera_lookat = tuple(float(v) for v in lookat)
        cfg.scene.renderer.camera_pos = tuple(float(v) for v in camera_pos)
        print(
            "[Config] topdown camera "
            f"pos={cfg.scene.renderer.camera_pos}, lookat={cfg.scene.renderer.camera_lookat}"
        )

    return cfg


def seconds_to_decision_steps(env, seconds):
    sim = env.taichi_env.simulator
    decision_dt = sim.dt * sim.n_substeps * env.decimation
    return max(0, int(math.ceil(float(seconds) / decision_dt)))


def done_any(terminated, truncated):
    return bool((terminated | truncated).any().item())


def safety_cap_reached(total_steps, max_total_steps):
    return max_total_steps is not None and total_steps >= max_total_steps


def build_yaw_action(cfg, omega, clip_action):
    omega = float(omega)
    yaw_scale = float(cfg.actions.action_scale_v[5])
    if abs(yaw_scale) < 1e-9:
        raise ValueError(f"Yaw action scale is zero: action_scale_v={cfg.actions.action_scale_v}")

    normalized = omega / yaw_scale
    if abs(normalized) > 1.0:
        message = (
            f"Requested omega={omega} rad/s needs normalized yaw action "
            f"{normalized:.3f}, outside [-1, 1]. Maximum is "
            f"{abs(yaw_scale):.3f} rad/s."
        )
        if not clip_action:
            raise ValueError(message + " Use --clip-action to clamp it.")
        print(f"[Warning] {message} Clipping.")
        normalized = float(np.clip(normalized, -1.0, 1.0))

    action = np.zeros((1, int(cfg.actions.action_dim)), dtype=np.float32)
    action[0, 5] = np.float32(normalized)
    return action, normalized


def save_video(env, args):
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    if not hasattr(base_env, "get_video_frames"):
        return

    frames = base_env.get_video_frames()
    if not frames:
        print("[Video] no frames captured")
        return

    if hasattr(base_env, "stop_video_recording"):
        base_env.stop_video_recording()

    if args.output:
        output_path = Path(args.output).expanduser()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path.home() / f"pour_constant_spin_{args.material.upper()}_{timestamp}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    first = np.asarray(frames[0])
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.video_fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_path}")

    for frame in frames:
        frame = np.asarray(frame)
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2BGR)
        writer.write(frame)
    writer.release()
    print(f"[Video] saved {len(frames)} frames -> {output_path}")


def print_gl_camera_params(env):
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    renderer = getattr(getattr(base_env, "taichi_env", None), "renderer", None)
    if renderer is None:
        print("[Camera] GLRenderer is not available")
        return

    camera_pos = np.asarray(getattr(renderer, "camera_pos", np.zeros(3)), dtype=np.float64)
    camera_lookat = np.asarray(getattr(renderer, "camera_lookat", np.zeros(3)), dtype=np.float64)
    light_pos = np.asarray(getattr(renderer, "light_pos", np.zeros(3)), dtype=np.float64)
    light_lookat = np.asarray(getattr(renderer, "light_lookat", np.zeros(3)), dtype=np.float64)
    fov_rad = float(getattr(renderer, "fov", 0.0))
    camera_distance = float(np.linalg.norm(camera_pos - camera_lookat))

    print("[Camera] GLRenderer current view")
    print(f"  camera_pos (m) : {tuple(camera_pos)}")
    print(f"  lookat (m)     : {tuple(camera_lookat)}")
    print(f"  distance (m)   : {camera_distance:.6f}")
    print(f"  fov deg        : {np.degrees(fov_rad):.3f}")
    print(f"  light_pos sim  : {tuple(light_pos)}")
    print(f"  light_lookat sim: {tuple(light_lookat)}")


def print_liquid_height(env, label):
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    taichi_env = getattr(base_env, "taichi_env", None)
    if taichi_env is None or not getattr(taichi_env, "has_particles", False):
        print("[Liquid] no particles available")
        return

    x = np.asarray(taichi_env.get_x(env_ids=0))
    used = np.asarray(taichi_env.get_used(env_ids=0)).astype(bool)
    if x.ndim == 3:
        x = x[0]
    if used.ndim == 2:
        used = used[0]
    active = x[used]
    if active.size == 0:
        print("[Liquid] no active particles")
        return

    fluid_y_min = float(active[:, 1].min())
    fluid_y_max = float(active[:, 1].max())

    cup_bottom_y = None
    effectors = getattr(getattr(base_env, "agent", None), "effectors", [])
    effector = effectors[0] if effectors else None
    mesh = getattr(effector, "mesh", None) if effector is not None else None
    if mesh is not None and hasattr(mesh, "update_vertices") and hasattr(mesh, "get_vertices_np"):
        mesh.update_vertices(env_ids=[0])
        vertices = np.asarray(mesh.get_vertices_np(env_id=0), dtype=np.float64)
        if vertices.size:
            cup_bottom_y = float(vertices[:, 1].min())

    print(f"[Liquid] {label}")
    print(f"  active particles       : {len(active)}")
    print(f"  fluid y min/max        : {fluid_y_min:.6f} / {fluid_y_max:.6f} m")
    print(f"  particle span          : {(fluid_y_max - fluid_y_min):.6f} m")
    if cup_bottom_y is not None:
        print(f"  agent mesh bottom      : {cup_bottom_y:.6f} m")
        print(f"  fluid top - bottom     : {(fluid_y_max - cup_bottom_y):.6f} m")
    else:
        print("  agent mesh bottom      : unavailable")


def print_liquid_dynamics(env, label):
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    taichi_env = getattr(base_env, "taichi_env", None)
    simulator = getattr(taichi_env, "simulator", None)
    if simulator is None or not getattr(taichi_env, "has_particles", False):
        return

    velocities = np.asarray(simulator.get_v(env_ids=0))
    used = np.asarray(taichi_env.get_used(env_ids=0)).astype(bool)
    if velocities.ndim == 3:
        velocities = velocities[0]
    if used.ndim == 2:
        used = used[0]
    active_v = velocities[used]
    if active_v.size == 0:
        return

    speeds = np.linalg.norm(active_v, axis=1)
    center_velocity = active_v.mean(axis=0)
    diagnostics = simulator.get_material_diagnostics(env_ids=0)
    shear_rate = np.asarray(diagnostics["last_shear_rate"])[0][used]
    mu_eff = np.asarray(diagnostics["last_mu_eff_capped"])[0][used]

    print(f"[Dynamics] {label}")
    print(
        "  speed mean/p95/max     : "
        f"{speeds.mean():.6f} / {np.percentile(speeds, 95):.6f} / "
        f"{speeds.max():.6f} m/s"
    )
    print(
        "  center velocity        : "
        f"({center_velocity[0]:.6f}, {center_velocity[1]:.6f}, "
        f"{center_velocity[2]:.6f}) m/s"
    )
    print(
        "  shear rate p50/p95     : "
        f"{np.percentile(shear_rate, 50):.6f} / "
        f"{np.percentile(shear_rate, 95):.6f} 1/s"
    )
    print(
        "  effective mu p50/p95   : "
        f"{np.percentile(mu_eff, 50):.6f} / "
        f"{np.percentile(mu_eff, 95):.6f} Pa*s"
    )


def _rotate_vectors_by_quaternion(vectors, quat):
    qvec = np.asarray(quat[1:], dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    uv = np.cross(np.broadcast_to(qvec, vectors.shape), vectors)
    uuv = np.cross(np.broadcast_to(qvec, vectors.shape), uv)
    return vectors + 2.0 * (float(quat[0]) * uv + uuv)


def _rim_plane_crossing_radius(previous_local_x, local_x, rim_y):
    previous_local_x = np.asarray(previous_local_x, dtype=np.float64)
    local_x = np.asarray(local_x, dtype=np.float64)
    delta_y = local_x[:, 1] - previous_local_x[:, 1]
    fraction = np.divide(
        float(rim_y) - previous_local_x[:, 1],
        delta_y,
        out=np.zeros_like(delta_y),
        where=np.abs(delta_y) > 1.0e-12,
    )
    fraction = np.clip(fraction, 0.0, 1.0)
    crossing_x = previous_local_x + fraction[:, None] * (
        local_x - previous_local_x
    )
    return np.linalg.norm(crossing_x[:, [0, 2]], axis=1)


class RimExitDiagnostics:
    """Track first outward crossings of the mesh-fitted cup rim plane."""

    def __init__(self, env):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.simulator = self.env.taichi_env.simulator
        self.boundary = self.simulator.kinematic_boundary
        self.effector = self.env.agent.effectors[0]
        self.exited = np.zeros(self.simulator.n_particles, dtype=bool)
        self.previous_local_x = np.full(
            (self.simulator.n_particles, 3), np.nan
        )
        self.records = []
        self.initial_active_count = int(self._particle_state()[2].sum())
        self.sample(0.0, record_crossings=False)

    def _particle_state(self):
        x = np.asarray(self.env.taichi_env.get_x(env_ids=0))
        v = np.asarray(self.simulator.get_v(env_ids=0))
        used = np.asarray(self.env.taichi_env.get_used(env_ids=0)).astype(bool)
        if x.ndim == 3:
            x = x[0]
        if v.ndim == 3:
            v = v[0]
        if used.ndim == 2:
            used = used[0]
        return x, v, used

    def sample(self, elapsed_seconds, record_crossings=True):
        x, v, used = self._particle_state()
        effector_state = self.effector.get_state(env_ids=0, device="cpu").numpy()
        cup_pos = np.asarray(effector_state[:3], dtype=np.float64)
        quat = np.asarray(effector_state[3:7], dtype=np.float64)
        inverse_quat = quat.copy()
        inverse_quat[1:] *= -1.0
        local_x = _rotate_vectors_by_quaternion(x - cup_pos, inverse_quat)

        linear_v = np.asarray(self.effector.v.to_numpy()[0], dtype=np.float64)
        angular_v = np.asarray(self.effector.w.to_numpy()[0], dtype=np.float64)
        wall_v = linear_v + np.cross(
            np.broadcast_to(angular_v, x.shape), x - cup_pos
        )
        relative_v = v - wall_v
        top_normal = _rotate_vectors_by_quaternion(
            np.array([[0.0, 1.0, 0.0]], dtype=np.float64), quat
        )[0]
        outward_speed = relative_v @ top_normal

        was_below_rim = self.previous_local_x[:, 1] <= self.boundary.y_max
        now_above_rim = local_x[:, 1] > self.boundary.y_max
        crossing_radius = _rim_plane_crossing_radius(
            self.previous_local_x, local_x, self.boundary.y_max
        )
        crossed_opening = crossing_radius <= (
            self.boundary.top_radius + self.simulator.dx
        )
        crossings = (
            used
            & ~self.exited
            & was_below_rim
            & now_above_rim
            & crossed_opening
            & (outward_speed > 0.0)
        )

        if record_crossings and np.any(crossings):
            horizontal_speed = np.linalg.norm(v[crossings][:, [0, 2]], axis=1)
            relative_horizontal_speed = np.linalg.norm(
                relative_v[crossings][:, [0, 2]], axis=1
            )
            self.records.append({
                "count": int(crossings.sum()),
                "time": float(elapsed_seconds),
                "velocity": v[crossings].astype(np.float64),
                "horizontal_speed": horizontal_speed,
                "relative_horizontal_speed": relative_horizontal_speed,
                "outward_speed": outward_speed[crossings],
            })
            self.exited[crossings] = True

        self.previous_local_x[used] = local_x[used]

    def print_summary(self):
        if not self.records:
            print("[Rim exits] no outward first-crossing events detected")
            return

        velocity = np.concatenate([record["velocity"] for record in self.records])
        horizontal = np.concatenate([
            record["horizontal_speed"] for record in self.records
        ])
        relative_horizontal = np.concatenate([
            record["relative_horizontal_speed"] for record in self.records
        ])
        outward = np.concatenate([record["outward_speed"] for record in self.records])
        downward = np.maximum(-velocity[:, 1], 0.0)
        print("[Rim exits] first outward crossings")
        print(f"  particles                 : {len(velocity)}")
        print(f"  first exit time           : {self.records[0]['time']:.6f} s")
        cumulative_count = 0
        half_exit_time = None
        half_count = int(np.ceil(0.5 * self.initial_active_count))
        for record in self.records:
            cumulative_count += record["count"]
            if cumulative_count >= half_count:
                half_exit_time = record["time"]
                break
        if half_exit_time is None:
            print("  50% exit time             : not reached")
        else:
            print(f"  50% exit time             : {half_exit_time:.6f} s")
        print(
            "  world velocity mean       : "
            f"({velocity[:, 0].mean():.6f}, {velocity[:, 1].mean():.6f}, "
            f"{velocity[:, 2].mean():.6f}) m/s"
        )
        print(
            "  horizontal speed p50/p95  : "
            f"{np.percentile(horizontal, 50):.6f} / "
            f"{np.percentile(horizontal, 95):.6f} m/s"
        )
        print(
            "  relative horiz. p50/p95   : "
            f"{np.percentile(relative_horizontal, 50):.6f} / "
            f"{np.percentile(relative_horizontal, 95):.6f} m/s"
        )
        print(
            "  outward speed p50/p95     : "
            f"{np.percentile(outward, 50):.6f} / "
            f"{np.percentile(outward, 95):.6f} m/s"
        )
        print(
            "  horizontal/downward p50   : "
            f"{np.median(horizontal / np.maximum(downward, 1.0e-6)):.6f}"
        )

    def print_wall_residue(self):
        mesh = self.effector.mesh
        if not getattr(mesh, "has_dynamics", False):
            print("[Wall residue] dynamic mesh SDF is unavailable")
            return

        x, _, used = self._particle_state()
        effector_state = self.effector.get_state(env_ids=0, device="cpu").numpy()
        cup_pos = np.asarray(effector_state[:3], dtype=np.float64)
        quat = np.asarray(effector_state[3:7], dtype=np.float64)
        inverse_quat = quat.copy()
        inverse_quat[1:] *= -1.0
        local_x = _rotate_vectors_by_quaternion(x - cup_pos, inverse_quat)

        homogeneous = np.concatenate(
            [local_x, np.ones((len(local_x), 1), dtype=np.float64)], axis=1
        )
        mesh_to_voxels = np.asarray(mesh.T_mesh_to_voxels_np, dtype=np.float64)
        voxel_x = (mesh_to_voxels @ homogeneous.T).T[:, :3]
        phi = map_coordinates(
            np.asarray(mesh.sdf_voxels_np),
            voxel_x.T,
            order=1,
            mode="constant",
            cval=1.0,
        )

        inside_cavity = self.boundary.inside_fitted_cavity_np(local_x)
        near_surface = used & (phi >= 0.0) & (phi <= self.simulator.dx)
        outer_residue = near_surface & ~inside_cavity
        active_count = max(int(used.sum()), 1)
        print("[Wall residue] particles within one dx of agent cup")
        print(
            f"  all surfaces              : {int(near_surface.sum())} "
            f"({near_surface.sum() / active_count:.4%})"
        )
        print(
            f"  lip/outer surface         : {int(outer_residue.sum())} "
            f"({outer_residue.sum() / active_count:.4%})"
        )


def wait_for_space_start(env, args):
    if not args.wait_space_start:
        print_gl_camera_params(env)
        return
    if args.headless:
        print("[Start] --wait-space-start ignored in headless mode")
        print_gl_camera_params(env)
        return

    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    renderer = base_env.taichi_env.renderer
    print("[Start] Adjust the FluidLab camera if needed, then press Space to start.")
    print("[Start] Press ESC or q to abort.")
    while True:
        base_env.render("human")
        key = int(getattr(renderer, "last_key", -1)) & 0xFF
        if key == 32:
            print_gl_camera_params(env)
            return
        if key in (27, ord("q")):
            raise KeyboardInterrupt


def step_without_auto_reset(env, action, check_terminations=True):
    """One decision step copied from RheoEnvBase.step, stopping before auto-reset."""
    if isinstance(action, np.ndarray):
        action_t = torch.from_numpy(action).to(dtype=torch.float32, device=env.device)
    else:
        action_t = action.to(dtype=torch.float32, device=env.device)

    if action_t.dim() == 1:
        action_t = action_t.unsqueeze(0)

    action_t, invalid_action_mask = env._prepare_action(action_t)
    action_t = env._clip_action_at_boundary(action_t)

    if env._last_actions_tensor is None:
        env._last_actions_tensor = torch.zeros(
            (env.num_envs, action_t.shape[-1]), dtype=torch.float32, device=env.device
        )
    env._last_actions_tensor.copy_(action_t)

    for _ in range(env.decimation):
        env.taichi_env.step(action_t)
        if env.render_mode == "human":
            env._render_and_maybe_capture()

    env._cached_rl_state = env.taichi_env.simulator.get_rl_state(device=env.device)
    invalid_physics_mask = env._get_invalid_physics_mask(env._cached_rl_state)
    if invalid_physics_mask.any():
        env._sanitize_invalid_physics_state(env._cached_rl_state, invalid_physics_mask)
    obs = env._get_obs()
    # This diagnostic rollout does not consume rewards. Avoid constructing
    # optional reward backends such as geomloss on every manual step.
    env._reward_buffer.zero_()
    env._cached_rl_state = None

    env._env_step_counters += 1
    env._on_step_update()

    if env._rollout_length is not None:
        env._rollout_step_counter += 1
        if env._rollout_step_counter >= env._rollout_length:
            env._rollout_step_counter = 0
            env._rollouts_since_pool_refresh += 1

    if not check_terminations:
        env._terminated_buffer.zero_()
        env._truncated_buffer.zero_()
    elif env._termination_terms:
        terminated, truncated = env.check_terminations()
        env._terminated_buffer.copy_(terminated)
        env._truncated_buffer.copy_(truncated)
    else:
        effective_steps = env._effective_episode_length // env.decimation
        env._terminated_buffer[:, 0] = env._env_step_counters >= effective_steps
        env._truncated_buffer.zero_()

    nonfinite_reward_mask = ~torch.isfinite(env._reward_buffer).squeeze(-1)
    invalid_env_mask = invalid_action_mask | invalid_physics_mask | nonfinite_reward_mask
    if invalid_env_mask.any():
        env._reward_buffer[invalid_env_mask] = 0.0
        action_failure_mask = invalid_action_mask | nonfinite_reward_mask
        env._reward_buffer[action_failure_mask] = -1000.0
        if check_terminations:
            env._terminated_buffer[invalid_env_mask] = True

    info = {}
    done_mask = (env._terminated_buffer | env._truncated_buffer).squeeze(-1)
    if done_mask.any():
        done_env_ids = done_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        if isinstance(done_env_ids, int):
            done_env_ids = [done_env_ids]
        env._on_step_pre_reset(done_env_ids, done_mask, invalid_env_mask)
        info["done_envs"] = done_env_ids
    if invalid_env_mask.any():
        info["invalid_envs"] = (
            invalid_env_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        )

    env._on_step_build_info(info, [], done_mask if done_mask.any() else None)
    return obs, env._reward_buffer, env._terminated_buffer, env._truncated_buffer, info


def main():
    args = parse_args()
    if args.video and args.headless:
        print("[Headless] --headless takes precedence; disabling --video")
        args.video = False
    if args.post_duration_seconds is not None and args.post_duration_seconds < 0:
        raise ValueError("--post-duration-seconds must be non-negative")

    set_random_seed(args.seed)
    set_headless_mode(args.headless)
    init_taichi(num_envs=1)

    import rheo_env  # noqa: F401

    cfg = configure_cfg(args)
    render_mode = "human" if args.video or not args.headless else None
    env = gym.make(
        "Pouring-v0",
        cfg=cfg,
        render_mode=render_mode,
        num_envs=1,
        seed=args.seed,
        device=args.device,
        material=args.material,
        renderer_type=None if args.headless else args.renderer_type,
    )

    video_saved = False
    try:
        base_env = env.unwrapped if hasattr(env, "unwrapped") else env
        base_env.taichi_env.simulator.material_diagnostics_enabled = True
        obs, info = env.reset()
        rim_diagnostics = RimExitDiagnostics(base_env)

        print_liquid_height(env, "initial height")
        wait_for_space_start(env, args)

        if args.video:
            base_env.start_video_recording(fps=args.video_fps, speed=args.video_speed)

        action, yaw_action = build_yaw_action(cfg, args.omega, args.clip_action)
        zero_action = np.zeros_like(action)
        settle_steps = seconds_to_decision_steps(base_env, args.settle_seconds)
        spin_steps = seconds_to_decision_steps(base_env, args.duration)
        post_duration_steps = (
            None if args.post_duration_seconds is None
            else seconds_to_decision_steps(base_env, args.post_duration_seconds)
        )
        ignore_terminations = post_duration_steps is not None
        max_total_steps = (
            None if args.max_seconds is None
            else seconds_to_decision_steps(base_env, args.max_seconds)
        )
        video_total_steps = (
            None if args.video_seconds is None
            else seconds_to_decision_steps(base_env, args.video_seconds)
        )

        agent_pos = tuple(np.asarray(cfg.actions.init_pos))
        target_pos = tuple(np.asarray(cfg.scene.statics[0].pos))
        print("[Run]")
        print(f"  material      : {args.material}")
        print(f"  agent pos (m) : ({agent_pos[0]:.4f}, {agent_pos[1]:.4f}, {agent_pos[2]:.4f})")
        print(f"  target pos (m): ({target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f})")
        print(f"  omega         : {args.omega:.4f} rad/s")
        print(
            "  wall slip len : "
            f"{cfg.actions.kinematic_boundary_slip_length:.6g} m"
        )
        print(
            "  wall subgrid C: "
            f"{cfg.actions.kinematic_boundary_subgrid_diffusion_coefficient:.6g}"
        )
        print("  render mode   : particle")
        print(f"  yaw action    : {yaw_action:.4f}")
        print(f"  settle/spin decision steps: {settle_steps} / {spin_steps}")
        if post_duration_steps is not None:
            print(
                f"  post-duration hold: {args.post_duration_seconds:.4f}s "
                f"({post_duration_steps} decision steps)"
            )
            print("  termination   : ignored")
        if video_total_steps is not None:
            print(f"  video stop    : {args.video_seconds:.4f}s ({video_total_steps} decision steps)")
        if post_duration_steps is None:
            print(f"  stop condition : episode done"
                  f"{'' if max_total_steps is None else f' (safety cap {max_total_steps} total steps)'}")
        else:
            fixed_steps = settle_steps + spin_steps + post_duration_steps
            print(f"  stop condition : fixed duration ({fixed_steps} total decision steps)"
                  f"{'' if max_total_steps is None else f' (safety cap {max_total_steps} total steps)'}")

        total_steps = 0
        for _ in range(settle_steps):
            if safety_cap_reached(total_steps, max_total_steps):
                print(f"[Stop] safety cap reached after {total_steps} total decision steps")
                if args.video:
                    save_video(env, args)
                    video_saved = True
                return
            _, _, terminated, truncated, _ = step_without_auto_reset(
                base_env, zero_action, check_terminations=not ignore_terminations
            )
            total_steps += 1
            rim_diagnostics.sample(
                total_steps * base_env.taichi_env.simulator.simulator_step_time
                * base_env.decimation
            )
            if safety_cap_reached(total_steps, max_total_steps):
                print(f"[Stop] safety cap reached after {total_steps} total decision steps")
                if args.video:
                    save_video(env, args)
                    video_saved = True
                return
            if video_total_steps is not None and total_steps >= video_total_steps:
                print(f"[Video] requested duration reached after {total_steps} total decision steps")
                if args.video:
                    save_video(env, args)
                    video_saved = True
                return
            if not ignore_terminations and done_any(terminated, truncated):
                print("[Done] episode ended during settle")
                if args.video:
                    save_video(env, args)
                    video_saved = True
                return

        print_liquid_height(env, "after settle")
        print_liquid_dynamics(env, "after settle")

        spin_step = 0
        while spin_step < spin_steps:
            _, _, terminated, truncated, info = step_without_auto_reset(
                base_env, action, check_terminations=not ignore_terminations
            )
            spin_step += 1
            total_steps += 1
            rim_diagnostics.sample(
                total_steps * base_env.taichi_env.simulator.simulator_step_time
                * base_env.decimation
            )
            if video_total_steps is not None and total_steps >= video_total_steps:
                print(f"[Video] requested duration reached after {total_steps} total decision steps")
                break
            if not ignore_terminations and done_any(terminated, truncated):
                reason = "terminated" if bool(terminated.any().item()) else "truncated"
                print(f"[Done] {reason} after {spin_step} spin decision steps")
                break
            if safety_cap_reached(total_steps, max_total_steps):
                print(f"[Stop] safety cap reached after {total_steps} total decision steps")
                break
        else:
            hold_target_steps = post_duration_steps
            if hold_target_steps is None:
                print(f"[Spin] completed {spin_step} spin decision steps; holding zero action until done")
            else:
                print(
                    f"[Spin] completed {spin_step} spin decision steps; "
                    f"holding zero action for {hold_target_steps} decision steps"
                )
            hold_step = 0
            while True:
                if hold_target_steps is not None and hold_step >= hold_target_steps:
                    print(f"[Stop] fixed post-duration completed after {total_steps} total decision steps")
                    break
                _, _, terminated, truncated, info = step_without_auto_reset(
                    base_env, zero_action, check_terminations=not ignore_terminations
                )
                hold_step += 1
                total_steps += 1
                rim_diagnostics.sample(
                    total_steps * base_env.taichi_env.simulator.simulator_step_time
                    * base_env.decimation
                )
                if video_total_steps is not None and total_steps >= video_total_steps:
                    print(f"[Video] requested duration reached after {total_steps} total decision steps")
                    break
                if not ignore_terminations and done_any(terminated, truncated):
                    reason = "terminated" if bool(terminated.any().item()) else "truncated"
                    print(f"[Done] {reason} after {hold_step} post-spin hold decision steps")
                    break
                if safety_cap_reached(total_steps, max_total_steps):
                    print(f"[Stop] safety cap reached after {total_steps} total decision steps")
                    break

        print_liquid_dynamics(env, "final")
        rim_diagnostics.print_summary()
        rim_diagnostics.print_wall_residue()
        if args.video:
            save_video(env, args)
            video_saved = True

    except KeyboardInterrupt:
        print("\n[Interrupt] Ctrl+C received")
        if args.video and not video_saved:
            save_video(env, args)
            video_saved = True

    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
