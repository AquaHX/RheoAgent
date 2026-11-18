#!/usr/bin/env python3
# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""交互式生成 Pour 任务的初始粒子分布（键盘手动控制）

直接复用已经写好的 Pouring 环境（PouringEnv / PouringEnvCfg），不重新定义场景：
agent 杯子、静态目标杯、边界、渲染器全部沿用 pour 训练配置，只做两件事——
  1) 把流体换成一个 nowhere 粒子池（可注入），
  2) 关闭 reset 随机化与终止条件（交互时不被 auto-reset 冲掉粒子）。

工作流程：
  1. 启动后 agent 杯子直立静止在 init_pos，杯内为空。
  2. 按 SPACE 在 agent 杯口正上方持续滴水（每决策步释放若干粒子）。
  3. 流体自然落入杯中、堆积、稳定 —— 由用户判断时机。
  4. 按 S 立即读取当前所有活跃粒子，过滤掉溅出杯外的，
     归一化（相对 agent 杯子位置，与 PouringEnv 的 agent_relative 约定一致）
     后保存到 pour_target.npz。
  5. 按 ESC 退出不保存。

应用：PouringEnv.setup_bodies 以 from_file + agent_relative=True 加载该文件，
      world = particles + agent_pos，因此这里保存 particles = world - agent_pos。

用法：
    python script/generate_pour_target.py
    python script/generate_pour_target.py --material HONEY --pool 3000
    python script/generate_pour_target.py --no-render --fill 1000
"""

import sys
import argparse
import time
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "source"))

import rheo_env  # noqa: F401 — triggers gym registration
from rheo.macros import WATER, HONEY, YOGURT, CORNSTARCH, BLOOD, TOOTHPASTE
from rheo.boundaries import KinematicBoundary
import rheo.utils.geom as geom_utils
from rheo_env.pouring import PouringEnv, PouringEnvCfg

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


MATERIAL_MAP = {
    "WATER": WATER, "HONEY": HONEY, "YOGURT": YOGURT,
    "CORNSTARCH": CORNSTARCH, "BLOOD": BLOOD, "TOOTHPASTE": TOOTHPASTE,
}

COLLIDER_NUMERICAL_TOLERANCE = 1e-5


def ml_to_m3(volume_ml: float) -> float:
    return float(volume_ml) / 1e6


def particle_count_for_volume(volume_m3: float, particle_volume_m3: float) -> int:
    if volume_m3 <= 0.0 or particle_volume_m3 <= 0.0:
        raise ValueError("volume and particle volume must be positive")
    return max(1, int(np.floor(volume_m3 / particle_volume_m3 + 0.5)))


def frustum_volume_at_height(height, bottom_radius, top_radius, cup_height):
    height = float(np.clip(height, 0.0, cup_height))
    radius = bottom_radius + (top_radius - bottom_radius) * height / cup_height
    return np.pi * height * (
        bottom_radius * bottom_radius + bottom_radius * radius + radius * radius
    ) / 3.0


def frustum_height_for_volume(volume, bottom_radius, top_radius, cup_height):
    capacity = frustum_volume_at_height(cup_height, bottom_radius, top_radius, cup_height)
    if volume > capacity + 1e-12:
        raise ValueError(f"requested volume {volume:.8f} m^3 exceeds cup capacity {capacity:.8f} m^3")
    lower, upper = 0.0, float(cup_height)
    for _ in range(64):
        middle = 0.5 * (lower + upper)
        if frustum_volume_at_height(middle, bottom_radius, top_radius, cup_height) < volume:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def sample_frustum_particles_for_volume(
    center_xz, bottom_y, bottom_radius, top_radius, cup_height,
    volume_m3, particle_volume_m3,
):
    particle_count = particle_count_for_volume(volume_m3, particle_volume_m3)
    # Keep the geometric lattice spacing equal to the MPM reference particle
    # size.  Compressing the lattice to fit an integer count creates a
    # different physical rest density and causes an avoidable settling burst
    # when P2G is first executed.
    nominal_spacing = float(particle_volume_m3) ** (1.0 / 3.0)
    fill_height = frustum_height_for_volume(
        particle_count * float(particle_volume_m3),
        bottom_radius, top_radius, cup_height,
    )
    radius_slope = (top_radius - bottom_radius) / cup_height
    layer_count = max(1, int(np.ceil(fill_height / nominal_spacing)))

    def build_layers(phase: int):
        layers = []
        total = 0
        for layer in range(layer_count):
            # Keep all bulk layers at the MPM spacing.  Only a final partial
            # layer may be clamped to the analytic free surface.
            height = min((layer + 0.5) * nominal_spacing, fill_height)
            radius = bottom_radius + radius_slope * height
            radius = max(0.0, radius - COLLIDER_NUMERICAL_TOLERANCE)
            offset_x = 0.5 * nominal_spacing if (layer + phase) % 2 else 0.0
            offset_z = 0.5 * nominal_spacing if ((layer // 2 + phase) % 2) else 0.0
            axis = np.arange(-radius, radius + 0.5 * nominal_spacing, nominal_spacing)
            points = [
                (
                    float(center_xz[0]) + x_local,
                    float(bottom_y) + height,
                    float(center_xz[1]) + z_local,
                )
                for x_local in axis + offset_x
                for z_local in axis + offset_z
                if x_local * x_local + z_local * z_local <= radius * radius
            ]
            layers.append(np.asarray(points, dtype=np.float64))
            total += len(points)
        return layers, total

    # The checkerboard phase changes only which lattice sites are available at
    # the rim.  Pick the least over-complete phase, without changing spacing.
    candidates = [build_layers(phase) for phase in range(4)]
    completed_layers, total_sites = min(
        (result for result in candidates if result[1] >= particle_count),
        key=lambda result: result[1],
        default=([], 0),
    )
    if total_sites < particle_count:
        raise ValueError(
            f"Requested {particle_count} particles do not fit in the cup lattice; "
            f"only {total_sites} sites are available."
        )

    # Keep complete lower layers.  If the analytic volume ends in the middle
    # of a layer, retain a compact disk at the free surface instead of making
    # holes throughout the bulk.
    selected_layers = []
    remaining = particle_count
    for layer in completed_layers:
        if remaining >= len(layer):
            selected_layers.append(layer)
            remaining -= len(layer)
            continue
        local = layer[:, [0, 2]] - np.asarray(center_xz, dtype=np.float64)
        radius2 = np.sum(local * local, axis=1)
        angle = np.mod(np.arctan2(local[:, 1], local[:, 0]), 2.0 * np.pi)
        order = np.lexsort((angle, radius2))
        selected_layers.append(layer[order[:remaining]])
        remaining = 0
        break
    particles = np.concatenate(selected_layers, axis=0)
    return particles.astype(np.float32), float(fill_height)


def build_preview_boundary(env):
    actions = env.cfg.actions
    simulator = env.taichi_env.simulator
    return KinematicBoundary(
        mesh=env.agent.effectors[0].mesh,
        dx=simulator.dx,
        geometry=actions.kinematic_boundary_geometry,
        friction_model=actions.kinematic_boundary_friction_model,
        slip_length=actions.kinematic_boundary_slip_length,
        subgrid_diffusion_coefficient=(
            actions.kinematic_boundary_subgrid_diffusion_coefficient
        ),
        contact_distance=actions.kinematic_boundary_contact_distance,
        interior_offset=actions.kinematic_boundary_interior_offset,
        timestep=simulator.dt,
    )


def resolve_cup_geometry(boundary, agent_pos):
    agent_pos = np.asarray(agent_pos, dtype=np.float32)
    return {
        "center_xz": agent_pos[[0, 2]].copy(),
        "bottom_y": float(agent_pos[1] + boundary.y_min),
        "rim_y": float(agent_pos[1] + boundary.y_max),
        "bottom_radius": float(boundary.bottom_radius),
        "top_radius": float(boundary.top_radius),
        "height": float(boundary.height),
    }


def filter_local_particles_in_cup(local_particles, boundary, keep_radius=None,
                                  margin=COLLIDER_NUMERICAL_TOLERANCE):
    local_particles = np.asarray(local_particles, dtype=np.float32)
    radial_distance = np.linalg.norm(local_particles[:, [0, 2]], axis=1)
    local_y = local_particles[:, 1]
    radial_limit = boundary.bottom_radius + boundary.radius_slope * np.clip(
        local_y - boundary.y_min, 0.0, boundary.height
    )
    if keep_radius is not None:
        radial_limit = np.minimum(radial_limit, float(keep_radius))
    return (
        (radial_distance <= radial_limit + margin)
        & (local_y >= boundary.y_min - margin)
        & (local_y <= boundary.y_max + margin)
    )


def world_to_cup_local(points, position, quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    quaternion_norm = np.linalg.norm(quaternion)
    if quaternion_norm <= 0.0:
        raise ValueError("cup quaternion must be non-zero")
    inverse_quaternion = quaternion / quaternion_norm
    inverse_quaternion = inverse_quaternion.copy()
    inverse_quaternion[1:] *= -1.0
    return geom_utils.transform_by_quat_np(
        np.asarray(points) - np.asarray(position), inverse_quaternion
    )


def set_agent_collider_friction(env, friction):
    mesh = env.agent.effectors[0].mesh
    if mesh is not None and hasattr(mesh, "set_friction"):
        mesh.set_friction(friction=float(friction))


# ─────────────────────────── Custom env subclass ───────────────────────────

class PourTargetGenEnv(PouringEnv):
    """Pouring 派生：单个 nowhere 粒子池，关闭 reset 随机化与终止条件。

    除流体来源外，场景（agent 杯 / 静态目标杯 / 边界 / 渲染器）完全沿用 PouringEnvCfg。
    """

    def __init__(self, *args, pool_size: int = 2000, fluid_mode: str = "drip",
                 target_volume_ml: float = 350.0,
                 cylinder_radius_fraction: float = 0.98,
                 cylinder_bottom_clearance: float = 0.0, **kwargs):
        self._pool_size = int(pool_size)
        self._fluid_mode = fluid_mode
        self._target_volume_ml = float(target_volume_ml)
        self._cylinder_radius_fraction = float(cylinder_radius_fraction)
        self._cylinder_bottom_clearance = float(cylinder_bottom_clearance)
        super().__init__(*args, **kwargs)

    def setup_bodies(self):
        """只创建一个 nowhere 粒子池，作为 spawn 来源（覆盖 from_file 加载）。"""
        material_name = self.material or "WATER"
        material_const = MATERIAL_MAP.get(material_name.upper(), WATER)
        if self._fluid_mode == "hydrostatic":
            agent_pos = np.asarray(self._agent_init_pos, dtype=np.float32)
            boundary = build_preview_boundary(self)
            particles, fill_height = sample_frustum_particles_for_volume(
                center_xz=(agent_pos[0], agent_pos[2]),
                bottom_y=agent_pos[1] + boundary.y_min,
                bottom_radius=boundary.bottom_radius,
                top_radius=boundary.top_radius,
                cup_height=boundary.height,
                volume_m3=ml_to_m3(self._target_volume_ml),
                particle_volume_m3=self.taichi_env.simulator.p_vol,
            )
            self.taichi_env.particle_bodies._add_body(
                "hydrostatic", particles, material=material_const, used=True
            )
            print(
                f"[流体] 按内杯圆台生成 {len(particles)} 粒子，"
                f"目标={self._target_volume_ml:.1f} ml，液位={fill_height * 100:.2f} cm"
            )
        elif self._fluid_mode == "cylinder":
            agent_pos = np.asarray(self._agent_init_pos, dtype=np.float32)
            boundary = build_preview_boundary(self)
            clearance = max(self._cylinder_bottom_clearance, 0.0)
            available_height = boundary.height - clearance
            radius = min(
                boundary.bottom_radius * self._cylinder_radius_fraction,
                boundary.bottom_radius,
            ) - COLLIDER_NUMERICAL_TOLERANCE
            if radius <= 0.0 or available_height <= 0.0:
                raise ValueError("cylinder does not fit inside the fitted cup interior")
            height = ml_to_m3(self._target_volume_ml) / (np.pi * radius * radius)
            if height > available_height:
                raise ValueError(
                    f"requested cylinder volume needs height {height:.6f} m, "
                    f"but only {available_height:.6f} m is available"
                )
            bottom_y = float(agent_pos[1] + boundary.y_min + clearance)
            center = (
                float(agent_pos[0]),
                bottom_y + 0.5 * height,
                float(agent_pos[2]),
            )
            self.taichi_env.add_body(
                type="cylinder", filling="random", center=center,
                height=height, radius=radius, material=material_const,
            )
            print(
                f"[流体] 从解析内杯底生成圆柱流体块 center={center}, "
                f"height={height:.6f}, radius={radius:.6f}, bottom={bottom_y:.6f} m"
            )
        else:
            self.taichi_env.add_body(
                type='nowhere', material=material_const, n_particles=self._pool_size,
            )
            print(f"[流体] 创建 {self._pool_size} 个 nowhere 粒子（按 SPACE 注入 agent 杯内）")

    def _randomize_on_reset(self, env_ids=None):
        """禁止所有随机化：agent 杯保持在 init_pos，粒子保持在 NOWHERE。"""
        return

    def check_terminations(self):
        """禁用终止，避免交互过程中 auto-reset 冲掉粒子。"""
        self._terminated_buffer.zero_()
        self._truncated_buffer.zero_()
        return self._terminated_buffer, self._truncated_buffer


# ─────────────────────────────── Faucet ────────────────────────────────────

class Faucet:
    """从 nowhere 粒子池中按需激活粒子，落到 nozzle 附近（向下初速度）。"""

    def __init__(self, env, nozzle_xyz, spawn_per_step: int, jitter_xz: float,
                 drop_v: float, max_spawn_per_substep: int = 1):
        self.env = env
        self.sim = env.taichi_env.simulator
        self.nozzle = np.asarray(nozzle_xyz, dtype=np.float32)
        self.spawn_per_step = int(spawn_per_step)
        self.jitter_xz = float(jitter_xz)
        self.drop_v = float(drop_v)
        self.max_spawn_per_substep = max(1, int(max_spawn_per_substep))
        self._env_ids = np.array([0], dtype=np.int32)
        self._n_particles = self.sim.n_particles
        self._spawned_total = 0

    def remaining(self) -> int:
        used = self.sim.get_used(env_ids=self._env_ids)[0]
        return int((used == 0).sum())

    def step(self, count: int = None) -> int:
        """激活最多 spawn_per_step 个粒子，返回本次激活数。"""
        state = self.sim.readframe(env_ids=self._env_ids)
        x = state['x']         # (1, N, 3)
        v = state['v']
        C = state['C']
        F = state['F']
        used = state['used']   # (1, N)

        inactive = np.where(used[0] == 0)[0]
        if inactive.size == 0:
            return 0

        requested = self.spawn_per_step if count is None else int(count)
        k = min(max(0, requested), inactive.size)
        if k == 0:
            return 0
        ids = inactive[:k]

        jitter = (np.random.rand(k, 3).astype(np.float32) - 0.5) * 2.0
        jitter[:, 0] *= self.jitter_xz
        jitter[:, 1] = 0.0
        jitter[:, 2] *= self.jitter_xz
        new_pos = self.nozzle[None, :] + jitter

        x[0, ids] = new_pos
        v[0, ids] = np.array([0.0, -self.drop_v, 0.0], dtype=np.float32)
        C[0, ids] = 0.0
        F[0, ids] = np.eye(3, dtype=np.float32)
        used[0, ids] = 1

        self.sim.setframe(x, v, C, F, used, env_ids=self._env_ids)
        self._spawned_total += k
        return k

    def spawn_bunch(self, count: int, radius: float, height: float,
                    y_offset: float, drop_v: float) -> int:
        state = self.sim.readframe(env_ids=self._env_ids)
        x, v, C, F, used = (state[name] for name in ("x", "v", "C", "F", "used"))
        inactive = np.where(used[0] == 0)[0]
        k = min(int(count), inactive.size)
        if k <= 0:
            return 0
        ids = inactive[:k]
        theta = np.random.rand(k).astype(np.float32) * (2.0 * np.pi)
        radius_samples = np.sqrt(np.random.rand(k).astype(np.float32)) * float(radius)
        new_pos = np.empty((k, 3), dtype=np.float32)
        new_pos[:, 0] = self.nozzle[0] + np.cos(theta) * radius_samples
        new_pos[:, 1] = self.nozzle[1] + y_offset + np.random.rand(k) * height
        new_pos[:, 2] = self.nozzle[2] + np.sin(theta) * radius_samples
        x[0, ids] = new_pos
        v[0, ids] = np.array([0.0, -float(drop_v), 0.0], dtype=np.float32)
        C[0, ids] = 0.0
        F[0, ids] = np.eye(3, dtype=np.float32)
        used[0, ids] = 1
        self.sim.setframe(x, v, C, F, used, env_ids=self._env_ids)
        self._spawned_total += k
        return k


def step_with_drip(env, action, faucet: Faucet, dripping=True,
                   render=False, max_spawned: int = None):
    planned_total = faucet.spawn_per_step if dripping else 0
    if max_spawned is not None:
        planned_total = min(planned_total, max(0, max_spawned - faucet._spawned_total))
    spawned = 0
    for step_index in range(env.decimation):
        planned_now = ((step_index + 1) * planned_total) // env.decimation
        planned_before = (step_index * planned_total) // env.decimation
        spawn_count = min(
            planned_now - planned_before,
            faucet.max_spawn_per_substep,
        )
        spawned += faucet.step(spawn_count)
        env.taichi_env.step(action)
    if render:
        env.render('human')
    return spawned


# ────────────────────────────── Save logic ─────────────────────────────────

def save_target(env, output_path: Path, material: str,
                keep_radius: float = None, margin: float = COLLIDER_NUMERICAL_TOLERANCE):
    """快照活跃粒子，过滤掉溅出 agent 杯外的，归一化（相对 agent 杯位置）后写 npz。"""
    sim = env.taichi_env.simulator
    state = sim.readframe(env_ids=np.array([0], dtype=np.int32))
    x = state['x'][0]
    used = state['used'][0]
    adaptive = x[used > 0]
    print(f"\n活跃粒子总数: {len(adaptive)}")
    if len(adaptive) == 0:
        print("[ERROR] 当前没有任何活跃粒子，无法保存。")
        return None

    effector = env.agent.effectors[0]
    agent_pos = effector.pos.to_numpy()[0].astype(np.float32)
    agent_quat = effector.quat.to_numpy()[0].astype(np.float32)
    boundary = env.taichi_env.simulator.kinematic_boundary or build_preview_boundary(env)
    local_active = world_to_cup_local(adaptive, agent_pos, agent_quat)
    surface_margin = max(
        float(margin),
        float(getattr(boundary, "cavity_contact_tolerance", 0.0)),
    )
    y_lo = boundary.y_min - surface_margin
    y_hi = boundary.y_max + surface_margin
    mask = filter_local_particles_in_cup(
        local_active, boundary, keep_radius, surface_margin
    )
    normalized = local_active[mask]
    print(f"落入 agent 杯内: {len(normalized)} / {len(adaptive)}  "
          f"(inner_bottom_local={y_lo:.4f}, rim_local={y_hi:.4f}, collider_offset="
          f"{boundary.interior_offset * 1000:.3f} mm)")
    if len(normalized) == 0:
        print("[ERROR] 没有粒子落入 agent 杯内，无法保存。")
        return None

    # 杯局部坐标与 PouringEnv 的 agent_relative 加载约定一致。
    print("归一化后（相对 agent 杯子）粒子位置范围:")
    print(f"  X: [{normalized[:,0].min():.4f}, {normalized[:,0].max():.4f}]")
    print(f"  Y: [{normalized[:,1].min():.4f}, {normalized[:,1].max():.4f}]")
    print(f"  Z: [{normalized[:,2].min():.4f}, {normalized[:,2].max():.4f}]")
    print(f"  质心: ({normalized.mean(0)[0]:.4f}, {normalized.mean(0)[1]:.4f}, {normalized.mean(0)[2]:.4f})")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        particles=normalized.astype(np.float32),     # PouringEnv.setup_bodies 读取此键
        reference_point=agent_pos.astype(np.float32),
        agent_pos=agent_pos.astype(np.float32),
        material=material,
        total_particles=np.int32(len(normalized)),
    )
    print(f"\n保存: {output_path}  ({len(normalized)} 粒子)")

    # 回读校验
    loaded = np.load(output_path)
    print(f"校验: keys={list(loaded.keys())}, particles={len(loaded['particles'])}")

    if HAS_MATPLOTLIB:
        try:
            _visualize(normalized, material, boundary.top_radius, output_path)
        except Exception as e:
            print(f"可视化失败: {e}")

    return normalized


def _visualize(particles, material, cup_radius, output_path: Path):
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121)
    sc = ax1.scatter(particles[:, 0], particles[:, 2], c=particles[:, 1],
                     cmap='viridis', s=4)
    ax1.add_patch(plt.Circle((0, 0), cup_radius, fill=False, color='red',
                             linestyle='--', label='cup outer radius'))
    ax1.set_xlabel('X (rel agent cup)'); ax1.set_ylabel('Z (rel agent cup)')
    ax1.set_title(f'Pour Initial Particles (Top) - {material} - {len(particles)} pts')
    ax1.set_aspect('equal'); ax1.grid(alpha=0.3); ax1.legend()
    plt.colorbar(sc, ax=ax1, label='Y (rel agent cup origin)')

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(particles[:, 0], particles[:, 1], particles[:, 2],
                c=particles[:, 1], cmap='viridis', s=3)
    ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
    ax2.set_title('3D View (relative to agent cup)')
    ax2.view_init(elev=20, azim=45)
    plt.tight_layout()

    img = output_path.with_name(output_path.stem + '_vis.png')
    plt.savefig(img, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"可视化: {img}")


# ─────────────────────────────── Config ────────────────────────────────────

def build_cfg(agent_pos, collider_interior_offset=None,
              grid_cell_size=None) -> PouringEnvCfg:
    """复用 PouringEnvCfg，仅关闭随机化并把 agent 杯固定直立、放宽其运动边界。

    注意：env_base.setup_agent 从 cfg.actions 读取，因此这里改 cfg.actions 即生效。
    """
    if grid_cell_size is not None and grid_cell_size <= 0.0:
        raise ValueError("grid cell size must be positive")
    cfg = PouringEnvCfg(
        **(
            {"mpm_grid_cell_size": float(grid_cell_size)}
            if grid_cell_size is not None
            else {}
        )
    )
    cfg.scene.randomize_target_pos = False
    cfg.actions.randomize_agent_pos = False
    cfg.domain_randomization.sampling_method = "fixed"

    cfg.actions.init_pos = tuple(float(v) for v in agent_pos)
    cfg.actions.init_euler = (0.0, 0.0, 0.0)          # 直立
    # 放宽 agent 边界，避免 init_pos 被 clamp（生成时 agent 静止，边界仅防越界）
    cfg.actions.boundary_lower = (0.1, 0.1, 0.1)
    cfg.actions.boundary_upper = (0.9, 0.9, 0.9)
    if collider_interior_offset is not None:
        if collider_interior_offset < 0.0:
            raise ValueError("collider interior offset must be non-negative")
        cfg.actions.kinematic_boundary_interior_offset = float(collider_interior_offset)
    cfg.max_episode_length = 1_000_000                # 足够长，配合禁用终止
    return cfg


# ─────────────────────────────── Main loop ─────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="交互式生成 Pour 初始粒子分布（SPACE 注入 agent 杯，复用 PouringEnv）"
    )
    parser.add_argument("--material", default="WATER", choices=list(MATERIAL_MAP.keys()))
    parser.add_argument("--agent-pos", type=float, nargs=3, default=[0.5, 0.55, 0.5],
                        help="agent 杯子位置（直立静止承接），默认 (0.5, 0.55, 0.5)")
    parser.add_argument("--pool", type=int, default=2000,
                        help="预分配 nowhere 粒子池大小，默认 2000")
    parser.add_argument("--spawn-per-step", type=int, default=8,
                        help="每决策步释放的粒子数（按住 SPACE 时），默认 8")
    parser.add_argument("--max-spawn-per-substep", type=int, default=1,
                        help="每个物理子步最多释放的粒子数，默认 1")
    parser.add_argument("--jitter-xz", type=float, default=0.025,
                        help="nozzle 处 XZ 抖动半宽 (m)，默认 0.025（落在杯口内）")
    parser.add_argument("--drop-v", type=float, default=0.5,
                        help="新粒子初始向下速度 m/s，默认 0.5")
    parser.add_argument("--nozzle-y-offset", type=float, default=0.08,
                        help="nozzle 高度 = 杯口 + 该偏移，默认 0.08 m")
    parser.add_argument("--keep-radius", type=float, default=None,
                        help="额外杯内过滤半径上限 (m)；默认使用解析圆台内壁")
    parser.add_argument("--fill", type=int, default=1000,
                        help="[--no-render] 自动注入到该粒子数后静止并保存，默认 1000")
    parser.add_argument("--settle-steps", type=int, default=300,
                        help="[--no-render] 注入完成后的静止步数，默认 300")
    parser.add_argument("--auto-mode", choices=("drip", "drop", "cylinder", "lattice", "hydrostatic"), default="drip",
                        help="drip=分物理步注入；drop=一次性粒子团；cylinder=从内杯底直接生成圆柱；lattice=按内杯圆台直接生成")
    parser.add_argument("--target-volume-ml", type=float, default=350.0,
                        help="lattice/hydrostatic 模式目标体积，默认 350 ml")
    parser.add_argument("--drop-radius", type=float, default=None,
                        help="drop 粒子团半径；默认=0.75*解析杯口内半径")
    parser.add_argument("--drop-height", type=float, default=0.08,
                        help="drop 粒子团高度 (m)，默认 0.08")
    parser.add_argument("--drop-y-offset", type=float, default=0.03,
                        help="drop 粒子团底部高于 nozzle 的距离 (m)，默认 0.03")
    parser.add_argument("--cylinder-radius-fraction", type=float, default=0.98,
                        help="cylinder 半径占解析内杯底半径比例，默认 0.98")
    parser.add_argument("--cylinder-bottom-clearance", type=float, default=0.0,
                        help="cylinder 底部高于解析内杯底的距离 (m)，默认 0")
    parser.add_argument("--collider-interior-offset", type=float, default=None,
                        help="覆盖解析杯内 collider offset（m）；默认使用 PouringEnvCfg")
    parser.add_argument("--collider-friction", type=float, default=0.0,
                        help="生成目标时杯内解析 collider 的摩擦系数，默认 0")
    parser.add_argument("--grid-cell-size", type=float, default=None,
                        help="覆盖 MPM 网格尺寸 (m)，用于可复现地生成 L1/L2")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.auto_mode in ("cylinder", "lattice", "hydrostatic") and not args.no_render:
        parser.error("cylinder/lattice/hydrostatic mode requires --no-render; it generates particles before interaction")

    # 无渲染模式：显式进入 headless，跳过 GL 渲染器初始化（否则无显示环境会崩溃）
    if args.no_render:
        from rheo.utils.misc import set_headless_mode
        set_headless_mode(True)

    agent_pos = np.array(args.agent_pos, dtype=np.float32)
    cfg = build_cfg(
        agent_pos,
        args.collider_interior_offset,
        args.grid_cell_size,
    )

    scale = cfg.actions.mesh_scale
    print(f"[Config] agent 杯位置 = {agent_pos.tolist()}  mesh_scale={tuple(scale)}")
    print(
        f"[Config] collider offset = "
        f"{cfg.actions.kinematic_boundary_interior_offset * 1000:.3f} mm"
    )

    output_path = (
        Path(args.output) if args.output
        else project_root / "source" / "rheo_asset" / "targets" / "pour_target.npz"
    )

    env = PourTargetGenEnv(
        cfg=cfg,
        render_mode=None if args.no_render else 'human',
        num_envs=1,
        material=args.material,
        pool_size=args.pool,
        fluid_mode=(
            "hydrostatic" if args.auto_mode in ("lattice", "hydrostatic")
            else "cylinder" if args.auto_mode == "cylinder"
            else "drip"
        ),
        target_volume_ml=args.target_volume_ml,
        cylinder_radius_fraction=args.cylinder_radius_fraction,
        cylinder_bottom_clearance=args.cylinder_bottom_clearance,
    )
    print("Reset ...")
    env.reset()
    set_agent_collider_friction(env, args.collider_friction)

    boundary = env.taichi_env.simulator.kinematic_boundary or build_preview_boundary(env)
    geometry = resolve_cup_geometry(boundary, agent_pos)
    cup_bottom_y = geometry["bottom_y"]
    cup_rim_y = geometry["rim_y"]
    nozzle = (
        float(geometry["center_xz"][0]),
        cup_rim_y + args.nozzle_y_offset,
        float(geometry["center_xz"][1]),
    )
    keep_radius = args.keep_radius
    print(
        f"[Config] 内杯底={cup_bottom_y:.6f} m, 杯口={cup_rim_y:.6f} m, "
        f"内半径={boundary.bottom_radius:.6f}->{boundary.top_radius:.6f} m"
    )
    print(f"[Config] nozzle={nozzle}, pool={args.pool}, keep_radius={keep_radius}")

    faucet = Faucet(
        env, nozzle, args.spawn_per_step, args.jitter_xz, args.drop_v,
        args.max_spawn_per_substep,
    )

    action_dim = env.action_space.shape[-1]
    zero_action = np.zeros((1, action_dim), dtype=np.float32)

    # ── 无渲染：自动注入到 --fill 个粒子，静止，保存 ──
    if args.no_render:
        if args.auto_mode == "drip":
            print(f"[no-render] 自动注入到 {args.fill} 个粒子，然后静止 {args.settle_steps} 步并保存")
            step = 0
            while faucet._spawned_total < args.fill and faucet.remaining() > 0:
                step_with_drip(env, zero_action, faucet, max_spawned=args.fill)
                step += 1
                if step % 50 == 0:
                    print(f"  step {step}, spawned={faucet._spawned_total}, pool_left={faucet.remaining()}")
        elif args.auto_mode == "drop":
            drop_radius = args.drop_radius if args.drop_radius is not None else 0.75 * boundary.top_radius
            spawned = faucet.spawn_bunch(
                args.fill, drop_radius, args.drop_height, args.drop_y_offset, args.drop_v
            )
            print(f"[no-render] drop 注入 {spawned} 粒子，半径={drop_radius:.4f} m")
        elif args.auto_mode in ("lattice", "hydrostatic"):
            print(
                f"[no-render] lattice {args.target_volume_ml:.1f} ml；"
                f"静置 {args.settle_steps} 步后保存"
            )
        else:
            print(
                f"[no-render] cylinder {args.target_volume_ml:.1f} ml 已从解析内杯底生成；"
                f"静置 {args.settle_steps} 步后保存"
            )
        for _ in range(args.settle_steps):
            env.step(zero_action)
        save_target(env, output_path, args.material, keep_radius)
        env.close()
        return

    # ── 交互模式：hook GL renderer 的 _handle_camera_key 读取 SPACE/S/ESC ──
    if not HAS_CV2:
        print("[警告] 未安装 cv2，交互按键可能不可用；建议用 --no-render 自动模式。")

    SPAWN_HOLD_MS = 350
    env.render('human')
    renderer = env.taichi_env.renderer
    key_state = {'spawn_until_ms': 0.0, 'save_request': False, 'quit_request': False}
    _orig_key_handler = renderer._handle_camera_key

    def _hooked_key_handler(key):
        _orig_key_handler(key)
        if key is None or key < 0:
            return
        k = key & 0xFF
        if k == 32:        # SPACE
            key_state['spawn_until_ms'] = time.time() * 1000.0 + SPAWN_HOLD_MS
        elif k == ord('s'):
            key_state['save_request'] = True
        elif k == 27:      # ESC
            key_state['quit_request'] = True

    renderer._handle_camera_key = _hooked_key_handler

    print("\n" + "=" * 60)
    print("键盘控制（焦点需在渲染窗口）")
    print("=" * 60)
    print("  SPACE: 在 agent 杯口上方滴水（按住自动续滴）")
    print("  S:     保存当前杯内粒子分布并退出")
    print("  ESC:   退出不保存")
    print("  Ctrl+C 在终端也可退出")
    print("=" * 60 + "\n")

    step = 0
    last_print = time.time()
    saved = False
    try:
        while True:
            now_ms = time.time() * 1000.0
            dripping = now_ms < key_state['spawn_until_ms']
            step_with_drip(
                env, zero_action, faucet, dripping=dripping, render=True
            )
            step += 1

            if key_state['save_request']:
                print("\n[S] 触发保存...")
                save_target(env, output_path, args.material, keep_radius)
                saved = True
                break
            if key_state['quit_request']:
                print("\n[ESC] 退出不保存")
                break

            if time.time() - last_print > 0.5:
                adaptive = faucet._n_particles - faucet.remaining()
                held = '[dripping]' if now_ms < key_state['spawn_until_ms'] else ''
                print(f"step {step:5d}  adaptive={adaptive:5d}  "
                      f"spawned={faucet._spawned_total:6d}  pool_left={faucet.remaining():5d}  {held}")
                last_print = time.time()
    except KeyboardInterrupt:
        print("\n[Ctrl+C] 中断")
    finally:
        renderer._handle_camera_key = _orig_key_handler
        if not saved:
            print("\n[未保存] 通过 ESC/Ctrl+C 退出，不写文件。")
        if HAS_CV2:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        env.close()


if __name__ == "__main__":
    main()
