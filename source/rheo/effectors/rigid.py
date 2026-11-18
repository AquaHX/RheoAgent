from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
import yaml
import torch
from .effector import Effector
from rheo.meshes import Dynamic
from rheo.utils.misc import resolve_env_ids, is_headless
import rheo.utils.geom as geom_utils
from rheo.utils.geom import qmul, w2quat
from rheo.macros import *

@ti.data_oriented
class Rigid(Effector):
    """Rigid end-effector with GPU batch parallelism support (inference-only mode).
    
    Can be a stirrer, ice-cream cone, laddle, whatever...
    Collision is computed per-environment using the effector's batched state.
    
    Supports agent-static collision: when enabled, the agent will collide with
    static objects (e.g., groove_cutter/table) and be pushed back.
    """
    def __init__(self, **kwargs):
        super(Rigid, self).__init__(**kwargs)
        self.mesh = None
        self.sim = None  # Will be set by Agent.build()
        
        # Agent-static collision settings
        self.enable_static_collision = True
        self.static_collision_softness = 50.0  # How soft the collision response is
        self.static_collision_margin = 0.0
        self.collision_sample_points = None  # Will be set after mesh is loaded
        self.n_collision_samples = 0

        self._headless = is_headless()
        self._fuse_static_collision = False  # set in _ensure_fused_ready()

        # magic, don't touch
        self.magic = ti.field(dtype=DTYPE_TI, shape=())
        self.magic.fill(0)

    def setup_mesh(self, **kwargs):
        has_dynamics = kwargs.pop("has_dynamics", True)
        self.mesh = Dynamic(
            container=self,
            num_envs=self.num_envs,
            has_dynamics=has_dynamics,
            **kwargs
        )
        # Setup collision sample points from mesh vertices
        self._setup_collision_samples()
    
    def _setup_collision_samples(self, max_samples=64):
        """Setup collision sample points from mesh vertices.
        
        We sample a subset of mesh vertices for collision detection.
        Using all vertices would be too expensive.
        """
        if self.mesh is None:
            return
        
        # Get mesh vertices in local frame
        vertices_np = self.mesh.init_vertices.to_numpy()
        n_vertices = vertices_np.shape[0]
        
        # If mesh has few vertices, use all of them
        # Otherwise, sample evenly
        if n_vertices <= max_samples:
            sample_indices = np.arange(n_vertices)
        else:
            # Sample vertices evenly
            sample_indices = np.linspace(0, n_vertices - 1, max_samples, dtype=int)
            # Keep axis-aligned extrema so thin static obstacles cannot be
            # missed solely because their supporting bowl vertices were not
            # selected by uniform sampling.
            extreme_indices = np.unique(np.concatenate([
                np.argmin(vertices_np, axis=0),
                np.argmax(vertices_np, axis=0),
            ]))
            selected = list(sample_indices.tolist())
            replacement_index = len(selected) - 1
            for extreme_index in extreme_indices.tolist():
                if extreme_index not in selected:
                    selected[replacement_index] = int(extreme_index)
                    replacement_index -= 1
            sample_indices = np.asarray(selected, dtype=int)
        
        self.n_collision_samples = len(sample_indices)
        
        # Store sample points in Taichi field (in mesh local frame)
        self.collision_sample_points = ti.Vector.field(3, dtype=DTYPE_TI, shape=(self.n_collision_samples,))
        sample_points_np = vertices_np[sample_indices].astype(np.float32)
        self.collision_sample_points.from_numpy(sample_points_np)

    def set_state(self, states, env_ids=None):
        """Set effector states and update mesh vertices.
        
        Args:
            states: State tensor(s)
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        super().set_state(states, env_ids)
        # Update mesh vertices after state change for collision detection
        if self.mesh is not None:
            self.mesh.update_vertices(env_ids)

    def _ensure_fused_ready(self):
        """Lazily compute static-collision flag before first fused kernel JIT."""
        if not self._fuse_static_collision and self.enable_static_collision \
                and self.sim is not None and self.sim.n_statics > 0 \
                and self.n_collision_samples > 0:
            self._fuse_static_collision = True

    def move(self, action, env_ids=None):
        """Move specified environments with given action.
        
        Fused kernel: set_vel + static_collision + move + update_latest_pos
        in a single GPU kernel launch to minimize driver overhead.
        
        Args:
            action: torch.Tensor or np.ndarray, shape (n_envs, action_dim)
                   Action should already be scaled (e.g., divided by n_substeps)
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        self._ensure_fused_ready()
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)

        if self.action_dim > 0:
            self._fused_move_kernel(
                env_ids_arr, action,
                self.static_collision_softness,
                self.n_collision_samples,
                self.static_collision_margin,
            )
        else:
            self._move_kernel(env_ids_arr)
            self._update_latest_pos_kernel(env_ids_arr)

        if not self._headless:
            self.mesh.update_vertices(env_ids)

    @ti.kernel
    def _fused_move_kernel(
        self,
        env_ids: ti.types.ndarray(),
        action: ti.types.ndarray(),
        softness: ti.f32,
        n_samples: ti.i32,
        collision_margin: ti.f32,
    ):
        """Single kernel combining set_vel, static_collision, move, update_latest_pos."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]

            # --- Phase 1: set velocity from action ---
            self._set_velocity_from_action(env_id, action, i)

            # --- Phase 2: agent-static collision ---
            if ti.static(self._fuse_static_collision):
                agent_pos = self.pos[env_id]
                agent_quat = self.quat[env_id]
                agent_vel = self.v[env_id]
                prediction_vel = agent_vel

                for si in ti.static(range(self.sim.n_statics)):
                    if ti.static(self.sim.statics[si].has_dynamics):
                        deepest_push_out = ti.Vector([0.0, 0.0, 0.0], dt=DTYPE_TI)
                        n_collisions = 0
                        max_penetration = ti.cast(0.0, DTYPE_TI)

                        for s in range(n_samples):
                            local_pt = self.collision_sample_points[s]
                            world_pt = geom_utils.transform_by_trans_quat_ti(
                                local_pt, agent_pos, agent_quat
                            )
                            next_pt = world_pt + prediction_vel * self.dt

                            signed_dist = self.sim.statics[si].sdf(env_id, next_pt)

                            if signed_dist < 0.01:
                                n_collisions += 1
                                normal = self.sim.statics[si].normal(env_id, next_pt)
                                if signed_dist < max_penetration:
                                    max_penetration = signed_dist
                                    deepest_push_out = (
                                        -signed_dist + collision_margin
                                    ) * normal
                                v_normal = agent_vel.dot(normal)
                                if v_normal < 0:
                                    influence = ti.cast(1.0, DTYPE_TI)
                                    if signed_dist > 0:
                                        influence = ti.exp(-signed_dist * softness)
                                    agent_vel -= v_normal * normal * influence

                        if n_collisions > 0:
                            self.v[env_id] = agent_vel
                            if max_penetration < 0:
                                self.pos[env_id] = agent_pos + deepest_push_out
                                agent_pos = self.pos[env_id]

            # --- Phase 3: move (boundary + integrate) ---
            x_candidate = self.pos[env_id] + self.v[env_id] * self.dt
            v_current = self.v[env_id]
            x_new, v_new = self.boundary.impose_x_v(x_candidate, v_current)
            self.pos[env_id] = x_new
            self.v[env_id] = v_new
            self.quat[env_id] = qmul(
                w2quat(self.w[env_id] * self.dt, DTYPE_TI),
                self.quat[env_id],
            )

            # --- Phase 4: update latest_pos ---
            self.latest_pos[env_id] = ti.cast(self.pos[env_id], ti.f32)

    def _apply_static_collision(self, env_ids_arr):
        """Apply collision response with static objects (legacy path, kept for compatibility)."""
        if self.collision_sample_points is None or self.n_collision_samples == 0:
            return
        for static_idx in range(self.sim.n_statics):
            static = self.sim.statics[static_idx]
            if static.has_dynamics:
                self._collide_with_static_kernel(
                    env_ids_arr, static,
                    self.static_collision_softness,
                    self.n_collision_samples,
                    self.static_collision_margin,
                )

    @ti.kernel
    def _collide_with_static_kernel(
        self,
        env_ids: ti.types.ndarray(),
        static: ti.template(),
        softness: ti.f32,
        n_samples: ti.i32,
        collision_margin: ti.f32,
    ):
        """Legacy kernel kept for compatibility. Fused path is preferred."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            agent_pos = self.pos[env_id]
            agent_quat = self.quat[env_id]
            agent_vel = self.v[env_id]
            prediction_vel = agent_vel
            deepest_push_out = ti.Vector([0.0, 0.0, 0.0], dt=DTYPE_TI)
            n_collisions = 0
            max_penetration = ti.cast(0.0, DTYPE_TI)
            for s in range(n_samples):
                local_point = self.collision_sample_points[s]
                world_point = geom_utils.transform_by_trans_quat_ti(
                    local_point, agent_pos, agent_quat
                )
                next_point = world_point + prediction_vel * self.dt
                signed_dist = static.sdf(env_id, next_point)
                if signed_dist < 0.01:
                    n_collisions += 1
                    normal = static.normal(env_id, next_point)
                    if signed_dist < max_penetration:
                        max_penetration = signed_dist
                        deepest_push_out = (-signed_dist + collision_margin) * normal
                    v_normal = agent_vel.dot(normal)
                    if v_normal < 0:
                        influence = ti.cast(1.0, DTYPE_TI)
                        if signed_dist > 0:
                            influence = ti.exp(-signed_dist * softness)
                        agent_vel -= v_normal * normal * influence
            if n_collisions > 0:
                self.v[env_id] = agent_vel
                if max_penetration < 0:
                    self.pos[env_id] = agent_pos + deepest_push_out

    def update_mesh_pose(self, env_ids=None):
        """Update mesh pose for specified environments (visualization only).
        
        Args:
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        self.mesh.update_vertices(env_ids)

    @ti.func
    def collide(self, env_id, pos_world, mat_v):
        """Collision for a specific environment."""
        return self.mesh.collide(env_id, pos_world, mat_v)
