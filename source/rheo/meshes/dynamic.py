import os
import copy
import pickle as pkl
import trimesh
from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
from .mesh import Mesh
from .collision import apply_coulomb_friction
import rheo.utils.geom as geom_utils
from rheo.utils.misc import resolve_env_ids
from rheo.macros import *

@ti.data_oriented
class Dynamic(Mesh):
    """Dynamic mesh-based object with GPU batch parallelism support (inference-only mode).
    
    The mesh is attached to a container (Effector) that has batched state.
    SDF voxels are shared across environments for memory efficiency.
    Collision is computed per-environment using the container's batched state.
    No time dimension - uses single buffer for inference mode.
    """
    def __init__(self, container, num_envs=1, **kwargs):
        self.container = container
        self.num_envs = num_envs
        super(Dynamic, self).__init__(**kwargs)

    def init_transform(self):
        super(Dynamic, self).init_transform()
        # Vertices for visualization: per-env buffers for multi-env rendering
        self.vertices = ti.Vector.field(3, dtype=ti.f32, shape=(self.num_envs, self.n_vertices))
        self.vertex_normals = ti.Vector.field(3, dtype=ti.f32, shape=(self.num_envs, self.n_vertices))
        
        # Per-env friction (initialized from material friction, can be randomized)
        self.friction_field = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        base_friction = self.friction if hasattr(self, 'friction') else 0.5
        for env_id in range(self.num_envs):
            self.friction_field[env_id] = base_friction
        
        # Store SDF resolution in Taichi field for GPU access
        if self.has_dynamics:
            if isinstance(self.sdf_voxels_res, np.ndarray):
                self._sdf_res_ti = ti.Vector.field(3, dtype=ti.i32, shape=())
                self._sdf_res_ti.from_numpy(self.sdf_voxels_res.astype(np.int32))
            else:
                # Uniform resolution case
                res = np.array([self.sdf_voxels_res] * 3, dtype=np.int32)
                self._sdf_res_ti = ti.Vector.field(3, dtype=ti.i32, shape=())
                self._sdf_res_ti.from_numpy(res)
    
    def get_vertices_np(self, env_id: int = 0):
        """获取特定环境的顶点数据"""
        return self.vertices.to_numpy()[env_id]
    
    def get_vertex_normals_np(self, env_id: int = 0):
        """获取特定环境的法线数据"""
        return self.vertex_normals.to_numpy()[env_id]


    @ti.kernel
    def _update_vertices_kernel(self, env_ids: ti.types.ndarray()):
        """Update vertices for specified environments.
        
        Args:
            env_ids: Array of environment indices to update
        """
        for i, j in ti.ndrange(env_ids.shape[0], self.n_vertices):
            env_id = env_ids[i]
            self.vertices[env_id, j] = ti.cast(
                geom_utils.transform_by_trans_quat_ti(
                    self.init_vertices[j], 
                    self.container.pos[env_id], 
                    self.container.quat[env_id]
                ), 
                ti.f32  
            )
            self.vertex_normals[env_id, j] = ti.cast(
                geom_utils.transform_by_quat_ti(
                    self.init_vertex_normals[j], 
                    self.container.quat[env_id]
                ), 
                ti.f32
            )

    def update_vertices(self, env_ids=None):
        """Update vertices for specified environments (unified interface).
        
        Args:
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=True)
        self._update_vertices_kernel(env_ids_arr)

    @ti.kernel
    def _set_friction_kernel(self, env_ids: ti.types.ndarray(), frictions: ti.types.ndarray()):
        """Vectorized kernel to set friction for multiple environments."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            self.friction_field[env_id] = frictions[i]
    
    def set_friction(self, env_ids=None, friction=None):
        """Set friction for specified environments (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
            friction: Scalar (broadcast) or array (per-env)
        """
        if friction is None:
            raise ValueError("friction is required")
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        friction = np.asarray(friction, dtype=DTYPE_NP)
        if friction.ndim == 0:
            friction = np.full(n, float(friction), dtype=DTYPE_NP)
        
        self._set_friction_kernel(env_ids_arr, friction)
    
    def get_friction(self, env_ids=None):
        """Get friction for specified environments (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
            
        Returns:
            float if single env (int), else numpy array (n,)
        """
        is_single = isinstance(env_ids, int)
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        
        all_friction = self.friction_field.to_numpy()
        result = all_friction[env_ids_arr]
        
        if is_single:
            return float(result[0])
        return result

    @ti.func
    def sdf(self, env_id, pos_world):
        """SDF value from world coordinate for a specific environment."""
        pos_mesh = geom_utils.inv_transform_by_trans_quat_ti(
            pos_world, 
            self.container.pos[env_id], 
            self.container.quat[env_id]
        )
        pos_voxels = geom_utils.transform_by_T_ti(pos_mesh, self.T_mesh_to_voxels[None], DTYPE_TI)
        return self.sdf_(pos_voxels)

    @ti.func
    def sdf_(self, pos_voxels):
        """SDF value from voxels coordinate (shared across envs)."""
        base = ti.floor(pos_voxels, ti.i32)
        signed_dist = ti.cast(0.0, DTYPE_TI)
        
        # Get SDF resolution from Taichi field
        sdf_res = self._sdf_res_ti[None]
        
        # Check bounds
        out_of_bounds = False
        for i in ti.static(range(3)):
            if base[i] >= sdf_res[i] - 1 or base[i] < 0:
                out_of_bounds = True
        
        if out_of_bounds:
            signed_dist = 1.0
        else:
            signed_dist = 0.0
            for offset in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                voxel_pos = base + offset
                w_xyz = 1 - ti.abs(pos_voxels - voxel_pos)
                w = w_xyz[0] * w_xyz[1] * w_xyz[2]
                signed_dist += w * self.sdf_voxels[voxel_pos]
        return signed_dist

    @ti.func
    def normal(self, env_id, pos_world):
        """Compute normal for a specific environment."""
        pos_mesh = geom_utils.inv_transform_by_trans_quat_ti(
            pos_world, 
            self.container.pos[env_id], 
            self.container.quat[env_id]
        )
        pos_voxels = geom_utils.transform_by_T_ti(pos_mesh, self.T_mesh_to_voxels[None], DTYPE_TI)
        normal_vec_voxels = self.normal_(pos_voxels)

        R_voxels_to_mesh = self.T_mesh_to_voxels[None][:3, :3].inverse()
        normal_vec_mesh = R_voxels_to_mesh @ normal_vec_voxels

        normal_vec_world = geom_utils.transform_by_quat_ti(
            normal_vec_mesh, 
            self.container.quat[env_id]
        )
        normal_vec_world = geom_utils.normalize(normal_vec_world)
        return normal_vec_world

    @ti.func
    def normal_(self, pos_voxels):
        """Normal from voxels coordinate (shared computation)."""
        delta = ti.cast(1e-2, DTYPE_TI)
        normal_vec = ti.Vector([0, 0, 0], dt=DTYPE_TI)

        for i in ti.static(range(3)):
            inc = pos_voxels
            dec = pos_voxels
            inc[i] += delta
            dec[i] -= delta
            normal_vec[i] = (self.sdf_(inc) - self.sdf_(dec)) / (2 * delta)

        normal_vec = geom_utils.normalize(normal_vec)
        return normal_vec

    @ti.func
    def collider_v(self, env_id, pos_world):
        """Collider velocity for a specific environment.
        
        Computes velocity at a specific world position, including both
        linear velocity and rotational velocity component.
        
        v_total = v_linear + w × r
        where r = pos_world - effector_center
        """
        # Linear velocity
        v_linear = self.container.v[env_id]
        
        # Angular velocity contribution: w × r
        w = self.container.w[env_id]
        r = pos_world - self.container.pos[env_id]
        v_angular = ti.Vector([
            w[1] * r[2] - w[2] * r[1],
            w[2] * r[0] - w[0] * r[2],
            w[0] * r[1] - w[1] * r[0]
        ], dt=DTYPE_TI)
        
        return v_linear + v_angular

    @ti.func
    def collide(self, env_id, pos_world, mat_v):
        """Collision for a specific environment.
        
        Uses per-environment friction from friction_field for domain randomization support.
        """
        if ti.static(self.has_dynamics):
            signed_dist = self.sdf(env_id, pos_world)
            raw_influence = ti.exp(-signed_dist * self.softness)
            # 关键修复：物体内部时强制 influence=1.0，防止渗漏
            influence = ti.cast(1.0, DTYPE_TI) if signed_dist <= 0 else min(raw_influence, 1)
            if signed_dist <= 0 or (self.softness > 0 and raw_influence > 0.1):
                collider_v = self.collider_v(env_id, pos_world)

                # Get per-env friction
                friction = self.friction_field[env_id]
                
                if friction > 10.0:
                    # Very high friction: particle moves with collider
                    mat_v = collider_v
                else:
                    rel_v = mat_v - collider_v
                    normal_vec = self.normal(env_id, pos_world)
                    normal_component = rel_v.dot(normal_vec)

                    rel_v_t = rel_v - min(normal_component, 0) * normal_vec
                    rel_v_t_norm = rel_v_t.norm()

                    rel_v_t_friction = apply_coulomb_friction(
                        rel_v_t, normal_component, friction
                    )

                    flag = ti.cast(normal_component < 0 and rel_v_t_norm > EPS, DTYPE_TI)
                    rel_v_t = rel_v_t_friction * flag + rel_v_t * (1 - flag)
                    mat_v = collider_v + rel_v_t * influence + rel_v * (1-influence)

                # Velocity clamping
                max_vel = ti.cast(2.0, DTYPE_TI)
                vel_norm = mat_v.norm()
                if vel_norm > max_vel:
                    mat_v = mat_v / vel_norm * max_vel

        return mat_v

    @ti.func
    def is_collide(self, env_id, pos_world):
        """Check collision for a specific environment."""
        flag = 0
        if ti.static(self.has_dynamics):
            signed_dist = self.sdf(env_id, pos_world)
            if signed_dist <= 0:
                flag = 1
        return flag
