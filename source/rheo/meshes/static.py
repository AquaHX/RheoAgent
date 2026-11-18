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
class Static(Mesh):
    """Static mesh-based object with per-env position support.
    
    This class has been refactored to work with non-normalized meshes.
    The SDF is computed directly on the scaled mesh, making coordinate
    transformations simpler and more accurate.
    
    Coordinate System Overview:
    - Raw mesh: Original mesh coordinates from the .obj file
    - Scaled mesh: Raw mesh * scale (SDF is computed in this frame)
    - World frame: Scaled mesh + rotation + translation (base_position + pos_offset)
    
    Position Model:
    - base_position: The initial position from config
    - pos_offset: Per-env offset from base_position
    - Actual position = base_position + pos_offset
    
    SDF Query Process:
    1. World coord -> Scaled mesh coord: subtract (base_position + pos_offset)
    2. Scaled mesh coord -> SDF voxel coord: apply T_mesh_to_sdf
    
    To set absolute position, use set_position(env_id, absolute_pos).
    """
    def __init__(self, num_envs=1, **kwargs):
        self.num_envs = num_envs
        super(Static, self).__init__(**kwargs)

    def init_transform(self):
        """Initialize transforms and per-env fields."""
        super(Static, self).init_transform()
        
        # Store the base position from config
        self._base_position = np.array(self.pos, dtype=DTYPE_NP)
        
        # Store the euler angles (for reference, usually zero for static objects)
        self._base_euler = np.array(self.euler, dtype=DTYPE_NP)
        
        # Compute mesh bounds and center from init_vertices (in world frame at base position)
        self._mesh_center = self.init_vertices_np.mean(axis=0)
        self._mesh_min = self.init_vertices_np.min(axis=0)
        self._mesh_max = self.init_vertices_np.max(axis=0)
        
        # Per-env vertices for rendering (num_envs, n_vertices, 3)
        self.vertices = ti.Vector.field(3, dtype=ti.f32, shape=(self.num_envs, self.n_vertices))
        self.vertex_normals = ti.Vector.field(3, dtype=ti.f32, shape=(self.num_envs, self.n_vertices))
        
        # Per-env position offset (relative to base position)
        self.pos_offset = ti.Vector.field(3, dtype=DTYPE_TI, shape=(self.num_envs,))
        
        # Per-env friction (initialized from material friction, can be randomized)
        self.friction_field = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        base_friction = self.friction if hasattr(self, 'friction') else 0.5
        for env_id in range(self.num_envs):
            self.friction_field[env_id] = base_friction
        
        # Store base position in Taichi field for GPU access
        self._base_pos_ti = ti.Vector.field(3, dtype=DTYPE_TI, shape=())
        self._base_pos_ti.from_numpy(self._base_position)
        
        # Store SDF resolution for bounds checking
        if self.has_dynamics:
            if isinstance(self.sdf_voxels_res, np.ndarray):
                self._sdf_res_ti = ti.Vector.field(3, dtype=ti.i32, shape=())
                self._sdf_res_ti.from_numpy(self.sdf_voxels_res.astype(np.int32))
            else:
                # Uniform resolution case
                res = np.array([self.sdf_voxels_res] * 3, dtype=np.int32)
                self._sdf_res_ti = ti.Vector.field(3, dtype=ti.i32, shape=())
                self._sdf_res_ti.from_numpy(res)
        
        # Initialize all envs with zero offset and copy init vertices
        self.init()
    
    @property
    def base_position(self) -> np.ndarray:
        """Get the base position (from config)."""
        return self._base_position.copy()
    
    @property
    def mesh_center(self) -> np.ndarray:
        """Get the mesh center (computed from vertices at base position)."""
        return self._mesh_center.copy()
    
    @property
    def mesh_bounds(self) -> tuple:
        """Get mesh bounding box (min, max) at base position."""
        return self._mesh_min.copy(), self._mesh_max.copy()
    
    def get_position(self, env_ids=None) -> np.ndarray:
        """Get the absolute position for specified environments (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
        
        Returns:
            (3,) if single env (int), else (n, 3)
        """
        is_single = isinstance(env_ids, int)
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        
        all_offsets = self.pos_offset.to_numpy()
        offsets = all_offsets[env_ids_arr]
        positions = offsets + self._base_position
        
        if is_single:
            return positions[0]
        return positions
    
    def get_center(self, env_ids=None) -> np.ndarray:
        """Get the mesh center position for specified environments (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
        
        Returns:
            (3,) if single env (int), else (n, 3)
        """
        is_single = isinstance(env_ids, int)
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        
        all_offsets = self.pos_offset.to_numpy()
        offsets = all_offsets[env_ids_arr]
        centers = offsets + self._mesh_center
        
        if is_single:
            return centers[0]
        return centers
    
    def set_position(self, env_ids=None, position=None):
        """Set absolute position for specified environments (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
            position: (3,) broadcast to all, or (n, 3) per-env positions
        """
        if position is None:
            raise ValueError("position is required")
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        position = np.asarray(position, dtype=DTYPE_NP)
        if position.ndim == 1:
            position = np.broadcast_to(position, (n, 3)).copy()
        
        offsets = position - self._base_position
        self._set_pos_offset(env_ids_arr, offsets)
    
    @ti.kernel
    def _set_pos_offset_kernel(self, env_ids: ti.types.ndarray(), offsets: ti.types.ndarray()):
        """批量设置位置偏移"""
        for idx in range(env_ids.shape[0]):
            env_id = env_ids[idx]
            for i in ti.static(range(3)):
                self.pos_offset[env_id][i] = offsets[idx, i]
    
    @ti.kernel
    def _update_vertices_kernel(self, env_ids: ti.types.ndarray()):
        """批量更新顶点"""
        for idx in range(env_ids.shape[0]):
            env_id = env_ids[idx]
            for i in range(self.n_vertices):
                self.vertices[env_id, i] = self.init_vertices[i] + self.pos_offset[env_id]
                self.vertex_normals[env_id, i] = self.init_vertex_normals[i]
    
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
    
    @ti.kernel
    def init(self):
        """Initialize all environments with default state."""
        for env_id in range(self.num_envs):
            self.pos_offset[env_id] = ti.Vector([0.0, 0.0, 0.0], dt=DTYPE_TI)
            for i in range(self.n_vertices):
                self.vertices[env_id, i] = self.init_vertices[i]
                self.vertex_normals[env_id, i] = self.init_vertex_normals[i]
    
    def _set_pos_offset(self, env_ids: np.ndarray, offsets: np.ndarray):
        """Internal: Set position offsets and update vertices (vectorized).
        
        Args:
            env_ids: (n,) environment indices
            offsets: (n, 3) offsets
        """
        self._set_pos_offset_kernel(env_ids, offsets)
        self._update_vertices_kernel(env_ids)
    
    def set_pos_offset(self, env_ids=None, offset=None):
        """Set position offset for specified environments (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
            offset: (3,) broadcast to all, or (n, 3) per-env offsets
        """
        if offset is None:
            raise ValueError("offset is required")
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        offset = np.asarray(offset, dtype=DTYPE_NP)
        if offset.ndim == 1:
            offset = np.broadcast_to(offset, (n, 3)).copy()
        
        self._set_pos_offset(env_ids_arr, offset)
    
    @ti.kernel
    def update_all_vertices(self):
        """Update vertices for all environments."""
        for env_id, i in ti.ndrange(self.num_envs, self.n_vertices):
            self.vertices[env_id, i] = self.init_vertices[i] + self.pos_offset[env_id]
            self.vertex_normals[env_id, i] = self.init_vertex_normals[i]
    
    def get_vertices_np(self, env_id: int = 0):
        """Get vertices for a specific environment."""
        return self.vertices.to_numpy()[env_id]
    
    def get_vertex_normals_np(self, env_id: int = 0):
        """Get vertex normals for a specific environment."""
        return self.vertex_normals.to_numpy()[env_id]
    
    @ti.func
    def sdf(self, env_id, pos_world):
        """
        Compute SDF value from world coordinate with per-env offset.

        Coordinate transformation:
        1. World -> Scaled mesh frame:
           a. Subtract total translation (base_pos + offset)
           b. Apply inverse euler rotation (SDF was baked on un-rotated mesh)
        2. Scaled mesh frame -> SDF voxel: apply T_mesh_to_sdf
        """
        # Transform from world to scaled (un-rotated) mesh frame
        delta_world = pos_world - self._base_pos_ti[None] - self.pos_offset[env_id]
        pos_scaled_mesh = self._R_mesh_from_world_ti[None] @ delta_world

        # Transform from scaled mesh frame to SDF voxel coordinates
        pos_voxels = geom_utils.transform_by_T_ti(pos_scaled_mesh, self.T_mesh_to_voxels[None], DTYPE_TI)

        return self.sdf_(pos_voxels)

    @ti.func
    def sdf_(self, pos_voxels):
        """
        Compute SDF value from voxel coordinates using trilinear interpolation.
        
        Handles non-uniform SDF resolutions.
        """
        base = ti.floor(pos_voxels, ti.i32)
        signed_dist = ti.cast(0.0, DTYPE_TI)
        
        # Get SDF resolution
        sdf_res = self._sdf_res_ti[None]
        
        # Check bounds - return large positive value if outside SDF grid
        out_of_bounds = False
        for i in ti.static(range(3)):
            if base[i] >= sdf_res[i] - 1 or base[i] < 0:
                out_of_bounds = True
        
        if out_of_bounds:
            signed_dist = 1.0
        else:
            # Trilinear interpolation
            signed_dist = 0.0
            for offset in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                voxel_pos = base + offset
                w_xyz = 1 - ti.abs(pos_voxels - voxel_pos)
                w = w_xyz[0] * w_xyz[1] * w_xyz[2]
                signed_dist += w * self.sdf_voxels[voxel_pos]
        
        return signed_dist

    @ti.func
    def normal(self, env_id, pos_world):
        """
        Compute surface normal at world coordinate using finite difference.

        The normal is computed in SDF voxel space, transformed back to scaled
        mesh space, then rotated by the euler rotation to land in world space.
        """
        # Transform to scaled (un-rotated) mesh frame
        delta_world = pos_world - self._base_pos_ti[None] - self.pos_offset[env_id]
        pos_scaled_mesh = self._R_mesh_from_world_ti[None] @ delta_world

        # Transform to SDF voxel coordinates
        pos_voxels = geom_utils.transform_by_T_ti(pos_scaled_mesh, self.T_mesh_to_voxels[None], DTYPE_TI)

        # Compute normal in voxel space
        normal_vec_voxels = self.normal_(pos_voxels)

        # Transform normal from voxel space to scaled mesh space
        # Only the rotation part of T_mesh_to_voxels affects the normal direction
        R_voxels_to_mesh = self.T_mesh_to_voxels[None][:3, :3].inverse()
        normal_vec_mesh = R_voxels_to_mesh @ normal_vec_voxels

        # Rotate from scaled mesh space back to world space using euler rotation
        normal_vec_world = self._R_world_from_mesh_ti[None] @ normal_vec_mesh
        normal_vec_world = geom_utils.normalize(normal_vec_world)

        return normal_vec_world

    @ti.func
    def normal_(self, pos_voxels):
        """Compute normal from voxel coordinates using finite difference."""
        delta = ti.cast(1e-2, DTYPE_TI)
        normal_vec = ti.Vector([0.0, 0.0, 0.0], dt=DTYPE_TI)

        for i in ti.static(range(3)):
            inc = pos_voxels
            dec = pos_voxels
            inc[i] += delta
            dec[i] -= delta
            normal_vec[i] = (self.sdf_(inc) - self.sdf_(dec)) / (2 * delta)

        normal_vec = geom_utils.normalize(normal_vec)
        return normal_vec

    @ti.func
    def collide(self, env_id, pos_world, mat_v):
        """
        Handle collision response for a particle at world position.
        
        Args:
            env_id: Environment index
            pos_world: Particle position in world coordinates
            mat_v: Particle velocity
            
        Returns:
            Updated velocity after collision response
            
        Softness Parameter:
            - softness = 0: Hard collision (only when signed_dist <= 0)
            - softness > 0: Soft collision with smooth boundary
              influence = exp(-signed_dist * softness)
              Higher softness means faster influence decay with distance
        """
        if ti.static(self.has_dynamics):
            signed_dist = self.sdf(env_id, pos_world)
            
            # Compute influence based on softness
            # influence = 1.0 when inside (signed_dist <= 0) - HARD collision, no blending
            # influence decays exponentially when outside (signed_dist > 0)
            raw_influence = ti.exp(-signed_dist * self.softness)
            # 关键修复：物体内部时强制 influence=1.0，防止渗漏
            influence = ti.cast(1.0, DTYPE_TI) if signed_dist <= 0 else ti.min(raw_influence, 1.0)
            
            # Collision condition: inside object OR (softness enabled AND influence significant)
            should_collide = signed_dist <= 0 or (self.softness > 0 and raw_influence > 0.1)
            
            if should_collide:
                normal_vec = self.normal(env_id, pos_world)

                # Velocity relative to collider (static, so collider velocity is 0)
                rel_v = mat_v
                normal_component = rel_v.dot(normal_vec)

                # Remove inward velocity component
                rel_v_t = rel_v - ti.min(normal_component, 0.0) * normal_vec
                rel_v_t_norm = rel_v_t.norm()

                # Apply friction to tangential component (use per-env friction field)
                friction = self.friction_field[env_id]
                rel_v_t_friction = apply_coulomb_friction(
                    rel_v_t, normal_component, friction
                )

                # Use friction-adjusted velocity only if there was inward motion
                flag = ti.cast(normal_component < 0 and rel_v_t_norm > EPS, DTYPE_TI)
                rel_v_t = rel_v_t_friction * flag + rel_v_t * (1 - flag)
                
                # Apply influence-based blending for soft collision
                # Hard collision (softness=0): mat_v = rel_v_t
                # Soft collision (softness>0): blend between original and collision-adjusted velocity
                if ti.static(self.softness > 0):
                    mat_v = rel_v_t * influence + rel_v * (1.0 - influence)
                else:
                    mat_v = rel_v_t

                # Velocity clamping to prevent particle explosion
                max_vel = ti.cast(2.0, DTYPE_TI)
                vel_norm = mat_v.norm()
                if vel_norm > max_vel:
                    mat_v = mat_v / vel_norm * max_vel

        return mat_v

    @ti.func
    def is_collide(self, env_id, pos_world):
        """Check if a position is inside the collision geometry."""
        flag = 0
        if ti.static(self.has_dynamics):
            signed_dist = self.sdf(env_id, pos_world)
            if signed_dist <= 0:
                flag = 1
        return flag
