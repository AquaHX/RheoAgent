# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Region mesh for particle containment detection.

This module provides a lightweight mesh class for SDF-based containment detection
without physics collision. The region mesh can be linked to a static object's
position and optionally rendered for visualization.
"""

import os
import copy
import pickle as pkl
import trimesh
from rheo.taichi_compat import ti
import numpy as np
from .mesh import Mesh
import rheo.utils.geom as geom_utils
from rheo.utils.misc import resolve_env_ids
from rheo.macros import *


@ti.data_oriented
class Region(Mesh):
    """Region mesh for particle containment detection.
    
    A lightweight mesh class that:
    - Has SDF computation for containment checks (has_dynamics=True internally)
    - Does NOT participate in physics collision
    - Supports per-env position that can be linked to a static object
    - Supports optional visualization
    
    Coordinate System (same as Static):
    - Raw mesh: Original mesh coordinates from the .obj file
    - Scaled mesh: Raw mesh * scale (SDF is computed in this frame)
    - World frame: Scaled mesh + rotation + translation (base_position + pos_offset)
    
    Position Model:
    - base_position: The initial position from config
    - pos_offset: Per-env offset from base_position
    - Actual position = base_position + pos_offset
    
    Usage:
        region = Region(
            num_envs=num_envs,
            file="glass_close.obj",
            material="REGION",
            pos=(0.5, 0.15, 0.5),
            scale=(1.0, 1.0, 1.0),
            sdf_res=128,
            sdf_cell_size=0.003,
            visual=False,
        )
        
        # Sync position from linked static
        region.sync_from_static(static_obj, env_ids)
        
        # Check containment
        is_inside = region.is_inside(env_id, pos_world)
    """
    
    def __init__(self, num_envs=1, visual=False, **kwargs):
        """Initialize Region mesh.
        
        Args:
            num_envs: Number of parallel environments
            visual: Whether to render this region mesh
            **kwargs: Arguments passed to Mesh base class
        """
        self.num_envs = num_envs
        self.visual = visual
        
        # Force has_dynamics=True to compute SDF
        kwargs['has_dynamics'] = True
        
        super(Region, self).__init__(**kwargs)
    
    def process_mesh(self):
        """Process mesh and SDF with region-specific SDF path naming.
        
        Override parent to use region-specific SDF path format that matches
        pre-computed SDF files (region-{filename}-{cell_size}-{res}_s{scale}.sdf).
        """
        from rheo.utils.mesh import (
            get_raw_mesh_path, get_asset_dir, load_mesh, cleanup_mesh, 
            scale_mesh, compute_sdf_data_dynamic, get_processed_sdf_path_region
        )
        
        self.raw_file_path = get_raw_mesh_path(self.raw_file)
        self.raw_file_vis_path = get_raw_mesh_path(self.raw_file_vis)
        
        # Use the same centered mesh path as parent
        processed_file = f"{self.raw_file.replace('.obj', '')}-{self.raw_file_vis.replace('.obj', '')}-centered.obj"
        self.processed_file_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_file)
        
        # Use region-specific SDF path (matches pre-computed files)
        self.processed_sdf_path = get_processed_sdf_path_region(
            self.raw_file, self.sdf_cell_size, self.sdf_res, self.scale
        )
        
        # Process and save mesh - center around collision mesh's center
        if not os.path.exists(self.processed_file_path):
            print(f'===> Processing mesh(es) {self.raw_file_path} and vis {self.raw_file_vis_path}.')
            raw_mesh = load_mesh(self.raw_file_path)
            raw_mesh_vis = load_mesh(self.raw_file_vis_path)
            
            # Compute center from collision mesh
            collision_center = (raw_mesh.vertices.max(0) + raw_mesh.vertices.min(0)) / 2
            
            # Center the visual mesh using the collision mesh's center
            centered_mesh_vis = raw_mesh_vis.copy()
            centered_mesh_vis.vertices = centered_mesh_vis.vertices - collision_center
            
            processed_mesh = cleanup_mesh(centered_mesh_vis)
            processed_mesh.export(self.processed_file_path)
            print(f'===> Processed mesh saved as {self.processed_file_path}.')
        
        # Generate SDF on the CENTERED, SCALED collision mesh
        if self.has_dynamics and not os.path.exists(self.processed_sdf_path):
            print(f'===> Computing Region SDF for {self.raw_file_path}. This might take minutes...')
            print(f'     Scale: {self.scale}, Resolution: {self.sdf_res}, Cell size: {self.sdf_cell_size}')
            print(f'     Target SDF file: {self.processed_sdf_path}')
            
            # Set environment variable to enable headless rendering
            import os as os_module
            os_module.environ['PYOPENGL_PLATFORM'] = 'egl'
            
            try:
                raw_mesh = load_mesh(self.raw_file_path)
                
                # Center the collision mesh
                collision_center = (raw_mesh.vertices.max(0) + raw_mesh.vertices.min(0)) / 2
                centered_mesh = raw_mesh.copy()
                centered_mesh.vertices = centered_mesh.vertices - collision_center
                
                # Apply scale to the centered mesh before computing SDF
                scale = np.array(self.scale, dtype=DTYPE_NP)
                scaled_mesh = scale_mesh(cleanup_mesh(centered_mesh), scale)
                
                # Use the dynamic SDF computation
                sdf_data = compute_sdf_data_dynamic(
                    scaled_mesh, 
                    sdf_cell_size=self.sdf_cell_size,
                    sdf_min_res=32,
                    sdf_max_res=self.sdf_res,
                    padding_ratio=0.2
                )
                
                pkl.dump(sdf_data, open(self.processed_sdf_path, 'wb'))
                print(f'===> Region SDF saved as {self.processed_sdf_path}.')
            except Exception as e:
                print(f'[ERROR] Failed to compute Region SDF: {e}')
                print(f'[HINT] Please pre-compute the SDF file offline using:')
                print(f'       python source/rheo/utils/precompute_sdf.py --file {self.raw_file} --scale {self.scale[0]} {self.scale[1]} {self.scale[2]} --sdf_res {self.sdf_res} --sdf_cell_size {self.sdf_cell_size} --region')
                raise
    
    def init_transform(self):
        """Initialize transforms and per-env fields."""
        super(Region, self).init_transform()
        
        # Store the base position from config
        self._base_position = np.array(self.pos, dtype=DTYPE_NP)
        
        # Store the euler angles (for reference)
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
        
        # Store base position in Taichi field for GPU access
        self._base_pos_ti = ti.Vector.field(3, dtype=DTYPE_TI, shape=())
        self._base_pos_ti.from_numpy(self._base_position)
        
        # Store SDF resolution for bounds checking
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
    
    def sync_from_static(self, static_obj, env_ids=None):
        """Sync position from a linked static object.
        
        This copies the position from the static object to this region,
        making them completely overlapping.
        
        Args:
            static_obj: The Static object to sync position from
            env_ids: None (all envs), int (single env), or array (selected envs)
        """
        positions = static_obj.get_position(env_ids=env_ids)
        self.set_position(env_ids=env_ids, position=positions)
    
    @ti.kernel
    def _set_pos_offset_kernel(self, env_ids: ti.types.ndarray(), offsets: ti.types.ndarray()):
        """Batch set position offsets."""
        for idx in range(env_ids.shape[0]):
            env_id = env_ids[idx]
            for i in ti.static(range(3)):
                self.pos_offset[env_id][i] = offsets[idx, i]
    
    @ti.kernel
    def _update_vertices_kernel(self, env_ids: ti.types.ndarray()):
        """Batch update vertices for rendering."""
        for idx in range(env_ids.shape[0]):
            env_id = env_ids[idx]
            for i in range(self.n_vertices):
                self.vertices[env_id, i] = self.init_vertices[i] + self.pos_offset[env_id]
                self.vertex_normals[env_id, i] = self.init_vertex_normals[i]
    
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
        """Compute SDF value from world coordinate with per-env offset.

        Coordinate transformation:
        1. World -> Scaled mesh frame:
           a. Subtract total translation (base_pos + offset)
           b. Apply inverse euler rotation (SDF was baked on un-rotated mesh)
        2. Scaled mesh frame -> SDF voxel: apply T_mesh_to_sdf

        Args:
            env_id: Environment index
            pos_world: Position in world coordinates

        Returns:
            Signed distance (negative = inside, positive = outside)
        """
        # Transform from world to scaled (un-rotated) mesh frame
        delta_world = pos_world - self._base_pos_ti[None] - self.pos_offset[env_id]
        pos_scaled_mesh = self._R_mesh_from_world_ti[None] @ delta_world

        # Transform from scaled mesh frame to SDF voxel coordinates
        pos_voxels = geom_utils.transform_by_T_ti(pos_scaled_mesh, self.T_mesh_to_voxels[None], DTYPE_TI)

        return self.sdf_(pos_voxels)
    
    @ti.func
    def sdf_(self, pos_voxels):
        """Compute SDF value from voxel coordinates using trilinear interpolation.
        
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
    def is_inside(self, env_id, pos_world):
        """Check if a position is inside the region (SDF <= 0).
        
        Args:
            env_id: Environment index
            pos_world: Position in world coordinates
            
        Returns:
            1 if inside, 0 if outside
        """
        signed_dist = self.sdf(env_id, pos_world)
        flag = 0
        if signed_dist <= 0:
            flag = 1
        return flag