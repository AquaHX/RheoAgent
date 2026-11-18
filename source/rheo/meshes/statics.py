import os
import copy
import pickle as pkl
import trimesh
from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
from .static import Static
from rheo.utils.misc import resolve_env_ids

class Statics:
    """Collection of static objects with per-env support (vectorized).
    
    Each static object can have different position offsets per environment.
    All methods support vectorized env_ids parameter.
    """
    def __init__(self, num_envs=1):
        self.statics = []
        self.num_envs = num_envs

    def add_static(self, **kwargs):
        self.statics.append(Static(num_envs=self.num_envs, **kwargs))

    def __getitem__(self, index):
        return self.statics[index]

    def __len__(self):
        return len(self.statics)
    
    def set_pos_offset(self, static_idx: int, env_ids=None, offset=None):
        """Set position offset for a specific static (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
            offset: (3,) broadcast to all, or (n, 3) per-env offsets
        """
        self.statics[static_idx].set_pos_offset(env_ids=env_ids, offset=offset)
    
    def set_position(self, static_idx: int, env_ids=None, position=None):
        """Set absolute position for a specific static (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
            position: (3,) broadcast to all, or (n, 3) per-env positions
        """
        self.statics[static_idx].set_position(env_ids=env_ids, position=position)
    
    def get_position(self, static_idx: int, env_ids=None) -> np.ndarray:
        """Get absolute position of a specific static object (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
            
        Returns:
            (3,) if single env, else (n, 3)
        """
        return self.statics[static_idx].get_position(env_ids=env_ids)
    
    def get_center(self, static_idx: int, env_ids=None) -> np.ndarray:
        """Get the mesh center position of a specific static object (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
            
        Returns:
            (3,) if single env, else (n, 3)
        """
        return self.statics[static_idx].get_center(env_ids=env_ids)
    
    def get_bounds(self, static_idx: int, env_ids=None) -> tuple:
        """Get the mesh bounding box of a specific static object (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
        
        Returns:
            tuple: (min_corners, max_corners) adjusted for env positions
        """
        static = self.statics[static_idx]
        is_single = isinstance(env_ids, int)
        env_ids_arr = resolve_env_ids(env_ids, static.num_envs, keep_cuda=False)
        
        all_offsets = static.pos_offset.to_numpy()
        offsets = all_offsets[env_ids_arr]
        mesh_min, mesh_max = static.mesh_bounds
        
        if is_single:
            return mesh_min + offsets[0], mesh_max + offsets[0]
        return mesh_min + offsets, mesh_max + offsets
    
    def reset_all_offsets(self):
        """Reset all position offsets to zero for all environments."""
        for static in self.statics:
            static.init()
    
    def set_friction(self, static_idx: int, env_ids=None, friction=None):
        """Set friction for a specific static (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
            friction: Scalar (broadcast) or array (per-env)
        """
        self.statics[static_idx].set_friction(env_ids=env_ids, friction=friction)
    
    def get_friction(self, static_idx: int, env_ids=None):
        """Get friction of a specific static object (vectorized).
        
        Args:
            static_idx: Index of the static object
            env_ids: None (all envs), int (single env), or array (selected envs)
            
        Returns:
            float if single env, else numpy array (n,)
        """
        return self.statics[static_idx].get_friction(env_ids=env_ids)
    
