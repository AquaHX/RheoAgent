# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared manager for mesh-based particle containment detection.

This module provides a manager class that handles:
- Region mesh initialization
- Position synchronization with linked static objects
- Batch particle counting for reward computation
"""

from typing import TYPE_CHECKING, List, Optional, Union
import numpy as np
import torch
from rheo.taichi_compat import ti
from rheo.meshes import Region

if TYPE_CHECKING:
    from rheo.meshes import Statics
    from rheo.env_cfg import RegionCfg


@ti.data_oriented
class RegionManager:
    """Manager for region-based particle containment detection.

    This class manages a Region mesh that can be linked to a static object
    (e.g., target glass) for position synchronization. It provides efficient
    batch particle counting for reward computation.

    Usage:
        # Initialize
        region_manager = RegionManager.from_linked_static(
            region_cfg=cfg.scene.region,
            num_envs=num_envs,
            statics=taichi_env.statics,
        )

        # Sync positions after target randomization
        region_manager.sync_positions(env_ids)

        # Count particles inside region
        counts = region_manager.count_particles_inside_batch(all_x, all_used)
    """

    def __init__(
        self,
        *,
        region: Region,
        num_envs: int,
        linked_static=None,
    ):
        self.region = region
        self.num_envs = int(num_envs)
        self._linked_static = linked_static

    @classmethod
    def from_linked_static(
        cls,
        region_cfg: "RegionCfg",
        num_envs: int,
        statics: "Statics",
    ) -> "RegionManager":
        """Build a region whose pose follows the configured static object."""
        link_index = region_cfg.link_to_static_idx
        linked_static = statics[link_index]
        initial_pos = linked_static.base_position
        # Inherit euler from the linked static so the region's SDF & visual
        # mesh follow the same orientation (otherwise a rotated tank would
        # check containment against an un-rotated region).
        initial_euler = tuple(linked_static._base_euler.tolist())

        # Create Region mesh
        region = Region(
            num_envs=num_envs,
            file=region_cfg.mesh_file,
            file_vis=getattr(region_cfg, 'mesh_file_vis', None),
            material=region_cfg.material,
            pos=tuple(initial_pos),
            euler=initial_euler,
            scale=region_cfg.scale,
            sdf_res=region_cfg.sdf_res,
            sdf_cell_size=region_cfg.sdf_cell_size,
            visual=region_cfg.visual,
        )

        manager = cls(region=region, num_envs=num_envs, linked_static=linked_static)
        manager.sync_positions()

        print(f"[RegionManager] Initialized with mesh '{region_cfg.mesh_file}', "
              f"linked to static[{link_index}], "
              f"euler={initial_euler}, visual={region_cfg.visual}")
        return manager

    @classmethod
    def from_region(cls, region: Region, num_envs: int) -> "RegionManager":
        """Wrap an independently positioned Region with the counting service."""
        return cls(region=region, num_envs=num_envs)

    def set_positions(self, env_ids, positions) -> None:
        """Set absolute positions for an independent region."""
        if self._linked_static is not None:
            raise RuntimeError("set_positions is only valid for an independent region")
        self.region.set_position(env_ids=env_ids, position=positions)

    def sync_positions(self, env_ids: Optional[Union[int, List[int], np.ndarray]] = None):
        """Sync region positions from linked static object.

        This should be called after target position randomization.

        Args:
            env_ids: None (all envs), int (single env), or array (selected envs)
        """
        if self._linked_static is None:
            raise RuntimeError("independent regions must be moved with set_positions")
        self.region.sync_from_static(self._linked_static, env_ids=env_ids)

    def count_particles_inside_batch(
        self,
        all_x: torch.Tensor,  # (num_envs, n_particles, 3)
        all_used: torch.Tensor,  # (num_envs, n_particles)
    ) -> torch.Tensor:
        """Batch count particles inside region for all environments.

        直接传入 GPU torch tensor 给 Taichi kernel（ti.types.ndarray 支持 torch tensor），
        避免 GPU→CPU→GPU 的往返拷贝。

        Args:
            all_x: Particle positions (num_envs, n_particles, 3)
            all_used: Particle adaptive mask (num_envs, n_particles)

        Returns:
            counts: (num_envs,) tensor of particle counts inside region
        """
        if all_x is None or all_used is None:
            return torch.zeros(self.num_envs, device='cuda')

        num_envs = all_x.shape[0]

        # 直接在 GPU 上分配输出 tensor
        counts_t = torch.zeros(num_envs, dtype=torch.int32, device=all_x.device)

        # 确保输入是连续内存（Taichi ndarray 要求）
        x_contig = all_x.contiguous()
        used_contig = all_used.to(torch.int32).contiguous()

        # 直接传 torch tensor 给 Taichi kernel（零拷贝）
        self._count_particles_kernel(x_contig, used_contig, counts_t)

        return counts_t.float()

    @ti.kernel
    def _count_particles_kernel(
        self,
        x: ti.types.ndarray(),  # (num_envs, n_particles, 3)
        used: ti.types.ndarray(),  # (num_envs, n_particles)
        counts: ti.types.ndarray(),  # (num_envs,)
    ):
        """Taichi kernel for counting particles inside region.

        使用 ti.ndrange 并行遍历 (env_id, particle)，ti.atomic_add 安全累加。
        """
        for env_id, p in ti.ndrange(x.shape[0], x.shape[1]):
            if used[env_id, p] > 0:
                pos = ti.Vector([x[env_id, p, 0], x[env_id, p, 1], x[env_id, p, 2]])
                if self.region.is_inside(env_id, pos) == 1:
                    ti.atomic_add(counts[env_id], 1)

    def count_particles_inside_single(
        self,
        env_id: int,
        particles: torch.Tensor,  # (n_particles, 3)
        used: torch.Tensor,  # (n_particles,)
    ) -> int:
        """Count particles inside region for a single environment.

        直接传 GPU tensor，避免 CPU 拷贝。
        """
        if particles is None or used is None:
            return 0

        active_mask = used > 0
        active_particles = particles[active_mask]

        if active_particles.shape[0] == 0:
            return 0

        count_t = torch.zeros(1, dtype=torch.int32, device=active_particles.device)
        self._count_single_env_kernel(env_id, active_particles.contiguous(), count_t)

        return int(count_t[0].item())

    @ti.kernel
    def _count_single_env_kernel(
        self,
        env_id: ti.i32,
        x: ti.types.ndarray(),  # (n_active_particles, 3)
        count: ti.types.ndarray(),  # (1,)
    ):
        """Taichi kernel for counting particles in a single environment."""
        for p in range(x.shape[0]):
            pos = ti.Vector([x[p, 0], x[p, 1], x[p, 2]])
            if self.region.is_inside(env_id, pos) == 1:
                ti.atomic_add(count[0], 1)

    def get_region(self) -> Region:
        """Get the underlying Region mesh object."""
        return self.region

    def is_visual(self) -> bool:
        """Check if region visualization is enabled."""
        return bool(self.region.visual)
