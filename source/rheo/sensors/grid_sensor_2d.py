# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Egocentric Grid Sensor 2D - Vectorized

提供俯视图式的 egocentric 感知，Agent 始终位于感知中心。
所有操作均为向量化批处理。

支持通过 tags 参数配置输出通道:
- tags=["fluid"]: 只输出液体通道 (1, M, N)
- tags=["target"]: 只输出目标通道 (1, M, N)
- tags=["fluid", "target"]: 输出两个通道 (2, M, N)
- tags=["fluid", "target", "obstacle"]: 输出液体、目标、障碍物通道

支持 min_distance 参数过滤距离 agent 过近的粒子。
"""

import numpy as np
import torch
import cv2
from rheo.taichi_compat import ti
from typing import Tuple, Optional, List
from rheo.macros import DTYPE_TI, DTYPE_NP, DTYPE_TC


@ti.data_oriented
class EgocentricGridSensor2D:
    """Vectorized 2D Grid Sensor
    
    Args:
        grid_size: 网格大小 (M, N)
        cell_size: 单元格大小（米）
        device: 计算设备
        tags: 要观测的对象列表，可选值: "fluid", "target", "obstacle"
        min_distance: 最近观测距离，距离 agent 小于此值的粒子将被忽略
        min_height: 流体最低世界 y，低于此高度的流体粒子被忽略
            （仅作用于 fluid 通道，target 通道不受影响）。0.0 表示不过滤。
    """

    def __init__(
        self,
        grid_size: Tuple[int, int] = (50, 50),
        cell_size: float = 0.02,
        device: str = 'cuda:0',
        tags: Optional[List[str]] = None,
        min_distance: float = 0.0,
        min_height: float = 0.0,
    ):
        self.M, self.N = grid_size
        self.cell_size = cell_size
        self.device = device
        self.x_range = self.M * self.cell_size
        self.z_range = self.N * self.cell_size
        self.built = False
        self.num_envs = 1
        
        # 配置观测通道
        if tags is None:
            tags = ["fluid", "target"]  # 默认输出两个通道
        self.tags = tags
        self.num_channels = len(tags)
        
        # 最近观测距离
        self.min_distance = min_distance
        self.min_distance_sq = min_distance * min_distance  # 预计算平方，避免开方

        # 流体最低世界高度（低于此值的流体粒子被忽略；0.0 表示不过滤）
        self.min_height = min_height
        
    def build(self, sim):
        """构建传感器"""
        self.sim = sim
        self.dim = sim.dim
        self.num_envs = sim.num_envs
        
        grid_state = ti.types.struct(
            fluid=DTYPE_TI,
            target=DTYPE_TI,
            obstacle=DTYPE_TI,
        )
        
        self.grid_field = grid_state.field(
            shape=(self.num_envs, self.M, self.N),
            needs_grad=False
        )
        
        self.built = True
    
    # ==================== Kernels ====================

    @ti.kernel
    def _clear_kernel(self):
        for env_id, i, j in ti.ndrange(self.num_envs, self.M, self.N):
            self.grid_field[env_id, i, j].fluid = 0.0
            self.grid_field[env_id, i, j].target = 0.0
            self.grid_field[env_id, i, j].obstacle = 0.0
    
    @ti.kernel
    def _rasterize_kernel(
        self,
        particles_x: ti.types.ndarray(),  # (num_envs, n_particles, 3)
        particles_used: ti.types.ndarray(),  # (num_envs, n_particles)
        agent_pos: ti.types.ndarray(),  # (num_envs, 3)
        n_particles: ti.i32,
        min_distance_sq: DTYPE_TI,  # 最近距离的平方
        min_height: DTYPE_TI,  # 流体最低世界 y（低于此值忽略；0 表示不过滤）
    ):
        """批量光栅化粒子，支持最近距离 / 最低高度过滤"""
        for env_id, p in ti.ndrange(self.num_envs, n_particles):
            if particles_used[env_id, p] > 0:
                px = particles_x[env_id, p, 0]
                py = particles_x[env_id, p, 1]
                pz = particles_x[env_id, p, 2]
                agent_x = agent_pos[env_id, 0]
                agent_y = agent_pos[env_id, 1]
                agent_z = agent_pos[env_id, 2]

                # 高度过滤：被扫落到桌面以下的流体不再进入观测
                if py < min_height:
                    continue

                # 计算到 agent 的欧式距离平方
                dx = px - agent_x
                dy = py - agent_y
                dz = pz - agent_z
                dist_sq = dx * dx + dy * dy + dz * dz

                # 如果距离小于最近观测距离，跳过该粒子
                if dist_sq < min_distance_sq:
                    continue

                rel_x = px - agent_x + self.x_range / 2
                rel_z = pz - agent_z + self.z_range / 2
                
                grid_i = ti.cast(rel_x / self.cell_size, ti.i32)
                grid_j = ti.cast(rel_z / self.cell_size, ti.i32)
                
                if 0 <= grid_i < self.M and 0 <= grid_j < self.N:
                    self.grid_field[env_id, grid_i, grid_j].fluid = 1.0
    
    @ti.kernel
    def _rasterize_target_kernel(
        self,
        target_particles: ti.types.ndarray(),  # (num_envs, n_target, 3)
        agent_pos: ti.types.ndarray(),  # (num_envs, 3)
        n_target: ti.i32,
    ):
        """批量光栅化目标粒子 (目标粒子不受 min_distance 影响)"""
        for env_id, p in ti.ndrange(self.num_envs, n_target):
            px = target_particles[env_id, p, 0]
            pz = target_particles[env_id, p, 2]
            agent_x = agent_pos[env_id, 0]
            agent_z = agent_pos[env_id, 2]
            
            rel_x = px - agent_x + self.x_range / 2
            rel_z = pz - agent_z + self.z_range / 2
            
            grid_i = ti.cast(rel_x / self.cell_size, ti.i32)
            grid_j = ti.cast(rel_z / self.cell_size, ti.i32)
            
            if 0 <= grid_i < self.M and 0 <= grid_j < self.N:
                self.grid_field[env_id, grid_i, grid_j].target = 1.0

    @ti.kernel
    def _rasterize_obstacle_kernel(
        self,
        obstacle_particles: ti.types.ndarray(),
        agent_pos: ti.types.ndarray(),
        n_obstacle: ti.i32,
    ):
        """Rasterize obstacle footprint points in the top-down grid."""
        for env_id, p in ti.ndrange(self.num_envs, n_obstacle):
            px = obstacle_particles[env_id, p, 0]
            pz = obstacle_particles[env_id, p, 2]
            agent_x = agent_pos[env_id, 0]
            agent_z = agent_pos[env_id, 2]

            rel_x = px - agent_x + self.x_range / 2
            rel_z = pz - agent_z + self.z_range / 2
            grid_i = ti.cast(rel_x / self.cell_size, ti.i32)
            grid_j = ti.cast(rel_z / self.cell_size, ti.i32)

            if 0 <= grid_i < self.M and 0 <= grid_j < self.N:
                self.grid_field[env_id, grid_i, grid_j].obstacle = 1.0
    
    @ti.kernel
    def _read_grid_kernel(
        self,
        out_fluid: ti.types.ndarray(),  # (num_envs, M, N)
        out_target: ti.types.ndarray(),  # (num_envs, M, N)
        out_obstacle: ti.types.ndarray(),  # (num_envs, M, N)
    ):
        """批量读取网格数据"""
        for env_id, i, j in ti.ndrange(self.num_envs, self.M, self.N):
            out_fluid[env_id, i, j] = self.grid_field[env_id, i, j].fluid
            out_target[env_id, i, j] = self.grid_field[env_id, i, j].target
            out_obstacle[env_id, i, j] = self.grid_field[env_id, i, j].obstacle
    
    # ==================== Public API ====================
    
    def get_obs(
        self,
        particles_x: torch.Tensor,  # (num_envs, n_particles, 3)
        particles_used: torch.Tensor,  # (num_envs, n_particles)
        agent_pos: torch.Tensor,  # (num_envs, 3)
        target_particles: Optional[torch.Tensor],  # (num_envs, n_target, 3)
        min_distance: Optional[float] = None,
        obstacle_particles: Optional[torch.Tensor] = None,  # (num_envs, n_obstacle, 3)
    ) -> torch.Tensor:
        """获取观测 (vectorized)
        
        Args:
            particles_x: 粒子位置 (num_envs, n_particles, 3)
            particles_used: 粒子使用标志 (num_envs, n_particles)
            agent_pos: Agent 位置 (num_envs, 3)
            target_particles: 目标粒子位置 (num_envs, n_target, 3) 或 None
            min_distance: 本次调用的最近观测距离覆盖（米）。None 时用 self.min_distance。
            obstacle_particles: 障碍物点云 (num_envs, n_obstacle, 3) 或 None
            
        Returns:
            (num_envs, num_channels, M, N) 观测张量
            - num_channels 由 tags 参数决定
        """
        if not self.built:
            raise RuntimeError("Grid sensor not built.")
        
        num_envs = particles_x.shape[0]
        n_particles = particles_x.shape[1]
        n_target = target_particles.shape[1] if target_particles is not None else 0
        n_obstacle = obstacle_particles.shape[1] if obstacle_particles is not None else 0
        
        # 根据 tags 决定是否需要光栅化
        need_fluid = "fluid" in self.tags
        need_target = "target" in self.tags
        need_obstacle = "obstacle" in self.tags

        self._clear_kernel()

        min_distance_sq = (
            self.min_distance_sq if min_distance is None
            else float(min_distance) * float(min_distance)
        )
        
        # 光栅化粒子
        if need_fluid:
            self._rasterize_kernel(
                particles_x, particles_used, agent_pos, n_particles,
                float(min_distance_sq),  # 传递浮点标量
                float(self.min_height),
            )
        
        # 光栅化目标粒子
        if need_target and target_particles is not None and n_target > 0:
            self._rasterize_target_kernel(target_particles, agent_pos, n_target)

        if need_obstacle and obstacle_particles is not None and n_obstacle > 0:
            self._rasterize_obstacle_kernel(
                obstacle_particles, agent_pos, n_obstacle
            )
        
        # 读取结果
        fluid = torch.zeros((num_envs, self.M, self.N), dtype=DTYPE_TC, device=self.device)
        target = torch.zeros((num_envs, self.M, self.N), dtype=DTYPE_TC, device=self.device)
        obstacle = torch.zeros((num_envs, self.M, self.N), dtype=DTYPE_TC, device=self.device)
        self._read_grid_kernel(fluid, target, obstacle)
        
        # 根据 tags 组装输出
        channels = []
        for tag in self.tags:
            if tag == "fluid":
                channels.append(fluid)
            elif tag == "target":
                channels.append(target)
            elif tag == "obstacle":
                channels.append(obstacle)
            else:
                raise ValueError(
                    f"Unknown tag: {tag}. Supported tags: 'fluid', 'target', 'obstacle'"
                )
        
        return torch.stack(channels, dim=1).detach()
    
    def reset(self):
        """重置所有网格"""
        if self.built:
            self.grid_field.fill(0.0)
    
    # ==================== 可视化 ====================
    
    def visualize(self, env_id: int = 0, window_name: str = "GridSensor", scale: int = 6):
        """可视化单个环境的网格"""
        if not self.built:
            return
        
        grid_np = self.grid_field.to_numpy()
        fluid_np = grid_np['fluid'][env_id, :, :]
        target_np = grid_np['target'][env_id, :, :]
        obstacle_np = grid_np['obstacle'][env_id, :, :]
        
        # 创建 RGB 图像
        img = np.zeros((self.M, self.N, 3), dtype=np.uint8)
        
        # 根据 tags 显示
        if "fluid" in self.tags:
            img[:, :, 0] = (fluid_np * 255).astype(np.uint8)  # B - 液体
        if "target" in self.tags:
            img[:, :, 1] = (target_np * 255).astype(np.uint8)  # G - 目标
        if "obstacle" in self.tags:
            img[:, :, 2] = (obstacle_np * 255).astype(np.uint8)  # R - 障碍物
        
        # 重叠区域
        if "fluid" in self.tags and "target" in self.tags:
            overlap = (fluid_np > 0) & (target_np > 0)
            img[overlap, 0] = 255
            img[overlap, 1] = 255
        
        # 中心点
        center_i, center_j = self.M // 2, self.N // 2
        img[center_i-1:center_i+2, center_j-1:center_j+2] = [0, 0, 255]
        
        img_scaled = cv2.resize(img, (self.N * scale, self.M * scale), interpolation=cv2.INTER_NEAREST)
        img_scaled = cv2.flip(img_scaled, 0)
        
        cv2.imshow(window_name, img_scaled)
        cv2.waitKey(1)
    
    def visualize_multi(self, window_name: str = "GridSensor_MultiEnv", scale: int = 4, cols: int = 4):
        """可视化多环境的网格"""
        if not self.built:
            return
        
        grid_np = self.grid_field.to_numpy()
        fluid_np = grid_np['fluid']
        target_np = grid_np['target']
        obstacle_np = grid_np['obstacle']
        
        rows = (self.num_envs + cols - 1) // cols
        h, w = self.M * scale, self.N * scale
        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        
        for env_id in range(self.num_envs):
            row, col = env_id // cols, env_id % cols
            
            img = np.zeros((self.M, self.N, 3), dtype=np.uint8)
            
            if "fluid" in self.tags:
                img[:, :, 0] = (fluid_np[env_id] * 255).astype(np.uint8)
            if "target" in self.tags:
                img[:, :, 1] = (target_np[env_id] * 255).astype(np.uint8)
            if "obstacle" in self.tags:
                img[:, :, 2] = (obstacle_np[env_id] * 255).astype(np.uint8)
            
            if "fluid" in self.tags and "target" in self.tags:
                overlap = (fluid_np[env_id] > 0) & (target_np[env_id] > 0)
                img[overlap, 0] = 255
                img[overlap, 1] = 255
            
            center_i, center_j = self.M // 2, self.N // 2
            img[center_i-1:center_i+2, center_j-1:center_j+2] = [0, 0, 255]
            
            img_scaled = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
            img_scaled = cv2.flip(img_scaled, 0)
            
            cv2.putText(img_scaled, f"Env{env_id}", (5, 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            canvas[row*h:(row+1)*h, col*w:(col+1)*w] = img_scaled
        
        cv2.imshow(window_name, canvas)
        cv2.waitKey(1)
