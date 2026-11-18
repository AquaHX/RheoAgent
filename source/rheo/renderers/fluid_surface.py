# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""连续流体表面的粒子预处理（屏幕空间椭球渲染）。

为每个液体粒子计算 Laplacian 平滑位置与各向异性椭球 (Yu & Turk 2013)，
并用容器 SDF 约束椭球，使渲染表面贴住杯壁但不穿出杯壁。

邻域半径由 MPM 粒子间距决定，邻域不截断，因此表面不会整体偏移。
结果以 ``(N, 4, 4)`` 数组输出：``[位置, q1, q2, q3]``，``q`` 的 xyz 为
单位主轴，w 为该主轴半长，单位与渲染坐标一致。
"""

import numpy as np

from rheo.macros import DTYPE_TI
from rheo.taichi_compat import ti

# 每个哈希桶最多记录的粒子数；格子边长等于核半径时平均约 8 个。
_CELL_CAPACITY = 32
# 未使用粒子放到远处，几何着色器会把它们裁掉。
_PARKED_POSITION = 1000.0
# 3x3 对称矩阵 Jacobi 迭代轮数；6 轮已收敛到 float32 精度。
_JACOBI_SWEEPS = 6
# 弯曲壁面：椭球表面上采样壁面的方位数（每个方位取两个仰角）
_SIDE_SAMPLES = 8
_RAYS = 2 * _SIDE_SAMPLES
# 球面追踪（壁前与壁内）的最大步数；未收敛时停在当前位置（保守）
_TRACE_STEPS = 12


@ti.data_oriented
class FluidSurfaceBuilder:
    """GPU 上为液体粒子生成平滑位置与椭球主轴。

    Args:
        particle_spacing: 粒子间距 (m)，通常为 MPM 的 dx / 2
        smoothing: Laplacian 平滑强度，0 表示不平滑
        kernel_scale: 邻域半径 / 粒子间距
        radius_scale: 内部粒子椭球半径 / 粒子间距
        isolated_radius_scale: 孤立飞溅粒子球半径 / 粒子间距
        max_axis_ratio: 椭球最长轴与最短轴之比上限
        anisotropy_power: 主轴拉伸指数，越大表面粒子越扁
        wall_contact_scale: 粒子距壁小于该倍数间距时，椭球被拉伸到贴壁
        wall_overlap_scale: 贴壁椭球伸入壁内的深度 / 粒子间距。椭球顶部是圆的，
            恰好相切时液面会在壁前下塌，露出一条壁面缝隙；伸入部分被不透明的
            杯壁遮挡。薄壁处按 SDF 探测的局部壁厚进一步限制，见 wall_thickness_fraction
        wall_thickness_fraction: 伸入深度最多占局部壁厚的比例，其余留给弯曲壁面
            上椭球边缘的拱起，保证液面不从壁的另一侧露出
        wall_margin_scale: 非贴壁椭球与壁面保留的间隙 / 粒子间距
        max_wall_stretch: 贴壁时沿法向的最大拉伸倍数
        min_neighbors: 邻居少于该数时按孤立飞溅粒子画成球
        full_neighbors: 邻居多于该数时完全使用各向异性椭球
            （平坦自由表面上的粒子约有 18 个邻居）
    """

    def __init__(
        self,
        particle_spacing,
        smoothing=0.9,
        kernel_scale=2.0,
        radius_scale=1.0,
        isolated_radius_scale=0.75,
        max_axis_ratio=4.0,
        anisotropy_power=1.0,
        wall_contact_scale=1.0,
        wall_overlap_scale=0.5,
        wall_thickness_fraction=0.5,
        wall_margin_scale=0.05,
        max_wall_stretch=3.0,
        min_neighbors=6,
        full_neighbors=12,
    ):
        self.particle_spacing = float(particle_spacing)
        if not np.isfinite(self.particle_spacing) or self.particle_spacing <= 0.0:
            raise ValueError("particle_spacing must be a positive finite length")
        if not 0.0 <= smoothing <= 1.0:
            raise ValueError("smoothing must lie in [0, 1]")
        if full_neighbors <= min_neighbors:
            raise ValueError("full_neighbors must exceed min_neighbors")
        if not 0.0 <= wall_thickness_fraction <= 1.0:
            raise ValueError("wall_thickness_fraction must lie in [0, 1]")

        spacing = self.particle_spacing
        self.smoothing = float(smoothing)
        self.kernel_radius = float(kernel_scale) * spacing
        self.radius = float(radius_scale) * spacing
        self.isolated_radius = float(isolated_radius_scale) * spacing
        self.max_axis_ratio = float(max_axis_ratio)
        self.anisotropy_power = float(anisotropy_power)
        self.wall_contact_distance = float(wall_contact_scale) * spacing
        # 球面追踪判定击中壁面的距离
        self.trace_epsilon = 0.02 * spacing
        self.wall_overlap = float(wall_overlap_scale) * spacing
        self.wall_thickness_fraction = float(wall_thickness_fraction)
        # 壁厚探测深度：探到该深度仍在壁内的壁足够厚，不再限制伸入。
        self.wall_probe_depth = (
            self.wall_overlap / self.wall_thickness_fraction
            if self.wall_thickness_fraction > 0.0 else 0.0
        )
        self.wall_margin = float(wall_margin_scale) * spacing
        self.max_wall_stretch = float(max_wall_stretch)
        self.min_neighbors = int(min_neighbors)
        self.full_neighbors = int(full_neighbors)
        # 椭球沿壁法向的最小半厚度，避免被压成零厚度。
        self.min_wall_extent = 0.25 * self.radius
        # 超过该距离的碰撞体不可能接触椭球，跳过法向计算。
        self.wall_reach = self.wall_contact_distance + self.radius * self.max_axis_ratio
        # 远离所有碰撞体时记录的距离
        self.no_wall = 10.0 * self.wall_reach
        self.built = False

    def build(self, sim, fluid_body):
        """分配 GPU 缓冲区。

        Args:
            sim: 已 build 的 MPMSimulator，需提供 ``particles_render``
            fluid_body: ``(n_particles,)`` 每个粒子所属液体 body，非液体为 -1
        """
        fluid_body = np.asarray(fluid_body, dtype=np.int32)
        if fluid_body.shape != (sim.n_particles,):
            raise ValueError(
                f"fluid_body must have shape ({sim.n_particles},), got {fluid_body.shape}"
            )
        self.sim = sim
        self.n_per_env = int(sim.n_particles)
        self.n_total = int(sim.num_envs) * self.n_per_env
        self.table_size = 1 << int(np.ceil(np.log2(max(2 * self.n_total, 1024))))

        # 同一 Taichi 程序中，模拟器之后创建的场会落入新的 SNodeTree。
        self.fluid_body = ti.field(dtype=ti.i32, shape=self.n_per_env)
        self.fluid_body.from_numpy(fluid_body)
        self.cell_count = ti.field(dtype=ti.i32, shape=self.table_size)
        self.cell_items = ti.field(dtype=ti.i32, shape=(self.table_size, _CELL_CAPACITY))
        self.smooth_offset = ti.Vector.field(3, dtype=ti.f32, shape=self.n_total)
        self.shape = ti.Matrix.field(3, 3, dtype=ti.f32, shape=self.n_total)
        self.surface = ti.field(dtype=ti.f32, shape=(self.n_total, 4, 4))

        self.colliders = []
        for static in getattr(sim, "statics", []):
            if getattr(static, "has_dynamics", False):
                self.colliders.append(static)
        agent = getattr(sim, "agent", None)
        for effector in getattr(agent, "effectors", []) if agent is not None else []:
            mesh = getattr(effector, "mesh", None)
            if mesh is not None and getattr(mesh, "has_dynamics", False):
                self.colliders.append(mesh)
        # 每个碰撞体单独查询 SDF/法向并缓存，避免把所有 SDF 内联进同一个大 kernel
        # （项目关闭了 offline cache，大 kernel 每次启动都要重新编译）。
        n_walls = max(len(self.colliders), 1)
        self.wall_phi = ti.field(dtype=ti.f32, shape=(n_walls, self.n_total))
        self.wall_normal = ti.Vector.field(3, dtype=ti.f32, shape=(n_walls, self.n_total))
        # 逐个碰撞体拟合时的椭球中心与形状
        self.fit_pos = ti.Vector.field(3, dtype=ti.f32, shape=self.n_total)
        self.fit_shape = ti.Matrix.field(3, 3, dtype=ti.f32, shape=self.n_total)
        self.built = True

    def compute(self, render_offsets, render_scale):
        """读取 ``sim.particles_render`` 并返回 ``(N, 4, 4)`` float32 数组。

        Args:
            render_offsets: ``(num_envs, 3)`` 各环境在渲染坐标中的平移 (m)
            render_scale: 仿真米到渲染单位的比例
        """
        if not self.built:
            raise RuntimeError("FluidSurfaceBuilder.build() must be called first")
        offsets = np.ascontiguousarray(render_offsets, dtype=np.float32)
        if offsets.shape != (self.sim.num_envs, 3):
            raise ValueError(
                f"render_offsets must have shape ({self.sim.num_envs}, 3), got {offsets.shape}"
            )
        particles = self.sim.get_state_render()
        self._clear_cells()
        self._bin_particles(particles)
        self._smooth_and_shape(particles)
        for k, collider in enumerate(self.colliders):
            self._query_wall(particles, collider, k)
        self._init_fit(particles)
        for k, collider in enumerate(self.colliders):
            self._fit_wall(particles, collider, k)
        self._write(particles, offsets, float(render_scale))
        return self.surface.to_numpy()

    # ------------------------------------------------------------------ #
    # Spatial hash
    # ------------------------------------------------------------------ #

    @ti.func
    def _cell_of(self, x):
        return ti.floor(x / self.kernel_radius, ti.i32)

    @ti.func
    def _hash(self, env_id, cell):
        h = (
            ti.cast(cell[0], ti.u32) * ti.u32(73856093)
            ^ ti.cast(cell[1], ti.u32) * ti.u32(19349663)
            ^ ti.cast(cell[2], ti.u32) * ti.u32(83492791)
            ^ ti.cast(env_id, ti.u32) * ti.u32(2654435761)
        )
        return ti.cast(h % ti.u32(self.table_size), ti.i32)

    @ti.func
    def _is_fluid(self, particles: ti.template(), i):
        return particles[i].used != 0 and self.fluid_body[i % self.n_per_env] >= 0

    @ti.kernel
    def _clear_cells(self):
        for h in self.cell_count:
            self.cell_count[h] = 0

    @ti.kernel
    def _bin_particles(self, particles: ti.template()):
        for i in range(self.n_total):
            if self._is_fluid(particles, i):
                h = self._hash(i // self.n_per_env, self._cell_of(particles[i].x))
                slot = ti.atomic_add(self.cell_count[h], 1)
                if slot < _CELL_CAPACITY:
                    self.cell_items[h, slot] = i

    # ------------------------------------------------------------------ #
    # Surface reconstruction
    # ------------------------------------------------------------------ #

    @ti.func
    def _write_isotropic(self, i, pos, radius):
        self.surface[i, 0, 0] = pos[0]
        self.surface[i, 0, 1] = pos[1]
        self.surface[i, 0, 2] = pos[2]
        self.surface[i, 0, 3] = 1.0
        for k in ti.static(range(3)):
            for c in ti.static(range(3)):
                self.surface[i, k + 1, c] = 1.0 if c == k else 0.0
            self.surface[i, k + 1, 3] = radius

    @ti.func
    def _neighborhood(self, particles: ti.template(), i):
        """邻域加权一阶/二阶矩，坐标相对粒子 i，核为 1 - (d/h)^3。"""
        env_id = i // self.n_per_env
        body = self.fluid_body[i % self.n_per_env]
        xi = particles[i].x
        ci = self._cell_of(xi)
        h2 = self.kernel_radius * self.kernel_radius
        w_sum = 0.0
        count = 0
        first = ti.Vector([0.0, 0.0, 0.0])
        second = ti.Matrix.zero(ti.f32, 3, 3)
        for dx, dy, dz in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
            cell = ci + ti.Vector([dx, dy, dz])
            h = self._hash(env_id, cell)
            n = ti.min(self.cell_count[h], _CELL_CAPACITY)
            for k in range(n):
                j = self.cell_items[h, k]
                # 哈希碰撞的桶里可能混入其他格子/环境/液体的粒子。
                same = (
                    j // self.n_per_env == env_id
                    and self.fluid_body[j % self.n_per_env] == body
                    and (self._cell_of(particles[j].x) == cell).all()
                )
                if same:
                    r = particles[j].x - xi
                    d2 = r.dot(r)
                    if d2 < h2:
                        q = ti.sqrt(d2) / self.kernel_radius
                        w = 1.0 - q * q * q
                        w_sum += w
                        count += 1
                        first += w * r
                        second += w * r.outer_product(r)
        return w_sum, count, first, second

    @ti.func
    def _sym_eig3(self, matrix):
        """对称 3x3 矩阵的循环 Jacobi 分解，返回（未排序）特征值与列特征向量。

        旋转按 Numerical Recipes 11.1 逐元素更新，比矩阵乘法编译快得多。
        """
        a = matrix
        v = ti.Matrix.identity(ti.f32, 3)
        for _ in range(_JACOBI_SWEEPS):
            for p, q, r in ti.static(((0, 1, 2), (0, 2, 1), (1, 2, 0))):
                apq = a[p, q]
                if ti.abs(apq) > 1e-30:
                    theta = (a[q, q] - a[p, p]) / (2.0 * apq)
                    t = 1.0 / (ti.abs(theta) + ti.sqrt(theta * theta + 1.0))
                    if theta < 0.0:
                        t = -t
                    c = 1.0 / ti.sqrt(t * t + 1.0)
                    sn = t * c
                    arp = a[r, p]
                    arq = a[r, q]
                    a[p, p] -= t * apq
                    a[q, q] += t * apq
                    a[p, q] = 0.0
                    a[q, p] = 0.0
                    a[r, p] = c * arp - sn * arq
                    a[p, r] = a[r, p]
                    a[r, q] = c * arq + sn * arp
                    a[q, r] = a[r, q]
                    for row in ti.static(range(3)):
                        vp = v[row, p]
                        vq = v[row, q]
                        v[row, p] = c * vp - sn * vq
                        v[row, q] = sn * vp + c * vq
        return ti.Vector([a[0, 0], a[1, 1], a[2, 2]]), v

    @ti.func
    def _anisotropic_shape(self, cov, count):
        """返回椭球形状矩阵 E = R diag(L^2) R^T（体积保持）。"""
        blend = ti.math.clamp(
            (count - self.min_neighbors) / (self.full_neighbors - self.min_neighbors), 0.0, 1.0
        )
        shape = ti.Matrix.identity(ti.f32, 3) * self.isolated_radius * self.isolated_radius
        if blend > 0.0:
            eigvals, eigvecs = self._sym_eig3(cov)
            sigma_max = ti.sqrt(ti.max(eigvals.max(), 1e-20))
            sigma = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                s = ti.max(ti.sqrt(ti.max(eigvals[k], 0.0)), sigma_max / self.max_axis_ratio)
                sigma[k] = ti.pow(s / sigma_max, self.anisotropy_power)
            mean = ti.pow(sigma[0] * sigma[1] * sigma[2], 1.0 / 3.0)
            shape = ti.Matrix.zero(ti.f32, 3, 3)
            for k in ti.static(range(3)):
                axis = ti.Vector([eigvecs[0, k], eigvecs[1, k], eigvecs[2, k]])
                length = (1.0 - blend) * self.isolated_radius + blend * self.radius * sigma[k] / mean
                shape += length * length * axis.outer_product(axis)
        return shape

    @ti.kernel
    def _query_wall(self, particles: ti.template(), collider: ti.template(), k: ti.i32):
        """原始粒子位置处的壁面距离与法向；离壁很远时不算法向。"""
        for i in range(self.n_total):
            if self._is_fluid(particles, i):
                env_id = i // self.n_per_env
                x = particles[i].x
                pos = ti.Vector([x[0], x[1], x[2]], dt=DTYPE_TI)
                phi = ti.cast(collider.sdf(env_id, pos), ti.f32)
                normal = ti.Vector([0.0, 0.0, 0.0])
                if phi < self.wall_reach:
                    normal = collider.normal(env_id, pos).cast(ti.f32)
                else:
                    phi = self.no_wall
                self.wall_phi[k, i] = phi
                self.wall_normal[k, i] = normal

    @ti.kernel
    def _init_fit(self, particles: ti.template()):
        """贴壁粒子的邻域被壁面截断，平滑位移沿法向的分量会把表面拉离壁面，先去掉。

        剩下的切向位移可能把中心推向同一碰撞体的另一面（如斜壁滑向碗底）。
        位移不超过最近壁距的一半：SDF 是 1-Lipschitz 的，中心到任何壁面的距离
        至少保留一半。正好落在壁面上的粒子（Pouring 的边界层）仍可沿壁平滑。
        """
        for i in range(self.n_total):
            if self._is_fluid(particles, i):
                offset = self.smooth_offset[i]
                phi_min = self.no_wall
                for k in ti.static(range(len(self.colliders))):
                    phi_min = ti.min(phi_min, self.wall_phi[k, i])
                    if self.wall_phi[k, i] < self.wall_contact_distance:
                        n = self.wall_normal[k, i]
                        offset -= offset.dot(n) * n
                if phi_min > self.trace_epsilon:
                    length = offset.norm()
                    if length > 0.5 * phi_min:
                        offset *= 0.5 * phi_min / length
                self.fit_pos[i] = particles[i].x + offset
                self.fit_shape[i] = self.shape[i]

    @ti.func
    def _squash(self, shape, n, target):
        """把椭球沿单位方向 n 的半宽缩放到 target。"""
        extent = ti.sqrt(ti.max(n.dot(shape @ n), 1e-20))
        a = ti.Matrix.identity(ti.f32, 3) + (target / extent - 1.0) * n.outer_product(n)
        return a @ shape @ a

    @ti.func
    def _tangent(self, normal, j):
        """壁面切平面内第 j 个方位（共 _SIDE_SAMPLES 个）的单位向量。"""
        helper = ti.Vector([1.0, 0.0, 0.0])
        if ti.abs(normal[0]) > 0.9:
            helper = ti.Vector([0.0, 1.0, 0.0])
        t1 = (helper - helper.dot(normal) * normal).normalized()
        t2 = normal.cross(t1)
        angle = 2.0 * np.pi * (j % _SIDE_SAMPLES) / _SIDE_SAMPLES
        return ti.cos(angle) * t1 + ti.sin(angle) * t2

    @ti.func
    def _surface_sample(self, center, shape, normal, j):
        """椭球表面上朝壁一侧的第 j 个采样点。

        取方向 w 上的支撑点 c + E w / sqrt(w^T E w)；w 在 8 个方位上，
        分别与壁面切平面成 45 度（偏向壁内）和 0 度。
        """
        w = self._tangent(normal, j)
        if j < _SIDE_SAMPLES:
            w = (w - normal).normalized()
        return center + (shape @ w) / ti.sqrt(ti.max(w.dot(shape @ w), 1e-20))

    @ti.func
    def _footprint_origin(self, center, shape, normal, j):
        """与中心同高、沿切向偏移椭球半宽的一半和全部的第 j 个点。

        从这些点沿 -n 测壁厚，覆盖椭球伸入壁内的整片区域。
        """
        u = self._tangent(normal, j)
        reach = 0.5 * (1 + j // _SIDE_SAMPLES)
        return center + reach * ti.sqrt(ti.max(u.dot(shape @ u), 0.0)) * u

    @ti.func
    def _march(self, collider: ti.template(), env_id, origin, direction, length):
        """沿射线球面追踪到第一处壁面，再穿过该壁；返回 (击中距离, 沿射线壁厚下界)。

        壁外每步前进当前 SDF 值，不会跨过薄壁；SDF 分辨率不足、壁内几乎不为负的
        薄壁也能停在壁前。击中点距真实壁面不超过 trace_epsilon，故从 3 倍处开始
        穿壁：那里仍不在壁内说明射线只是擦过壁面，不算击中。壁内每步前进
        max(|phi|, trace_epsilon)，直到出壁 (phi >= 0)；掠射时 |phi| 很小，
        最小步长保证能走完。结果减去 trace_epsilon 作为壁厚下界，超过
        wall_probe_depth 即视为厚壁。未击中时距离为 length。
        壁外、壁内共用一个循环，SDF 只内联一次（编译更快）。
        """
        eps = self.trace_epsilon
        t = 0.0
        hit = length
        depth = 3.0 * eps
        inside = False
        done = length <= 1e-6
        for _ in range(2 * _TRACE_STEPS):
            if not done:
                q = origin + (t + depth) * direction if inside else origin + t * direction
                phi = ti.cast(
                    collider.sdf(env_id, ti.Vector([q[0], q[1], q[2]], dt=DTYPE_TI)), ti.f32
                )
                if not inside:
                    if phi < eps:
                        hit = t
                        inside = True
                    else:
                        t += phi
                        if t >= length:
                            done = True
                elif phi >= 0.0:
                    if depth <= 3.0 * eps:
                        hit = length
                        depth = self.wall_probe_depth + eps
                    done = True
                elif depth >= self.wall_probe_depth + eps:
                    done = True
                else:
                    depth += ti.max(-phi, eps)
        return ti.min(hit, length), ti.min(depth - eps, self.wall_probe_depth)

    @ti.func
    def _wall_allowance(self, contact, thickness):
        """贴壁粒子可伸入壁内的深度（受局部壁厚限制）；其余粒子须与壁留出间隙。"""
        allowance = -self.wall_margin
        if contact:
            allowance = ti.min(self.wall_overlap, self.wall_thickness_fraction * thickness)
        return allowance

    @ti.kernel
    def _fit_wall(self, particles: ti.template(), collider: ti.template(), k: ti.i32):
        """按一个碰撞体约束椭球：贴壁粒子伸入壁内一小段，其余只防止穿壁。

        先按最近点的切平面沿法向缩放；再从中心向椭球表面采样点追踪壁面，
        沿各方向压缩，处理弯曲壁面、转角和薄壁（如碗底圈足上方的薄槽）。
        伸入深度不超过沿该方向壁厚的 wall_thickness_fraction，液面不会从壁的
        另一侧露出。
        """
        for i in range(self.n_total):
            if self._is_fluid(particles, i) and self.wall_phi[k, i] < self.wall_reach:
                env_id = i // self.n_per_env
                x_raw = particles[i].x
                phi_raw = self.wall_phi[k, i]
                n = self.wall_normal[k, i]
                x = self.fit_pos[i]
                shape = self.fit_shape[i]
                contact = phi_raw < self.wall_contact_distance

                # 一个循环里分段，使 SDF 只在 _march 一处内联（编译更快）：
                #   0                 中心正下方的壁厚
                #   1 ~ R             朝各表面采样点的壁厚
                #   R+1 ~ 2R          椭球覆盖范围内沿 -n 的壁厚（如碗底圈足上方的薄槽）
                #   2R+1              按最近点的切平面沿法向缩放（贴壁粒子伸入壁内）
                #   2R+2 ~ 3R+1       向各表面采样点追踪，按第一处壁面压缩
                thinnest = self.wall_probe_depth
                allowance = -self.wall_margin
                phi_center = phi_raw + n.dot(x - x_raw)
                for step in range(3 * _RAYS + 2):
                    origin = x
                    d = -n
                    length = 0.0
                    if step == 0:
                        if contact:
                            origin = x_raw
                            length = phi_raw + self.wall_contact_distance
                    elif step <= 2 * _RAYS:
                        if contact:
                            if step <= _RAYS:
                                ray = self._surface_sample(x, shape, n, step - 1) - x
                                length = ray.norm()
                                d = ray / ti.max(length, 1e-12)
                            else:
                                origin = self._footprint_origin(x, shape, n, step - 1 - _RAYS)
                                length = phi_center + self.wall_contact_distance
                    elif step >= 2 * _RAYS + 2:
                        ray = self._surface_sample(x, shape, n, step - 2 * _RAYS - 2) - x
                        length = ray.norm()
                        d = ray / ti.max(length, 1e-12)

                    hit, thickness = self._march(collider, env_id, origin, d, length)

                    if step <= 2 * _RAYS:
                        if hit < length:
                            thinnest = ti.min(thinnest, thickness)
                    elif step == 2 * _RAYS + 1:
                        allowance = self._wall_allowance(contact, thinnest)
                        # 平滑位移只有 1~2 mm，壁面在此尺度内近似为平面
                        phi = phi_center
                        extent = ti.sqrt(ti.max(n.dot(shape @ n), 1e-20))
                        target = ti.min(extent, phi + allowance)
                        if contact:
                            target = ti.min(phi + allowance, extent * self.max_wall_stretch)
                        if target < self.min_wall_extent:
                            # 中心离壁太近：沿法向推出，保证最小厚度。
                            x += (self.min_wall_extent - target) * n
                            target = self.min_wall_extent
                        shape = self._squash(shape, n, target)
                    elif hit < length:
                        limit = hit + ti.min(allowance, self._wall_allowance(contact, thickness))
                        if limit < length:
                            extent_d = ti.sqrt(ti.max(d.dot(shape @ d), 1e-20))
                            shape = self._squash(
                                shape, d, ti.max(extent_d * limit / length, self.min_wall_extent)
                            )
                self.fit_pos[i] = x
                self.fit_shape[i] = shape

    @ti.kernel
    def _smooth_and_shape(self, particles: ti.template()):
        for i in range(self.n_total):
            if self._is_fluid(particles, i):
                w_sum, count, first, second = self._neighborhood(particles, i)
                mean = ti.Vector([0.0, 0.0, 0.0])
                cov = ti.Matrix.zero(ti.f32, 3, 3)
                if w_sum > 0.0:
                    mean = first / w_sum
                    cov = second / w_sum - mean.outer_product(mean)
                self.smooth_offset[i] = self.smoothing * mean
                self.shape[i] = self._anisotropic_shape(cov, count)

    @ti.kernel
    def _write(
        self, particles: ti.template(), offsets: ti.types.ndarray(), scale: ti.f32
    ):
        for i in range(self.n_total):
            env_id = i // self.n_per_env
            offset = ti.Vector([offsets[env_id, 0], offsets[env_id, 1], offsets[env_id, 2]])
            if particles[i].used == 0:
                parked = ti.Vector([_PARKED_POSITION + i, _PARKED_POSITION, _PARKED_POSITION])
                self._write_isotropic(i, parked, 1e-4)
            elif self.fluid_body[i % self.n_per_env] < 0:
                self._write_isotropic(i, (particles[i].x + offset) * scale, self.radius * scale)
            else:
                eigvals, eigvecs = self._sym_eig3(self.fit_shape[i])
                pos = (self.fit_pos[i] + offset) * scale
                self.surface[i, 0, 0] = pos[0]
                self.surface[i, 0, 1] = pos[1]
                self.surface[i, 0, 2] = pos[2]
                self.surface[i, 0, 3] = 1.0
                for k in ti.static(range(3)):
                    for c in ti.static(range(3)):
                        self.surface[i, k + 1, c] = eigvecs[c, k]
                    self.surface[i, k + 1, 3] = ti.sqrt(ti.max(eigvals[k], 1e-12)) * scale
