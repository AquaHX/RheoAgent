"""Kinematic moving boundaries backed by analytic or mesh-SDF geometry."""

import numpy as np

from rheo.taichi_compat import ti
from rheo.macros import DTYPE_TI, EPS
import rheo.utils.geom as geom_utils


FRICTION_MODEL_COULOMB = 0
FRICTION_MODEL_NAVIER = 1
FRICTION_MODEL_HB_WALL_TRACTION = 2


@ti.data_oriented
class KinematicBoundary:
    """Moving boundary condition driven by an agent mesh.

    The boundary reads pose and velocity from the effector's Dynamic mesh. In
    Coulomb mode it also reads mesh friction. HB wall-traction mode uses the simulator's per-environment
    Herschel-Bulkley parameters and slip length. Contact uses
    either the full dynamic mesh SDF or an open-top frustum fitted from mesh
    vertices. It runs in grid_op, matching the formula-based CubeBoundary API.
    """

    def __init__(
        self,
        mesh,
        dx,
        geometry="analytic_frustum",
        friction_model="coulomb",
        slip_length=0.0,
        subgrid_diffusion_coefficient=0.1,
        contact_distance=0.0,
        interior_offset=0.0,
        timestep=0.0,
        material_context=None,
        weak_form_wall_force=False,
    ):
        self.mesh = mesh
        self.dx = dx
        self.geometry = str(geometry)
        if self.geometry not in ("analytic_frustum", "mesh_sdf"):
            raise ValueError(f"Unsupported kinematic boundary geometry: {geometry}")
        if self.geometry == "mesh_sdf" and not getattr(mesh, "has_dynamics", False):
            raise ValueError("mesh_sdf kinematic boundary requires a dynamic mesh SDF")
        self.interior_offset = (
            0.0
            if interior_offset is None or float(interior_offset) < 0.0
            else float(interior_offset)
        )
        self.cavity_contact_tolerance = self.interior_offset + max(
            0.0, float(getattr(mesh, "sdf_cell_size", 0.0))
        )
        # The wall-normal distance used to evaluate HB shear is a geometric
        # regularization, not the MPM grid resolution.  Using 0.5*dx here
        # makes the same cup look more slippery on a coarser grid.  A mesh
        # SDF cell is the available fixed geometric length; test stubs and
        # legacy meshes without one retain the old finite-volume fallback.
        sdf_cell_size = float(getattr(mesh, "sdf_cell_size", 0.0))
        self.use_fixed_wall_distance = sdf_cell_size > 0.0
        self.wall_control_distance = max(
            sdf_cell_size if sdf_cell_size > 0.0 else 0.5 * float(dx),
            1.0e-6,
        )
        self.slip_length = max(0.0, float(slip_length))
        if float(subgrid_diffusion_coefficient) < 0.0:
            raise ValueError("subgrid diffusion coefficient must be non-negative")
        self.subgrid_diffusion_coefficient = float(
            subgrid_diffusion_coefficient
        )
        self.contact_distance = max(0.0, float(contact_distance))
        self.timestep = max(0.0, float(timestep))
        self.material_context = material_context
        self.has_material_context = material_context is not None
        # Opt-in weak-form HB wall shear (mesh_sdf + hb_wall_traction only):
        # the impulse tau*dx^2*N(phi/dx)*dt is spread with the quadratic
        # B-spline of the wall distance (support 1.5 cells) and divided by
        # the node mass. Off keeps the 0.75dx smoothstep traction of the
        # paper runs.
        self.weak_form_wall_force = bool(weak_form_wall_force)
        self.wall_force_band = 1.5 * float(dx)

        if friction_model == "coulomb":
            self.friction_model = FRICTION_MODEL_COULOMB
        elif friction_model == "navier":
            self.friction_model = FRICTION_MODEL_NAVIER
        elif friction_model == "hb_wall_traction":
            if self.timestep <= 0.0:
                raise ValueError(
                    "hb_wall_traction requires a positive simulator timestep"
                )
            self.friction_model = FRICTION_MODEL_HB_WALL_TRACTION
        else:
            raise ValueError(
                f"Unsupported kinematic boundary friction model: {friction_model}"
            )
        self._fit_frustum_from_mesh()

    def _fit_frustum_from_mesh(self):
        vertices = np.asarray(self.mesh.init_vertices_np, dtype=np.float32)
        normals = np.asarray(self.mesh.init_vertex_normals_np, dtype=np.float32)
        y = vertices[:, 1]
        radii = np.linalg.norm(vertices[:, [0, 2]], axis=1)

        inner_bottom_y = self._estimate_inner_bottom_y(y, normals)
        y_max = float(y.max())
        y_min = min(inner_bottom_y + self.interior_offset, y_max)
        height = max(y_max - y_min, 1e-6)

        radial_dot = np.zeros_like(radii)
        nonzero = radii > 1e-6
        radial_dot[nonzero] = (
            normals[nonzero, 0] * vertices[nonzero, 0]
            + normals[nonzero, 2] * vertices[nonzero, 2]
        ) / radii[nonzero]

        inner_wall = (radial_dot < -0.25) & (radii > 1e-4)
        if inner_wall.sum() >= 2:
            slope, intercept = np.polyfit(y[inner_wall], radii[inner_wall], 1)
            bottom_radius = max(
                float(intercept + slope * y_min) - self.interior_offset,
                0.0,
            )
            top_radius = max(
                float(intercept + slope * y_max) - self.interior_offset,
                0.0,
            )
        else:
            band = max(height * 0.02, 1e-6)
            nonzero_radius = max(float(radii.max()) * 0.15, 1e-6)
            bottom_band = radii[
                (y >= y_min - band)
                & (y <= y_min + band)
                & (radii > nonzero_radius)
            ]
            top_band = radii[(y >= y_max - band) & (radii > nonzero_radius)]
            if bottom_band.size == 0:
                bottom_band = radii[
                    (y >= inner_bottom_y - band)
                    & (y <= inner_bottom_y + band)
                    & (radii > nonzero_radius)
                ]
            bottom_radius = max(
                float(np.quantile(bottom_band, 0.05)) - self.interior_offset,
                0.0,
            )
            top_radius = max(
                float(np.quantile(top_band, 0.05)) - self.interior_offset,
                0.0,
            )

        self.y_min = y_min
        self.y_max = y_max
        self.height = height
        self.bottom_radius = bottom_radius
        self.top_radius = top_radius
        self.radius_slope = (top_radius - bottom_radius) / height
        collision_band = max(float(self.dx) * 1.5, float(self.contact_distance))
        self.side_contact_band = collision_band
        self.bottom_contact_band = collision_band

    def _estimate_inner_bottom_y(self, y, normals):
        upward_face = normals[:, 1] > 0.75
        if upward_face.sum() == 0:
            return float(y.min())

        return float(y[upward_face].min())

    def _radius_at_y_np(self, y):
        y_clamped = min(max(float(y), self.y_min), self.y_max)
        return self.bottom_radius + self.radius_slope * (y_clamped - self.y_min)

    def inside_fitted_cavity_np(self, pos_local):
        """Classify local points against the mesh-fitted inner cup cavity."""
        pos_local = np.asarray(pos_local)
        y = pos_local[..., 1]
        radial = np.linalg.norm(pos_local[..., [0, 2]], axis=-1)
        y_clamped = np.clip(y, self.y_min, self.y_max)
        inner_radius = (
            self.bottom_radius
            + self.radius_slope * (y_clamped - self.y_min)
        )
        return (
            (y >= self.y_min)
            & (y <= self.y_max)
            & (radial <= inner_radius)
        )

    @ti.func
    def _inside_fitted_cavity(self, pos_local):
        """Taichi mirror used to stop the closure at the local rim plane."""
        y_min = ti.cast(self.y_min, DTYPE_TI)
        y_max = ti.cast(self.y_max, DTYPE_TI)
        y_clamped = ti.min(ti.max(pos_local[1], y_min), y_max)
        inner_radius = ti.cast(self.bottom_radius, DTYPE_TI) + ti.cast(
            self.radius_slope, DTYPE_TI
        ) * (y_clamped - y_min)
        radial = ti.sqrt(
            pos_local[0] * pos_local[0] + pos_local[2] * pos_local[2]
        )
        return (
            pos_local[1] >= y_min
            and pos_local[1] <= y_max
            and radial <= inner_radius
        )

    @ti.func
    def _inside_fitted_cavity_contact_region(self, pos_local):
        """Gate real-SDF inner-wall contact with fit/SDF uncertainty only."""
        y_min = ti.cast(self.y_min, DTYPE_TI)
        y_max = ti.cast(self.y_max, DTYPE_TI)
        tolerance = ti.cast(self.cavity_contact_tolerance, DTYPE_TI)
        y_clamped = ti.min(ti.max(pos_local[1], y_min), y_max)
        inner_radius = ti.cast(self.bottom_radius, DTYPE_TI) + ti.cast(
            self.radius_slope, DTYPE_TI
        ) * (y_clamped - y_min)
        radial = ti.sqrt(
            pos_local[0] * pos_local[0] + pos_local[2] * pos_local[2]
        )
        return (
            pos_local[1] >= y_min - tolerance
            and pos_local[1] <= y_max
            and radial <= inner_radius + tolerance
        )

    def side_contact_active_np(self, pos_local):
        """Debug/test mirror of the Taichi side-wall contact band."""
        radial = float(np.linalg.norm(pos_local[[0, 2]]))
        radius_at_y = self._radius_at_y_np(pos_local[1])
        side_phi = radial - radius_at_y
        return (
            pos_local[1] >= self.y_min
            and pos_local[1] <= self.y_max
            and side_phi >= -self.contact_distance
            and side_phi <= self.side_contact_band
        )

    def bottom_contact_active_np(self, pos_local):
        """Debug/test mirror of the Taichi finite bottom disk contact band."""
        radial = float(np.linalg.norm(pos_local[[0, 2]]))
        bottom_phi = self.y_min - float(pos_local[1])
        return (
            bottom_phi >= -self.contact_distance
            and bottom_phi <= self.bottom_contact_band
            and radial <= self.bottom_radius + self.bottom_contact_band
        )

    @ti.func
    def _wall_material_props(self, env_id):
        rho = ti.cast(1000.0, DTYPE_TI)
        mu = ti.cast(0.001, DTYPE_TI)
        yield_stress = ti.cast(0.0, DTYPE_TI)
        flow_index = ti.cast(1.0, DTYPE_TI)
        if ti.static(self.has_material_context):
            rho = self.material_context.particles_i[0].rho
            mu = self.material_context.particles_i[0].mu
            yield_stress = self.material_context.particles_i[0].yield_stress
            flow_index = self.material_context.particles_i[0].flow_index
            if self.material_context.use_per_env_params[env_id] == 1:
                rho *= self.material_context.mass_scale_per_env[env_id]
                mu = self.material_context.mu_per_env[env_id]
                yield_stress = self.material_context.yield_stress_per_env[env_id]
                flow_index = self.material_context.flow_index_per_env[env_id]
        return rho, mu, yield_stress, flow_index

    @ti.func
    def _regularized_hb_shear_rate(self, shear_rate):
        min_shear_rate = ti.cast(1e-6, DTYPE_TI)
        if ti.static(self.has_material_context):
            min_shear_rate = ti.cast(self.material_context.hb_min_shear_rate, DTYPE_TI)
        return ti.max(shear_rate, min_shear_rate)

    @ti.func
    def _hb_effective_viscosity(self, shear_rate, mu, yield_stress, flow_index):
        regularization = ti.cast(100.0, DTYPE_TI)
        max_viscosity = ti.cast(200.0, DTYPE_TI)
        if ti.static(self.has_material_context):
            regularization = ti.cast(self.material_context.hb_regularization, DTYPE_TI)
            max_viscosity = ti.cast(self.material_context.max_viscosity, DTYPE_TI)
        sr = self._regularized_hb_shear_rate(shear_rate)
        yield_term = yield_stress * (1.0 - ti.exp(-regularization * sr))
        n = ti.max(flow_index, 0.1)
        eta = yield_term / sr + ti.max(mu, 0.0) * (sr ** (n - 1.0))
        return ti.min(ti.max(eta, 1e-6), max_viscosity)

    @ti.func
    def _hb_wall_stress(self, shear_rate, mu, yield_stress, flow_index):
        return self._hb_effective_viscosity(
            shear_rate, mu, yield_stress, flow_index
        ) * self._regularized_hb_shear_rate(shear_rate)

    @ti.func
    def _wall_shear_distance(self, wall_distance, grid_floor):
        if ti.static(self.use_fixed_wall_distance):
            return ti.cast(self.wall_control_distance, DTYPE_TI)
        return ti.max(wall_distance, ti.cast(grid_floor * self.dx, DTYPE_TI))

    @ti.func
    def _surface_slip_velocity(self, env_id, rel_v_t, control_distance):
        slip = ti.cast(self.slip_length, DTYPE_TI)
        if ti.static(self.has_material_context):
            slip = self.material_context.slip_length_per_env[env_id]
        slip_ratio = slip / (slip + control_distance + EPS)
        return rel_v_t * slip_ratio

    @ti.func
    def _hb_wall_traction_velocity(
        self,
        env_id,
        rel_v_t,
        wall_distance,
        density,
        influence,
        mu,
        yield_stress,
        flow_index,
    ):
        """Apply the HB wall shear impulse to one surface control volume."""
        speed = rel_v_t.norm()
        result = rel_v_t
        if speed > EPS and influence > 0.0:
            slip = ti.cast(self.slip_length, DTYPE_TI)
            if ti.static(self.has_material_context):
                slip = self.material_context.slip_length_per_env[env_id]
            control_distance = self._wall_shear_distance(wall_distance, 0.5) + slip
            shear_rate = speed / ti.max(control_distance, EPS)
            shear_stress = self._hb_wall_stress(
                shear_rate, mu, yield_stress, flow_index
            )
            # 对部分填充节点取 V_i=m_i/rho、A_i=influence*V_i/dx，则
            # m_i*delta_u=tau*A_i*dt，节点质量约去但总动量仍随填充量缩放。
            delta_speed = (
                ti.cast(self.timestep, DTYPE_TI)
                * shear_stress
                * influence
                / ti.max(density * ti.cast(self.dx, DTYPE_TI), EPS)
            )
            new_speed = ti.max(speed - delta_speed, 0.0)
            result = rel_v_t * (new_speed / speed)
        return result

    @ti.func
    def _hb_subgrid_diffusion_velocity(
        self,
        env_id,
        rel_v_t,
        wall_distance,
        transition_weight,
        density,
        mu,
        yield_stress,
        flow_index,
    ):
        """Close unresolved cup-interior diffusion with an exact decay step."""
        result = rel_v_t
        speed = rel_v_t.norm()
        if speed > EPS and transition_weight > 0.0:
            slip = ti.cast(self.slip_length, DTYPE_TI)
            if ti.static(self.has_material_context):
                slip = self.material_context.slip_length_per_env[env_id]
            distance = self._wall_shear_distance(wall_distance, 0.5) + slip
            shear_rate = speed / ti.max(distance, EPS)
            eta_eff = self._hb_effective_viscosity(
                shear_rate, mu, yield_stress, flow_index
            )
            exponent = (
                ti.cast(self.subgrid_diffusion_coefficient, DTYPE_TI)
                * transition_weight
                * eta_eff
                * ti.cast(self.timestep, DTYPE_TI)
                / ti.max(density * distance * distance, EPS)
            )
            result = rel_v_t * ti.exp(-ti.min(exponent, 50.0))
        return result

    @ti.func
    def _hb_mesh_surface_velocity(
        self, env_id, rel_v_t, wall_distance, traction_band
    ):
        """Discretize the HB wall flux without damping the fluid bulk twice."""
        result = rel_v_t
        if wall_distance <= ti.cast(1.0e-6, DTYPE_TI):
            result = self._surface_slip_velocity(
                env_id,
                rel_v_t,
                ti.cast(self.wall_control_distance, DTYPE_TI),
            )
        elif wall_distance < traction_band:
            rho, mu, yield_stress, flow_index = self._wall_material_props(env_id)
            influence = self._surface_constraint_influence(
                wall_distance, traction_band
            )
            result = self._hb_wall_traction_velocity(
                env_id,
                rel_v_t,
                wall_distance,
                rho,
                influence,
                mu,
                yield_stress,
                flow_index,
            )
        return result

    @ti.func
    def _wall_force_weight(self, phi):
        """Quadratic B-spline of the signed node-to-wall distance in cells."""
        x = ti.abs(phi) / ti.cast(self.dx, DTYPE_TI)
        weight = ti.cast(0.0, DTYPE_TI)
        if x < 0.5:
            weight = 0.75 - x * x
        elif x < 1.5:
            weight = 0.5 * (1.5 - x) * (1.5 - x)
        return weight

    @ti.func
    def _hb_mesh_wall_force(self, env_id, rel_v_t, rel_v_n, phi, node_mass):
        """Apply the HB wall shear stress to one grid node as a boundary traction.

        Used only when ``weak_form_wall_force`` is on. In MPM weak form a
        traction t on the wall gives node i the impulse
        t * dx^2 * N(phi_i / dx) * dt. The B-spline weights of the nodes
        straddling a wall sum to one, so the total impulse is t * A * dt
        wherever the wall falls between nodes and however full the cells are.
        Dividing by the node's own mass keeps that momentum on the material.

        The stress is the HB shear stress across the unresolved boundary
        layer (control distance plus slip length). The normal velocity is
        returned unchanged: the wall does not resist separation.
        """
        new_v_t = rel_v_t
        new_v_n = rel_v_n
        weight = self._wall_force_weight(phi)
        if weight > 0.0:
            rho, mu, yield_stress, flow_index = self._wall_material_props(env_id)
            mass = node_mass
            if mass <= 0.0:
                # Callers without grid mass (tests, particle path) see a full cell.
                mass = rho * ti.cast(self.dx ** 3, DTYPE_TI)
            impulse_per_stress = (
                ti.cast(self.timestep * self.dx * self.dx, DTYPE_TI)
                * weight
                / ti.max(mass, EPS)
            )
            slip = ti.cast(self.slip_length, DTYPE_TI)
            if ti.static(self.has_material_context):
                slip = self.material_context.slip_length_per_env[env_id]
            control_distance = ti.max(
                self._wall_shear_distance(ti.abs(phi), 0.5) + slip, EPS
            )

            speed = rel_v_t.norm()
            if speed > EPS:
                shear_stress = self._hb_wall_stress(
                    speed / control_distance, mu, yield_stress, flow_index
                )
                new_speed = ti.max(speed - shear_stress * impulse_per_stress, 0.0)
                new_v_t = rel_v_t * (new_speed / speed)
        return new_v_t, new_v_n

    @ti.func
    def _impose_mesh_sdf_x_v(
        self, env_id, x, v, apply_wall_dynamics: ti.template(), node_mass
    ):
        phi = self.mesh.sdf(env_id, x)
        x_new = x
        v_new = v
        traction_band = ti.cast(0.75 * self.dx, DTYPE_TI)
        # Weak-form HB wall forces reach every node whose B-spline overlaps
        # the wall; the legacy traction stays inside 0.75dx.
        wall_band = traction_band
        if ti.static(
            self.weak_form_wall_force
            and apply_wall_dynamics
            and self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION
        ):
            wall_band = ti.cast(self.wall_force_band, DTYPE_TI)
        inside_cavity = False
        inside_cavity_contact_region = False
        subgrid_active = False
        if ti.static(apply_wall_dynamics):
            classify_cavity = phi > 0.0 and phi < traction_band
            if ti.static(
                self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION
                and self.subgrid_diffusion_coefficient > 0.0
            ):
                classify_cavity = classify_cavity or phi >= traction_band
            if classify_cavity:
                pos_local = geom_utils.inv_transform_by_trans_quat_ti(
                    x,
                    self.mesh.container.pos[env_id],
                    self.mesh.container.quat[env_id],
                )
                inside_cavity = self._inside_fitted_cavity(pos_local)
                inside_cavity_contact_region = (
                    self._inside_fitted_cavity_contact_region(pos_local)
                )
            if ti.static(
                self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION
                and self.subgrid_diffusion_coefficient > 0.0
            ):
                # The subgrid closure starts where the wall force's support
                # ends, so no node receives both wall terms.
                subgrid_active = phi >= wall_band and inside_cavity

        fluid_side_normal_contact = (
            phi > 0.0
            and phi < traction_band
            and inside_cavity_contact_region
        )

        if phi < wall_band or subgrid_active:
            normal_vec = self.mesh.normal(env_id, x)
            normal_norm = normal_vec.norm()
            if normal_norm > EPS:
                normal_vec = normal_vec / normal_norm
                surface_world = x - phi * normal_vec
                wall_v = self.mesh.collider_v(env_id, surface_world)
                rel_v = v - wall_v
                rel_v_n_scalar = rel_v.dot(normal_vec)
                rel_v_n = rel_v_n_scalar * normal_vec
                rel_v_t = rel_v - rel_v_n

                particle_clearance_contact = False
                if ti.static(not apply_wall_dynamics):
                    particle_clearance_contact = (
                        ti.static(self.contact_distance > 0.0)
                        and phi <= ti.cast(self.contact_distance, DTYPE_TI)
                        and rel_v_n_scalar < 0.0
                    )

                if phi <= 0.0 or particle_clearance_contact:
                    x_new = surface_world
                    if ti.static(not apply_wall_dynamics):
                        # Keep finite particle centers on the fluid side. Grid
                        # contact still applies the wall's zero-surface model.
                        projection_epsilon = ti.cast(
                            max(
                                self.contact_distance,
                                1.0e-6,
                                1.0e-4 * self.dx,
                            ),
                            DTYPE_TI,
                        )
                        x_new = surface_world + projection_epsilon * normal_vec
                    if rel_v_n_scalar < 0.0:
                        rel_v_n = ti.Vector.zero(DTYPE_TI, 3)
                    if ti.static(
                        self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION
                    ):
                        if ti.static(
                            apply_wall_dynamics and self.weak_form_wall_force
                        ):
                            separation = ti.max(rel_v_n_scalar, 0.0)
                            wall_v_t, separation = self._hb_mesh_wall_force(
                                env_id, rel_v_t, separation, phi, node_mass
                            )
                            rel_v_n = separation * normal_vec
                            if ti.abs(phi) <= ti.cast(1.0e-6, DTYPE_TI):
                                # A node on the real surface follows the Navier
                                # condition exactly; b = 0 is strictly no-slip.
                                rel_v_t = self._surface_slip_velocity(
                                    env_id,
                                    rel_v_t,
                                    ti.cast(self.wall_control_distance, DTYPE_TI),
                                )
                            else:
                                rel_v_t = wall_v_t
                        elif ti.static(apply_wall_dynamics):
                            rel_v_t = self._hb_mesh_surface_velocity(
                                env_id, rel_v_t, ti.abs(phi), traction_band
                            )
                    elif ti.static(self.friction_model == FRICTION_MODEL_NAVIER):
                        if ti.static(apply_wall_dynamics):
                            rel_v_t = self._surface_slip_velocity(
                                env_id,
                                rel_v_t,
                                ti.cast(self.wall_control_distance, DTYPE_TI),
                            )
                    elif ti.static(self.friction_model == FRICTION_MODEL_COULOMB):
                        friction = self.mesh.friction_field[env_id]
                        tangential_speed = rel_v_t.norm()
                        if tangential_speed > EPS and rel_v_n_scalar < 0.0:
                            rel_v_t = (
                                rel_v_t
                                / tangential_speed
                                * ti.max(
                                    0.0,
                                    tangential_speed + rel_v_n_scalar * friction,
                                )
                            )
                    v_new = wall_v + rel_v_n + rel_v_t
                elif ti.static(apply_wall_dynamics):
                    if fluid_side_normal_contact and rel_v_n_scalar < 0.0:
                        rel_v_n_scalar = ti.cast(0.0, DTYPE_TI)
                    if ti.static(
                        self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION
                    ):
                        if phi < wall_band:
                            if ti.static(self.weak_form_wall_force):
                                separation = ti.max(rel_v_n_scalar, 0.0)
                                rel_v_t, separation = self._hb_mesh_wall_force(
                                    env_id, rel_v_t, separation, phi, node_mass
                                )
                                if rel_v_n_scalar > 0.0:
                                    rel_v_n_scalar = separation
                            else:
                                rel_v_t = self._hb_mesh_surface_velocity(
                                    env_id, rel_v_t, phi, traction_band
                                )
                        elif subgrid_active:
                            rho, mu, yield_stress, flow_index = (
                                self._wall_material_props(env_id)
                            )
                            ramp_x = ti.min(
                                ti.max(
                                    (phi - wall_band) / traction_band,
                                    0.0,
                                ),
                                1.0,
                            )
                            transition_weight = ramp_x * ramp_x * (
                                3.0 - 2.0 * ramp_x
                            )
                            rel_v_t = self._hb_subgrid_diffusion_velocity(
                                env_id,
                                rel_v_t,
                                phi,
                                transition_weight,
                                rho,
                                mu,
                                yield_stress,
                                flow_index,
                            )
                        v_new = (
                            wall_v
                            + rel_v_n_scalar * normal_vec
                            + rel_v_t
                        )

        return x_new, v_new

    @ti.func
    def _surface_constraint_influence(self, wall_distance, contact_band):
        """Compact smoothstep weight centered on the analytic wall surface."""
        normalized_distance = ti.min(
            ti.max(wall_distance / ti.max(contact_band, EPS), 0.0),
            1.0,
        )
        smoothstep = normalized_distance * normalized_distance * (
            3.0 - 2.0 * normalized_distance
        )
        return 1.0 - smoothstep

    @ti.func
    def _impose_frustum_x_v(self, env_id, x, v, apply_wall_dynamics: ti.template()):
        """Impose an open-top frustum cup boundary in the agent local frame."""
        pos_local = geom_utils.inv_transform_by_trans_quat_ti(
            x,
            self.mesh.container.pos[env_id],
            self.mesh.container.quat[env_id],
        )

        y_min = ti.cast(self.y_min, DTYPE_TI)
        y_max = ti.cast(self.y_max, DTYPE_TI)
        bottom_radius = ti.cast(self.bottom_radius, DTYPE_TI)
        radius_slope = ti.cast(self.radius_slope, DTYPE_TI)
        contact_distance = ti.cast(self.contact_distance, DTYPE_TI)
        side_contact_band = ti.cast(self.side_contact_band, DTYPE_TI)
        bottom_contact_band = ti.cast(self.bottom_contact_band, DTYPE_TI)

        radial = ti.sqrt(pos_local[0] * pos_local[0] + pos_local[2] * pos_local[2])
        y_clamped = ti.min(ti.max(pos_local[1], y_min), y_max)
        radius_at_y = bottom_radius + radius_slope * (y_clamped - y_min)
        x_new = x
        v_new = v

        bottom_phi = y_min - pos_local[1]
        side_phi = radial - radius_at_y
        hit_bottom_solid = (
            bottom_phi >= -contact_distance
            and bottom_phi <= bottom_contact_band
            and radial <= bottom_radius + bottom_contact_band
        )
        hit_side_solid = (
            pos_local[1] >= y_min
            and pos_local[1] <= y_max
            and side_phi >= -contact_distance
            and side_phi <= side_contact_band
        )

        traction_band = ti.cast(0.75 * self.dx, DTYPE_TI)
        hit_bottom_fluid = (
            ti.static(self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION)
            and ti.static(apply_wall_dynamics)
            and pos_local[1] >= y_min
            and pos_local[1] - y_min <= traction_band
            and radial <= bottom_radius + traction_band
        )
        hit_side_fluid = (
            ti.static(self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION)
            and ti.static(apply_wall_dynamics)
            and pos_local[1] >= y_min
            and pos_local[1] <= y_max
            and side_phi <= 0.0
            and -side_phi <= traction_band
        )
        hit_bottom = hit_bottom_solid or hit_bottom_fluid
        hit_side = hit_side_solid or hit_side_fluid

        if hit_bottom or hit_side:
            pos_new_local = pos_local
            normal_local = ti.Vector([0.0, 1.0, 0.0], dt=DTYPE_TI)
            wall_distance = ti.abs(bottom_phi)
            wall_contact_band = bottom_contact_band
            traction_active = hit_bottom_fluid
            normal_contact_active = hit_bottom_solid
            if hit_bottom:
                pos_new_local[1] = y_min

            if hit_side and side_phi >= bottom_phi:
                inv_radial = ti.cast(1.0, DTYPE_TI) / ti.max(radial, EPS)
                new_xz = ti.Vector([pos_local[0], pos_local[2]], dt=DTYPE_TI)
                new_xz = new_xz * (radius_at_y / ti.max(radial, EPS))
                pos_new_local[0] = new_xz[0]
                pos_new_local[2] = new_xz[1]
                normal_local = ti.Vector(
                    [
                        -pos_local[0] * inv_radial,
                        radius_slope,
                        -pos_local[2] * inv_radial,
                    ],
                    dt=DTYPE_TI,
                )
                normal_local = geom_utils.normalize(normal_local)
                wall_distance = ti.abs(side_phi) / ti.sqrt(
                    1.0 + radius_slope * radius_slope
                )
                wall_contact_band = side_contact_band / ti.sqrt(
                    1.0 + radius_slope * radius_slope
                )
                traction_active = hit_side_fluid
                normal_contact_active = hit_side_solid

            normal_vec = geom_utils.transform_by_quat_ti(
                normal_local,
                self.mesh.container.quat[env_id],
            )
            normal_vec = geom_utils.normalize(normal_vec)

            surface_world = geom_utils.transform_by_trans_quat_ti(
                pos_new_local,
                self.mesh.container.pos[env_id],
                self.mesh.container.quat[env_id],
            )
            wall_v = self.mesh.collider_v(env_id, surface_world)
            rel_v = v - wall_v
            normal_component = rel_v.dot(normal_vec)

            should_update_velocity = (
                normal_contact_active and normal_component < 0
            )
            if ti.static(
                self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION
            ):
                if ti.static(apply_wall_dynamics):
                    should_update_velocity = True

            if should_update_velocity:
                if normal_contact_active and normal_component < 0:
                    x_new = surface_world
                rel_v_n = normal_component * normal_vec
                rel_v_t = rel_v - rel_v_n
                rel_v_t_norm = rel_v_t.norm()

                if ti.static(apply_wall_dynamics):
                    if ti.static(self.friction_model == FRICTION_MODEL_HB_WALL_TRACTION):
                        if traction_active:
                            rho, mu, yield_stress, flow_index = (
                                self._wall_material_props(env_id)
                            )
                            influence = self._surface_constraint_influence(
                                wall_distance, traction_band
                            )
                            rel_v_t = self._hb_wall_traction_velocity(
                                env_id,
                                rel_v_t,
                                wall_distance,
                                rho,
                                influence,
                                mu,
                                yield_stress,
                                flow_index,
                            )
                    elif ti.static(self.friction_model == FRICTION_MODEL_NAVIER):
                        rel_v_t = self._surface_slip_velocity(
                            env_id,
                            rel_v_t,
                            ti.cast(self.wall_control_distance, DTYPE_TI),
                        )
                    elif ti.static(self.friction_model == FRICTION_MODEL_COULOMB):
                        friction = self.mesh.friction_field[env_id]
                        rel_v_t_friction = rel_v_t
                        if rel_v_t_norm > EPS:
                            rel_v_t_friction = (
                                rel_v_t
                                / rel_v_t_norm
                                * ti.max(0.0, rel_v_t_norm + normal_component * friction)
                            )
                        rel_v_t = rel_v_t_friction

                if normal_contact_active and normal_component < 0:
                    rel_v_n = ti.Vector.zero(DTYPE_TI, 3)

                wall_adjusted_v = wall_v + rel_v_n + rel_v_t
                v_new = wall_adjusted_v

        return x_new, v_new

    @ti.func
    def impose_x_v(self, env_id, x, v, apply_wall_dynamics: ti.template()):
        if ti.static(self.geometry == "mesh_sdf"):
            # Without a grid node mass the weak-form wall force assumes a full cell.
            return self._impose_mesh_sdf_x_v(
                env_id, x, v, apply_wall_dynamics, ti.cast(-1.0, DTYPE_TI)
            )
        return self._impose_frustum_x_v(env_id, x, v, apply_wall_dynamics)

    @ti.func
    def collide(self, env_id, pos_world, mat_v, node_mass):
        """Apply the moving cup wall to the velocity of a grid node."""
        v_new = mat_v
        if ti.static(self.geometry == "mesh_sdf"):
            _, v_new = self._impose_mesh_sdf_x_v(
                env_id, pos_world, mat_v, True, node_mass
            )
        else:
            _, v_new = self._impose_frustum_x_v(env_id, pos_world, mat_v, True)
        return v_new

    @ti.func
    def impose_particle_x_v(self, env_id, x, v):
        if ti.static(self.friction_model == FRICTION_MODEL_COULOMB):
            return self.impose_x_v(env_id, x, v, True)
        return self.impose_x_v(env_id, x, v, False)
