from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
import math
import os
import torch
from dataclasses import dataclass
from rheo.utils.misc import *
from rheo.utils.misc import is_headless
from rheo.macros import *
from rheo.boundaries import KinematicBoundary, create_boundary
from rheo.utils.mpm_domain import MPMDomain
from rheo.simulators.particle_redistribution import ParticleRedistribution, validate_redistribution_iterations

# Opt-in boundary-impulse diagnostics (RHEO_BOUNDARY_IMPULSES=1 before the simulator is built).
# Each channel accumulates the momentum (kg m/s, world frame) that one boundary imparts to the
# material; the cup channels divided by the elapsed time give the force a wrist sensor carries.
BOUNDARY_IMPULSE_CHANNELS = ('cup_grid', 'cup_particle', 'agent', 'statics', 'domain', 'velocity_clamp')
IMPULSE_CUP_GRID, IMPULSE_CUP_PARTICLE, IMPULSE_AGENT, IMPULSE_STATICS, IMPULSE_DOMAIN, IMPULSE_CLAMP = range(6)


@dataclass(frozen=True)
class MPMTimestep:
    dt: float
    n_substeps: int
    dt_limit: float
    advective_dt_limit: float
    viscous_dt_limit: float | None


def compute_mpm_timestep(
    grid_cell_size,
    simulator_step_time=2e-3,
    dt_safety_factor=1.0,
    dim=3,
    min_density=None,
    max_dynamic_viscosity=None,
):
    if grid_cell_size <= 0:
        raise ValueError("grid_cell_size must be positive")
    if simulator_step_time <= 0:
        raise ValueError("simulator_step_time must be positive")
    if dt_safety_factor <= 0:
        raise ValueError("dt_safety_factor must be positive")
    if dim <= 0:
        raise ValueError("dim must be positive")
    if (min_density is None) != (max_dynamic_viscosity is None):
        raise ValueError(
            "min_density and max_dynamic_viscosity must be provided together"
        )

    advective_dt_limit = dt_safety_factor * 2e-2 * grid_cell_size
    viscous_dt_limit = None
    if min_density is not None:
        if min_density <= 0:
            raise ValueError("min_density must be positive")
        if max_dynamic_viscosity <= 0:
            raise ValueError("max_dynamic_viscosity must be positive")
        viscous_dt_limit = (
            min_density * grid_cell_size ** 2
            / (2.0 * dim * max_dynamic_viscosity)
        )

    dt_limit = min(
        limit
        for limit in (advective_dt_limit, viscous_dt_limit)
        if limit is not None
    )
    n_substeps = max(1, math.ceil(simulator_step_time / dt_limit))
    return MPMTimestep(
        dt=simulator_step_time / n_substeps,
        n_substeps=n_substeps,
        dt_limit=dt_limit,
        advective_dt_limit=advective_dt_limit,
        viscous_dt_limit=viscous_dt_limit,
    )


def compute_flip_pic_ratio(timestep, damping_rate):
    if timestep <= 0.0:
        raise ValueError("timestep must be positive")
    if damping_rate is None:
        return 0.0
    if not math.isfinite(damping_rate) or damping_rate < 0.0:
        raise ValueError("FLIP/PIC damping rate must be finite and non-negative")
    return math.exp(-float(damping_rate) * float(timestep))


def validate_active_particle_bounds(x, used, domain_min, domain_max, dx, dim):
    active_x = x[np.asarray(used).astype(bool)]
    if len(active_x) == 0:
        return
    stencil_margin = 1.5 * dx
    domain_lower = np.asarray(domain_min[:dim], dtype=active_x.dtype) + stencil_margin
    domain_upper = np.asarray(domain_max[:dim], dtype=active_x.dtype) - stencil_margin
    lower = active_x[:, :dim].min(axis=0)
    upper = active_x[:, :dim].max(axis=0)
    if np.any(lower < domain_lower) or np.any(upper > domain_upper):
        raise ValueError(
            "Adaptive particles are outside the stencil-safe MPM domain: "
            f"particle_bounds=({lower}, {upper}), "
            f"safe_domain=({domain_lower}, {domain_upper})"
        )


@ti.func
def should_use_herschel_bulkley(yield_stress, flow_index):
    return yield_stress > 0.0 or ti.abs(flow_index - 1.0) > 1e-6


def resolve_material_override(values, count, default):
    if values is None:
        return np.full(count, default, dtype=DTYPE_NP)
    return np.broadcast_to(np.asarray(values, dtype=DTYPE_NP), (count,)).copy()

@ti.data_oriented
class MPMSimulator:
    def __init__(
        self,
        dim,
        domain_min,
        domain_max,
        grid_cell_size,
        gravity,
        max_episode_steps,
        num_envs=1,
        simulator_step_time=2e-3,
        dt_safety_factor=1.0,
        max_viscosity=200.0,
        min_density=None,
        max_dynamic_viscosity=None,
        implicit_viscosity_enabled=False,
        implicit_viscosity_iterations=8,
        implicit_viscosity_theta=1.0,
        flip_pic_damping_rate=None,
        particle_redistribution_iterations=0,
        liquid_j_bounds=None,
    ):
        """
        MPM Simulator with GPU parallel environment support (inference-only mode).
        
        Args:
            num_envs: Number of parallel environments (default 1 for backward compatibility)
        """
        self.num_envs = num_envs
        
        self.dim       = dim
        self.gravity   = ti.Vector(gravity)

        self.block_size          = 8
        self.domain              = MPMDomain(tuple(domain_min), tuple(domain_max), grid_cell_size, self.block_size)
        self.res                 = self.domain.grid_resolution[:self.dim]
        self.domain_min          = self.domain.domain_min
        self.domain_max          = self.domain.domain_max
        self.domain_origin       = ti.Vector(self.domain_min[:self.dim])
        self.allocated_domain_size = self.domain.allocated_size
        self.dx                  = self.domain.dx
        self.inv_dx              = 1.0 / self.dx
        
        # 粒子体积 (m³) - 3D体积计算
        self.particle_size       = self.dx * 0.5  # 粒子直径 (m)
        self.p_vol               = self.particle_size ** dim  # 粒子体积 (m³ for 3D, m² for 2D)
        
        timestep_min_density = min_density
        timestep_max_dynamic_viscosity = max_dynamic_viscosity
        if implicit_viscosity_enabled:
            # The implicit solve removes the explicit diffusion CFL
            # restriction.  Keep the advective CFL as the only substep limit.
            timestep_min_density = None
            timestep_max_dynamic_viscosity = None

        timestep = compute_mpm_timestep(
            grid_cell_size=self.dx,
            simulator_step_time=simulator_step_time,
            dt_safety_factor=dt_safety_factor,
            dim=dim,
            min_density=timestep_min_density,
            max_dynamic_viscosity=timestep_max_dynamic_viscosity,
        )
        self.simulator_step_time = simulator_step_time
        self.dt_safety_factor = dt_safety_factor
        self.dt_suggested = timestep.dt_limit
        self.n_substeps = timestep.n_substeps
        self.dt = timestep.dt

        if not isinstance(implicit_viscosity_enabled, (bool, np.bool_)):
            raise ValueError("implicit_viscosity_enabled must be boolean")
        if int(implicit_viscosity_iterations) < 1:
            raise ValueError("implicit_viscosity_iterations must be positive")
        if not math.isfinite(float(implicit_viscosity_theta)) or not 0.0 < float(implicit_viscosity_theta) <= 1.0:
            raise ValueError("implicit_viscosity_theta must be in (0, 1]")
        self.implicit_viscosity_enabled = bool(implicit_viscosity_enabled)
        if self.implicit_viscosity_enabled and self.dim != 3:
            raise ValueError("implicit viscosity currently requires dim=3")
        self.implicit_viscosity_iterations = int(implicit_viscosity_iterations)
        self.implicit_viscosity_theta = float(implicit_viscosity_theta)
        self.flip_pic_enabled = flip_pic_damping_rate is not None
        self.flip_pic_damping_rate = flip_pic_damping_rate
        self.flip_pic_ratio = compute_flip_pic_ratio(self.dt, flip_pic_damping_rate)
        if self.implicit_viscosity_enabled:
            print(
                "===>  Implicit viscosity enabled: "
                f"CG iterations={self.implicit_viscosity_iterations}, "
                f"theta={self.implicit_viscosity_theta:.3g}"
            )
        if self.flip_pic_enabled:
            print(
                "===>  FLIP/APIC transfer enabled: "
                f"rate={self.flip_pic_damping_rate:.6g}/s, "
                f"substep FLIP ratio={self.flip_pic_ratio:.9f}"
            )

        self.particle_redistribution_iterations = validate_redistribution_iterations(
            particle_redistribution_iterations
        )
        if self.particle_redistribution_iterations and self.dim != 3:
            raise ValueError("particle redistribution requires dim=3")
        self.particle_redistribution = None
        self.max_episode_steps   = max_episode_steps

        # Sparse grid configuration (experimental)
        self.n_blocks = self.domain.block_resolution
        
        # Adaptive block tracking for optimized reset
        self._use_block_tracking = True
        
        if not math.isfinite(max_viscosity) or max_viscosity <= 0.0:
            raise ValueError("max_viscosity must be finite and positive")
        # Global effective-viscosity limit (Pa·s); viscous CFL uses this
        # same configured bound when enabled.
        self.max_viscosity = float(max_viscosity)
        # Optional (min, max) bounds on the liquid volume ratio J; None keeps J free.
        if liquid_j_bounds is not None:
            j_min, j_max = (float(v) for v in liquid_j_bounds)
            if not 0.0 < j_min < 1.0 < j_max or not math.isfinite(j_max):
                raise ValueError("liquid_j_bounds must satisfy 0 < min < 1 < max")
            liquid_j_bounds = (j_min, j_max)
        self.liquid_j_bounds = liquid_j_bounds
        self.liquid_j_clamped = liquid_j_bounds is not None
        self.liquid_j_min, self.liquid_j_max = liquid_j_bounds or (0.0, 0.0)
        self.hb_regularization = 100.0
        self.hb_min_shear_rate = 1e-6
        self.slip_length_per_env = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        for env_id in range(self.num_envs):
            self.slip_length_per_env[env_id] = 0.0
        self.viscosity_cfl_safety = 0.0
        self.material_diagnostics_enabled = False
        # Off by default: the kernels then compile without the impulse terms.
        self.boundary_impulse_diagnostics = os.environ.get('RHEO_BOUNDARY_IMPULSES', '0') == '1'
        self.boundary_impulses = None
        if self.boundary_impulse_diagnostics:
            if self.dim != 3:
                raise ValueError('boundary impulse diagnostics require dim=3')
            self.boundary_impulses = ti.Vector.field(
                self.dim, dtype=DTYPE_TI, shape=(self.num_envs, len(BOUNDARY_IMPULSE_CHANNELS))
            )
            self.boundary_impulses.fill(0)

        self.boundary      = None
        self.kinematic_boundary = None
        self.has_kinematic_boundary = False
        self.has_particles = False

    def setup_boundary(self, **kwargs):
        self.boundary = create_boundary(**kwargs)

    def build(self, agent, statics, particles):
        # default boundary
        if self.boundary is None:
            lower, upper = self.domain.fit_unit_box_bounds(
                (0.05, 0.05, 0.05),
                (0.95, 0.95, 0.95),
            )
            self.boundary = create_boundary(lower=lower, upper=upper)

        # statics
        self.n_statics = len(statics)
        self.statics = statics

        # particles and bodies
        if particles is not None:
            self.has_particles = True
            self.n_particles = len(particles['x'])
            self.setup_particle_fields()
            self.setup_grid_fields()
            self.init_particles_and_bodies(particles)
        else:
            self.has_particles = False
            self.n_particles = 0

        # agent
        self.agent = agent
        self.has_agent = agent is not None
        if self.has_agent:
            self.agent_collide_grid = agent.collide_type in ['grid', 'both']
            self.agent_collide_particle = agent.collide_type in ['particle', 'both']
            self.has_kinematic_boundary = (
                getattr(agent, 'kinematic_boundary_enabled', False)
                and len(agent.effectors) > 0
                and getattr(agent.effectors[0], 'mesh', None) is not None
            )
            if self.has_kinematic_boundary:
                for env_id in range(self.num_envs):
                    self.slip_length_per_env[env_id] = max(
                        0.0,
                        float(getattr(agent, 'kinematic_boundary_slip_length', 0.0)),
                    )
                self.kinematic_boundary = KinematicBoundary(
                    mesh=agent.effectors[0].mesh,
                    dx=self.dx,
                    geometry=getattr(
                        agent, 'kinematic_boundary_geometry', 'analytic_frustum'
                    ),
                    friction_model=getattr(
                        agent, 'kinematic_boundary_friction_model', 'coulomb'
                    ),
                    slip_length=getattr(
                        agent, 'kinematic_boundary_slip_length', 0.0
                    ),
                    subgrid_diffusion_coefficient=getattr(
                        agent,
                        'kinematic_boundary_subgrid_diffusion_coefficient',
                        0.1,
                    ),
                    contact_distance=getattr(
                        agent, 'kinematic_boundary_contact_distance', 0.0
                    ),
                    interior_offset=getattr(
                        agent, 'kinematic_boundary_interior_offset', 0.0
                    ),
                    timestep=self.dt,
                    material_context=self,
                    weak_form_wall_force=bool(getattr(
                        agent, 'kinematic_boundary_weak_form_wall_force', False
                    )),
                )
            else:
                self.kinematic_boundary = None
        else:
            self.agent_collide_grid = False
            self.agent_collide_particle = False
            self.has_kinematic_boundary = False
            self.kinematic_boundary = None

        # step counter
        self.step_count = 0

    def setup_particle_fields(self):
        # particle state (no time dimension - single buffer for inference)
        particle_state = ti.types.struct(
            x     = ti.types.vector(self.dim, DTYPE_TI),  # position
            v     = ti.types.vector(self.dim, DTYPE_TI),  # velocity
            C     = ti.types.matrix(self.dim, self.dim, DTYPE_TI),  # affine velocity field
            F     = ti.types.matrix(self.dim, self.dim, DTYPE_TI),  # deformation gradient
            F_tmp = ti.types.matrix(self.dim, self.dim, DTYPE_TI),  # temp deformation gradient
            U     = ti.types.matrix(self.dim, self.dim, DTYPE_TI),  # SVD
            V     = ti.types.matrix(self.dim, self.dim, DTYPE_TI),  # SVD
            S     = ti.types.matrix(self.dim, self.dim, DTYPE_TI),  # SVD
        )
        # particle state without gradient
        particle_state_ng = ti.types.struct(
            used = ti.i32,
        )
        # single frame particle state for rendering
        particle_state_render = ti.types.struct(
            x    = ti.types.vector(self.dim, ti.f32),
            used = ti.i32,
        )

        # particle info (shared across all envs - no num_envs dimension)
        particle_info = ti.types.struct(
            lam               = DTYPE_TI,
            mat               = ti.i32,
            mat_cls           = ti.i32,
            body_id           = ti.i32,
            rho               = DTYPE_TI,
            mass              = DTYPE_TI,
            yield_stress      = DTYPE_TI,  # Herschel-Bulkley: τ_y (Pa)
            mu                = DTYPE_TI,   # Herschel-Bulkley: K/粘度 (Pa·s^n)
            flow_index        = DTYPE_TI,   # Herschel-Bulkley: n (无量纲)
            use_herschel_bulkley = ti.i32,  # Flag to enable H-B model
        )

        # construct fields with num_envs dimension (no time dimension)
        # Shape: (num_envs, n_particles)
        self.particles    = particle_state.field(
            shape=(self.num_envs, self.n_particles), 
            needs_grad=False, layout=ti.Layout.SOA)
        self.particles_ng = particle_state_ng.field(
            shape=(self.num_envs, self.n_particles), 
            needs_grad=False, layout=ti.Layout.SOA)
        
        # Render buffer: (num_envs * n_particles) for multi-env rendering
        if not is_headless():
            self.particles_render = particle_state_render.field(
                shape=(self.num_envs * self.n_particles,), 
                needs_grad=False, layout=ti.Layout.SOA)
        else:
            self.particles_render = None
        
        # Material info shared across all envs
        self.particles_i = particle_info.field(
            shape=(self.n_particles,), 
            needs_grad=False, layout=ti.Layout.SOA)
        
        # Per-env physical parameter overrides
        self.mu_per_env = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        self.mass_scale_per_env = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        self.yield_stress_per_env = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        self.flow_index_per_env = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        self.use_per_env_params = ti.field(dtype=ti.i32, shape=(self.num_envs,))
        if self.implicit_viscosity_enabled:
            self.implicit_mu = ti.field(
                dtype=DTYPE_TI, shape=(self.num_envs, self.n_particles)
            )
            self.implicit_solve_per_env = ti.field(
                dtype=ti.i32, shape=(self.num_envs,)
            )
            self._implicit_solve_required = np.ones(self.num_envs, dtype=bool)
        diagnostic_shape = (self.num_envs, self.n_particles)
        self.diagnostic_last_shear_rate = ti.field(dtype=DTYPE_TI, shape=diagnostic_shape)
        self.diagnostic_last_mu_eff_raw = ti.field(dtype=DTYPE_TI, shape=diagnostic_shape)
        self.diagnostic_last_mu_eff_capped = ti.field(dtype=DTYPE_TI, shape=diagnostic_shape)
        self.diagnostic_peak_shear_rate = ti.field(dtype=DTYPE_TI, shape=diagnostic_shape)
        self.diagnostic_peak_mu_eff_raw = ti.field(dtype=DTYPE_TI, shape=diagnostic_shape)
        
        # Initialize per-env params to defaults
        for env_id in range(self.num_envs):
            self.mu_per_env[env_id] = 0.0
            self.mass_scale_per_env[env_id] = 1.0
            self.yield_stress_per_env[env_id] = 0.0
            self.flow_index_per_env[env_id] = 1.0
            self.use_per_env_params[env_id] = 0
            if self.implicit_viscosity_enabled:
                self.implicit_solve_per_env[env_id] = 1

    @ti.func
    def _record_material_diagnostics(self, env_id, particle_id, shear_rate, raw_mu, capped_mu):
        if ti.static(self.material_diagnostics_enabled):
            finite = (
                not ti.math.isnan(shear_rate)
                and not ti.math.isinf(shear_rate)
                and not ti.math.isnan(raw_mu)
                and not ti.math.isinf(raw_mu)
                and not ti.math.isnan(capped_mu)
                and not ti.math.isinf(capped_mu)
            )
            if finite:
                self.diagnostic_last_shear_rate[env_id, particle_id] = shear_rate
                self.diagnostic_last_mu_eff_raw[env_id, particle_id] = raw_mu
                self.diagnostic_last_mu_eff_capped[env_id, particle_id] = capped_mu
                self.diagnostic_peak_shear_rate[env_id, particle_id] = ti.max(
                    self.diagnostic_peak_shear_rate[env_id, particle_id], shear_rate
                )
                self.diagnostic_peak_mu_eff_raw[env_id, particle_id] = ti.max(
                    self.diagnostic_peak_mu_eff_raw[env_id, particle_id], raw_mu
                )

    def get_material_diagnostics(self, env_ids=None) -> dict:
        """Read particle-level Herschel-Bulkley diagnostics for selected environments."""
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        return {
            "last_shear_rate": self.diagnostic_last_shear_rate.to_numpy()[env_ids_arr],
            "last_mu_eff_raw": self.diagnostic_last_mu_eff_raw.to_numpy()[env_ids_arr],
            "last_mu_eff_capped": self.diagnostic_last_mu_eff_capped.to_numpy()[env_ids_arr],
            "peak_shear_rate": self.diagnostic_peak_shear_rate.to_numpy()[env_ids_arr],
            "peak_mu_eff_raw": self.diagnostic_peak_mu_eff_raw.to_numpy()[env_ids_arr],
        }

    def setup_grid_fields(self):
        """Setup grid fields (no time dimension - single buffer)."""
        grid_cell_state = ti.types.struct(
            v_in  = ti.types.vector(self.dim, DTYPE_TI),
            mass  = DTYPE_TI,
            v_out = ti.types.vector(self.dim, DTYPE_TI),
            force = ti.types.vector(self.dim, DTYPE_TI),
            v_before = ti.types.vector(self.dim, DTYPE_TI),
        )
        
        # Dense grid (no time dimension)
        # Shape: (num_envs, *res)
        self.grid = grid_cell_state.field(
            shape=(self.num_envs, *self.res), 
            needs_grad=False, layout=ti.Layout.SOA)
        if self.implicit_viscosity_enabled:
            solver_shape = (self.num_envs, *self.res)
            self.solver_input = ti.Vector.field(
                self.dim, dtype=DTYPE_TI, shape=solver_shape
            )
            self.solver_r = ti.Vector.field(
                self.dim, dtype=DTYPE_TI, shape=solver_shape
            )
            self.solver_p = ti.Vector.field(
                self.dim, dtype=DTYPE_TI, shape=solver_shape
            )
            self.solver_Ap = ti.Vector.field(
                self.dim, dtype=DTYPE_TI, shape=solver_shape
            )
            self.solver_rr = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
            self.solver_rr_new = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
            self.solver_pAp = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
            self.solver_beta = ti.field(dtype=DTYPE_TI, shape=(self.num_envs,))
        
        self._sparse_grid_active = False
        
        # Setup adaptive block tracking for optimized reset
        if self._use_block_tracking and self.dim == 3:
            self._setup_block_tracking()
    
    def _setup_block_tracking(self):
        """Setup a compact list of blocks touched by P2G."""
        bs = self.block_size
        nbx, nby, nbz = self.n_blocks
        
        self.active_blocks = ti.field(
            dtype=ti.i32,
            shape=(self.num_envs, nbx, nby, nbz),
        )
        self.max_active_blocks = self.num_envs * nbx * nby * nbz
        self.cells_per_block = bs ** 3
        self.n_active_blocks = ti.field(dtype=ti.i32, shape=())
        self.active_block_coords = ti.Vector.field(
            4,
            dtype=ti.i32,
            shape=self.max_active_blocks,
        )
        if self.implicit_viscosity_enabled:
            stencil_cells = 3 ** self.dim
            self.max_solver_active_cells = (
                self.num_envs * self.n_particles * stencil_cells
            )
            self.n_solver_active_cells = ti.field(dtype=ti.i32, shape=())
            self.solver_active_cell_indices = ti.field(
                dtype=ti.i32,
                shape=self.max_solver_active_cells,
            )
        
        self._block_tracking_enabled = True
        print(
            f"===>  MPM domain min={self.domain_min}, max={self.domain_max}, "
            f"allocated={self.allocated_domain_size}, res={self.res}, dx={self.dx:.6f}m"
        )
        print(f"===>  Block tracking enabled: {self.n_blocks} blocks of {bs}³ cells")

    def init_particles_and_bodies(self, particles):
        x          = particles['x'].astype(DTYPE_NP)
        used       = particles['used'].astype(np.int32)
        validate_active_particle_bounds(
            x, used, self.domain_min, self.domain_max, self.dx, self.dim
        )
        mat        = particles['mat'].astype(np.int32)
        p_rho      = particles['rho'].astype(DTYPE_NP)
        body_id    = particles['body_id'].astype(np.int32)
        
        lam        = np.array([LAMDA[mat_i] for mat_i in mat]).astype(DTYPE_NP)
        mat_cls    = np.array([MAT_CLASS[mat_i] for mat_i in mat]).astype(np.int32)
        
        mu_arr     = np.array([MU.get(mat_i, 0.0) for mat_i in mat]).astype(DTYPE_NP)
        yield_stress = np.array([YIELD_STRESS.get(mat_i, 0.0) for mat_i in mat]).astype(DTYPE_NP)
        flow_index   = np.array([FLOW_INDEX.get(mat_i, 1.0) for mat_i in mat]).astype(DTYPE_NP)
        
        use_hb = np.array([
            1 if (MAT_CLASS.get(mat[i], -1) == MAT_LIQUID and 
                  (yield_stress[i] > 1e-6 or 
                   abs(flow_index[i] - 1.0) > 1e-6 or
                   mat[i] in MU))
            else 0
            for i in range(len(mat))
        ]).astype(np.int32)

        self.init_particles_kernel(x, mat, mat_cls, used, lam, p_rho, body_id, 
                                   yield_stress, mu_arr, flow_index, use_hb)
        self.init_bodies(mat_cls, body_id, particles['bodies'])

    @ti.kernel
    def init_particles_kernel(
            self,
            x            : ti.types.ndarray(),
            mat          : ti.types.ndarray(),
            mat_cls      : ti.types.ndarray(),
            used         : ti.types.ndarray(),
            lam          : ti.types.ndarray(),
            p_rho        : ti.types.ndarray(),
            body_id      : ti.types.ndarray(),
            yield_stress : ti.types.ndarray(),
            mu_arr       : ti.types.ndarray(),
            flow_index   : ti.types.ndarray(),
            use_hb       : ti.types.ndarray()
        ):
        # Initialize particles for all environments
        for env_id, i in ti.ndrange(self.num_envs, self.n_particles):
            for j in ti.static(range(self.dim)):
                self.particles[env_id, i].x[j] = x[i, j]
            self.particles[env_id, i].v       = ti.Vector.zero(DTYPE_TI, self.dim)
            self.particles[env_id, i].F       = ti.Matrix.identity(DTYPE_TI, self.dim)
            self.particles[env_id, i].C       = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.particles_ng[env_id, i].used = used[i]
            self.diagnostic_last_shear_rate[env_id, i] = 0.0
            self.diagnostic_last_mu_eff_raw[env_id, i] = 0.0
            self.diagnostic_last_mu_eff_capped[env_id, i] = 0.0
            self.diagnostic_peak_shear_rate[env_id, i] = 0.0
            self.diagnostic_peak_mu_eff_raw[env_id, i] = 0.0

        # Material info is shared across all envs
        for i in range(self.n_particles):
            self.particles_i[i].mat                = mat[i]
            self.particles_i[i].mat_cls            = mat_cls[i]
            self.particles_i[i].lam                = lam[i]
            self.particles_i[i].rho                = p_rho[i]
            self.particles_i[i].mass               = self.p_vol * p_rho[i]
            self.particles_i[i].body_id            = body_id[i]
            self.particles_i[i].yield_stress       = yield_stress[i]
            self.particles_i[i].mu                 = mu_arr[i]
            self.particles_i[i].flow_index         = flow_index[i]
            self.particles_i[i].use_herschel_bulkley = use_hb[i]

    def init_bodies(self, mat_cls, body_id, bodies):
        self.n_bodies = bodies['n']
        assert self.n_bodies == np.max(body_id) + 1
        self.has_rigid_bodies = bool(np.any(mat_cls == MAT_RIGID))

        body_state = ti.types.struct(
            COM_t0 = ti.types.vector(self.dim, DTYPE_TI),
            COM_t1 = ti.types.vector(self.dim, DTYPE_TI),
            H      = ti.types.matrix(self.dim, self.dim, DTYPE_TI),
            R      = ti.types.matrix(self.dim, self.dim, DTYPE_TI),
            U      = ti.types.matrix(self.dim, self.dim, DTYPE_TI),
            S      = ti.types.matrix(self.dim, self.dim, DTYPE_TI),
            V      = ti.types.matrix(self.dim, self.dim, DTYPE_TI),
        )
        body_info = ti.types.struct(
            n_particles = ti.i32,
            mat_cls     = ti.i32,
        )
        self.bodies   = body_state.field(shape=(self.num_envs, self.n_bodies,), needs_grad=False, layout=ti.Layout.SOA)
        self.bodies_i = body_info.field(shape=(self.n_bodies,), needs_grad=False, layout=ti.Layout.SOA)

        for i in range(self.n_bodies):
            self.bodies_i[i].n_particles = np.sum(body_id == i)
            self.bodies_i[i].mat_cls = mat_cls[body_id == i][0]

    # --------------------------------- Per-Env Physical Parameters -----------------------------------
    @ti.kernel
    def _set_props_kernel(self, env_ids: ti.types.ndarray(), 
                  mass_scales: ti.types.ndarray(),
                  mus: ti.types.ndarray(),
                  yield_stresses: ti.types.ndarray(),
                  flow_indices: ti.types.ndarray(),
                  implicit_solve_required: ti.types.ndarray()):
        """Set physical props per env."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            self.mu_per_env[env_id] = mus[i]
            self.mass_scale_per_env[env_id] = mass_scales[i]
            self.yield_stress_per_env[env_id] = yield_stresses[i]
            self.flow_index_per_env[env_id] = flow_indices[i]
            self.use_per_env_params[env_id] = 1
            if ti.static(self.implicit_viscosity_enabled):
                self.implicit_solve_per_env[env_id] = implicit_solve_required[i]

    @ti.kernel
    def _set_slip_length_kernel(
        self, env_ids: ti.types.ndarray(), slip_lengths: ti.types.ndarray()
    ):
        for i in range(env_ids.shape[0]):
            self.slip_length_per_env[env_ids[i]] = ti.max(
                slip_lengths[i], ti.cast(0.0, DTYPE_TI)
            )

    def set_slip_length(self, env_ids=None, slip_length=None):
        if slip_length is None:
            raise ValueError("slip_length is required")
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        values = np.asarray(slip_length, dtype=DTYPE_NP)
        if values.ndim == 0:
            values = np.full(len(env_ids_arr), float(values), dtype=DTYPE_NP)
        values = np.broadcast_to(values, (len(env_ids_arr),)).copy()
        self._set_slip_length_kernel(env_ids_arr, values)

    def get_slip_length(self, env_ids=None):
        is_single = isinstance(env_ids, int)
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        values = self.slip_length_per_env.to_numpy()[env_ids_arr]
        return float(values[0]) if is_single else values
    
    def set_physical_props(self, env_ids=None, rho=None, mu=None, 
                           yield_stress=None, flow_index=None):
        """Set per-environment physical properties."""
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        # Per-env rho overrides scale the particle masses relative to the
        # material used to initialize the particle template.  For the common
        # WATER-template DR path this is still 1000, while direct material
        # play no longer double-applies density on reset.
        base_rho = float(self.particles_i.rho.to_numpy()[0]) if self.n_particles > 0 else 1000.0
        base_mu = float(self.particles_i.mu.to_numpy()[0]) if self.n_particles > 0 else 0.001
        base_yield_stress = (
            float(self.particles_i.yield_stress.to_numpy()[0]) if self.n_particles > 0 else 0.0
        )
        base_flow_index = (
            float(self.particles_i.flow_index.to_numpy()[0]) if self.n_particles > 0 else 1.0
        )
        
        rho = resolve_material_override(rho, n, base_rho)
        mu = resolve_material_override(mu, n, base_mu)
        yield_stress = resolve_material_override(yield_stress, n, base_yield_stress)
        flow_index = resolve_material_override(flow_index, n, base_flow_index)
        
        mass_scales = (rho / base_rho).astype(DTYPE_NP)
        implicit_solve_required = np.zeros(n, dtype=np.int32)
        if self.implicit_viscosity_enabled:
            explicit_mu_limit = (
                0.9 * rho * self.dx * self.dx / (2.0 * self.dim * self.dt)
            )
            non_newtonian = (
                (yield_stress > 1e-6) | (np.abs(flow_index - 1.0) > 1e-6)
            )
            implicit_solve_required = (
                non_newtonian | (mu > explicit_mu_limit)
            ).astype(np.int32)
            self._implicit_solve_required[env_ids_arr] = (
                implicit_solve_required.astype(bool)
            )
        
        self._set_props_kernel(
            env_ids_arr,
            mass_scales,
            mu,
            yield_stress,
            flow_index,
            implicit_solve_required,
        )
    
    @ti.kernel
    def _clear_props_kernel(self, env_ids: ti.types.ndarray()):
        """Clear per-env physical props."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            self.use_per_env_params[env_id] = 0
        
    def clear_physical_props(self, env_ids=None):
        """Clear per-env physical props, revert to global."""
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        self._clear_props_kernel(env_ids_arr)
    
    def get_physical_props(self, env_ids=None) -> dict:
        """Get per-environment physical properties."""
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        is_single = isinstance(env_ids, int)
        
        if self.n_particles > 0:
            base_rho = float(self.particles_i.rho.to_numpy()[0])
            base_mu = float(self.particles_i.mu.to_numpy()[0])
            base_yield_stress = float(self.particles_i.yield_stress.to_numpy()[0])
            base_flow_index = float(self.particles_i.flow_index.to_numpy()[0])
        else:
            base_rho = 1000.0
            base_mu = 0.001
            base_yield_stress = 0.0
            base_flow_index = 1.0
        
        mass_scale_all = self.mass_scale_per_env.to_numpy()
        mu_all = self.mu_per_env.to_numpy()
        yield_stress_all = self.yield_stress_per_env.to_numpy()
        flow_index_all = self.flow_index_per_env.to_numpy()
        use_per_env_all = self.use_per_env_params.to_numpy()
        
        use_per_env = use_per_env_all[env_ids_arr]
        mass_scale = mass_scale_all[env_ids_arr]
        mu = mu_all[env_ids_arr]
        yield_stress = yield_stress_all[env_ids_arr]
        flow_index = flow_index_all[env_ids_arr]
        
        rho = np.where(use_per_env == 1, base_rho * mass_scale, base_rho)
        mu = np.where(use_per_env == 1, mu, base_mu)
        yield_stress = np.where(use_per_env == 1, yield_stress, base_yield_stress)
        flow_index = np.where(use_per_env == 1, flow_index, base_flow_index)
        
        if is_single:
            return {
                'rho': float(rho[0]),
                'mu': float(mu[0]),
                'yield_stress': float(yield_stress[0]),
                'flow_index': float(flow_index[0]),
                'slip_length': float(self.slip_length_per_env.to_numpy()[env_ids_arr][0]),
            }
        
        return {
            'rho': rho,
            'mu': mu,
            'yield_stress': yield_stress,
            'flow_index': flow_index,
            'slip_length': self.slip_length_per_env.to_numpy()[env_ids_arr],
        }

    # --------------------------------- MPM part -----------------------------------
    def reset_grid(self):
        """Reset grid for new substep."""
        if hasattr(self, '_block_tracking_enabled') and self._block_tracking_enabled:
            self._reset_active_blocks()
        else:
            self._reset_full_grid()
    
    def _reset_active_blocks(self):
        """Reset only blocks that were touched by particles."""
        self._reset_active_blocks_kernel()
        self._clear_active_block_count_kernel()
    
    @ti.kernel
    def _reset_active_blocks_kernel(self):
        """Reset cells and flags referenced by the compact active list."""
        bs = ti.static(self.block_size)
        cells_per_block = ti.static(self.cells_per_block)
        active_count = self.n_active_blocks[None]

        for flat_index in range(active_count * cells_per_block):
            block_slot = flat_index // cells_per_block
            cell_offset = flat_index % cells_per_block
            active = self.active_block_coords[block_slot]
            env_id, bi, bj, bk = active[0], active[1], active[2], active[3]
            di = cell_offset // (bs * bs)
            dj = (cell_offset // bs) % bs
            dk = cell_offset % bs
            gi = bi * bs + di
            gj = bj * bs + dj
            gk = bk * bs + dk
            self.grid[env_id, gi, gj, gk].v_in = ti.Vector.zero(DTYPE_TI, 3)
            self.grid[env_id, gi, gj, gk].mass = 0.0
            self.grid[env_id, gi, gj, gk].v_out = ti.Vector.zero(DTYPE_TI, 3)
            self.grid[env_id, gi, gj, gk].force = ti.Vector.zero(DTYPE_TI, 3)
            self.grid[env_id, gi, gj, gk].v_before = ti.Vector.zero(DTYPE_TI, 3)

            if cell_offset == 0:
                self.active_blocks[env_id, bi, bj, bk] = 0

    @ti.kernel
    def _clear_active_block_count_kernel(self):
        self.n_active_blocks[None] = 0
        if ti.static(self.implicit_viscosity_enabled):
            self.n_solver_active_cells[None] = 0

    @ti.func
    def _activate_block(self, env_id, block_coord):
        """Append a block once; atomic_or returns the previous flag value."""
        old_flag = ti.atomic_or(
            self.active_blocks[
                env_id,
                block_coord[0],
                block_coord[1],
                block_coord[2],
            ],
            1,
        )
        if old_flag == 0:
            slot = ti.atomic_add(self.n_active_blocks[None], 1)
            if slot < ti.static(self.max_active_blocks):
                self.active_block_coords[slot] = ti.Vector([
                    env_id,
                    block_coord[0],
                    block_coord[1],
                    block_coord[2],
                ])

    @ti.func
    def _activate_stencil_blocks(self, env_id, base):
        """Register the at-most-eight blocks touched by a 3^3 stencil."""
        bs = ti.static(self.block_size)
        block_min = base // bs
        block_max = (base + ti.Vector([2, 2, 2])) // bs
        for offset in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            block_coord = block_min + offset
            if (
                block_coord[0] <= block_max[0]
                and block_coord[1] <= block_max[1]
                and block_coord[2] <= block_max[2]
            ):
                self._activate_block(env_id, block_coord)

    @ti.func
    def _active_cell_index(self, flat_index):
        cells_per_block = ti.static(self.cells_per_block)
        bs = ti.static(self.block_size)
        block_slot = flat_index // cells_per_block
        cell_offset = flat_index % cells_per_block
        active = self.active_block_coords[block_slot]
        di = cell_offset // (bs * bs)
        dj = (cell_offset // bs) % bs
        dk = cell_offset % bs
        return active[0], ti.Vector([
            active[1] * bs + di,
            active[2] * bs + dj,
            active[3] * bs + dk,
        ])

    @ti.func
    def _flatten_grid_cell_index(self, env_id, I):
        return (
            ((env_id * ti.static(self.res[0]) + I[0]) * ti.static(self.res[1]) + I[1])
            * ti.static(self.res[2])
            + I[2]
        )

    @ti.func
    def _solver_active_cell_index(self, slot):
        flat_index = self.solver_active_cell_indices[slot]
        gk = flat_index % ti.static(self.res[2])
        flat_index //= ti.static(self.res[2])
        gj = flat_index % ti.static(self.res[1])
        flat_index //= ti.static(self.res[1])
        gi = flat_index % ti.static(self.res[0])
        env_id = flat_index // ti.static(self.res[0])
        return env_id, ti.Vector([gi, gj, gk])

    def _reset_full_grid(self):
        """Reset entire grid."""
        self._reset_full_grid_kernel()
    
    @ti.kernel
    def _reset_full_grid_kernel(self):
        """Kernel to reset full grid."""
        if ti.static(self.dim == 3):
            for env_id, i, j, k in ti.ndrange(self.num_envs, self.res[0], self.res[1], self.res[2]):
                self.grid[env_id, i, j, k].v_in = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, i, j, k].mass = 0.0
                self.grid[env_id, i, j, k].v_out = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, i, j, k].force = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, i, j, k].v_before = ti.Vector.zero(DTYPE_TI, self.dim)
        else:  # dim == 2
            for env_id, i, j in ti.ndrange(self.num_envs, self.res[0], self.res[1]):
                self.grid[env_id, i, j].v_in = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, i, j].mass = 0.0
                self.grid[env_id, i, j].v_out = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, i, j].force = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, i, j].v_before = ti.Vector.zero(DTYPE_TI, self.dim)

    @ti.kernel
    def compute_F_tmp_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used:
                self.particles[env_id, p].F_tmp = (ti.Matrix.identity(DTYPE_TI, self.dim) + self.dt * self.particles[env_id, p].C) @ self.particles[env_id, p].F

    @ti.kernel
    def svd_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used:
                self.particles[env_id, p].U, self.particles[env_id, p].S, self.particles[env_id, p].V = ti.svd(self.particles[env_id, p].F_tmp, DTYPE_TI)

    @ti.kernel
    def advect_used_kernel(self):
        # No-op in single buffer mode - used flag doesn't need to be copied
        pass

    @ti.kernel
    def process_unused_particles_kernel(self):
        # No-op in single buffer mode - unused particles keep their state
        pass

    @ti.func
    def stencil_range(self):
        return ti.ndrange(*((3, ) * self.dim))

    @ti.func
    def compute_shear_rate(self, C):
        """Compute shear rate from velocity gradient C."""
        D = 0.5 * (C + C.transpose())
        D_squared = D @ D.transpose()
        trace_D_squared = 0.0
        for i in ti.static(range(self.dim)):
            trace_D_squared += D_squared[i, i]
        shear_rate = ti.sqrt(2.0 * trace_D_squared)
        return ti.max(shear_rate, ti.static(self.hb_min_shear_rate))

    @ti.func
    def compute_effective_viscosity(self, shear_rate, yield_stress, k, n, m=100.0):
        """Compute effective viscosity using Herschel-Bulkley model."""
        sr = ti.max(shear_rate, ti.static(self.hb_min_shear_rate))
        
        exp_term = ti.exp(-m * sr)
        yield_term = yield_stress * (1.0 - exp_term) / sr
        
        exponent = ti.max(n - 1.0, -0.9)
        
        power_term = k * (sr ** exponent)
        return yield_term + power_term

    @ti.kernel
    def p2g_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used:
                F_tmp = (
                    ti.Matrix.identity(DTYPE_TI, self.dim)
                    + self.dt * self.particles[env_id, p].C
                ) @ self.particles[env_id, p].F
                U, S, V = ti.svd(F_tmp, DTYPE_TI)
                # U/S/V are local P2G scratch; only F_tmp is used by diagnostics.
                self.particles[env_id, p].F_tmp = F_tmp

                grid_x = (self.particles[env_id, p].x - self.domain_origin) * self.inv_dx
                base = (grid_x - 0.5).cast(int)
                if ti.static(self.dim == 3 and self._block_tracking_enabled):
                    self._activate_stencil_blocks(env_id, base)
                fx   = grid_x - base.cast(DTYPE_TI)
                w    = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]

                J = S.determinant()
                r = U @ V.transpose()

                use_per_env = self.use_per_env_params[env_id]
                
                base_mass = self.particles_i[p].mass
                p_mass = base_mass
                if use_per_env == 1:
                    p_mass = base_mass * self.mass_scale_per_env[env_id]
                
                mu_eff = self.particles_i[p].mu
                shear_rate = ti.cast(0.0, DTYPE_TI)
                
                if use_per_env == 1:
                    if should_use_herschel_bulkley(
                        self.yield_stress_per_env[env_id],
                        self.flow_index_per_env[env_id],
                    ):
                        shear_rate = self.compute_shear_rate(self.particles[env_id, p].C)
                        mu_eff = self.compute_effective_viscosity(
                            shear_rate,
                            self.yield_stress_per_env[env_id],
                            self.mu_per_env[env_id],
                            self.flow_index_per_env[env_id],
                            ti.static(self.hb_regularization)
                        )
                    else:
                        mu_eff = self.mu_per_env[env_id]
                else:
                    if self.particles_i[p].use_herschel_bulkley != 0:
                        shear_rate = self.compute_shear_rate(self.particles[env_id, p].C)
                        mu_eff = self.compute_effective_viscosity(
                            shear_rate,
                            self.particles_i[p].yield_stress,
                            self.particles_i[p].mu,
                            self.particles_i[p].flow_index,
                            ti.static(self.hb_regularization)
                        )
                
                if ti.static(self.material_diagnostics_enabled):
                    if shear_rate <= 0.0:
                        shear_rate = self.compute_shear_rate(self.particles[env_id, p].C)
                raw_mu_eff = mu_eff
                mu_eff = ti.min(raw_mu_eff, self.max_viscosity)
                if ti.static(self.viscosity_cfl_safety > 0.0):
                    density = p_mass / self.p_vol
                    cfl_viscosity_limit = (
                        ti.static(self.viscosity_cfl_safety)
                        * density
                        * self.dx
                        * self.dx
                        / (2.0 * self.dim * self.dt)
                    )
                    mu_eff = ti.min(mu_eff, cfl_viscosity_limit)
                self._record_material_diagnostics(
                    env_id, p, shear_rate, raw_mu_eff, mu_eff
                )
                # In implicit mode the viscous force is assembled from the
                # grid velocity after gravity/contact.  Keeping it out of
                # this explicit stress update prevents viscosity from
                # imposing a globally tiny CFL timestep.
                deviatoric_stress = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                use_implicit_material = ti.cast(0, ti.i32)
                if ti.static(self.implicit_viscosity_enabled):
                    use_implicit_material = self.implicit_solve_per_env[env_id]
                if ti.static(not self.implicit_viscosity_enabled) or use_implicit_material == 0:
                    mu_effective = mu_eff / self.dt
                    deviatoric_stress = 2 * mu_effective * (F_tmp - r) @ F_tmp.transpose()
                volumetric_stress = ti.Matrix.identity(DTYPE_TI, self.dim) * self.particles_i[p].lam * J * (J - 1)
                
                stress = deviatoric_stress + volumetric_stress
                stress = (-self.dt * self.p_vol * 4 * self.inv_dx * self.inv_dx) * stress
                affine = stress + p_mass * self.particles[env_id, p].C
                if ti.static(self.implicit_viscosity_enabled):
                    self.implicit_mu[env_id, p] = mu_eff

                for offset in ti.static(ti.grouped(self.stencil_range())):
                    dpos = (offset.cast(DTYPE_TI) - fx) * self.dx
                    weight = ti.cast(1.0, DTYPE_TI)
                    for d in ti.static(range(self.dim)):
                        weight *= w[offset[d]][d]

                    grid_idx = base + offset
                    if ti.static(self.flip_pic_enabled):
                        self.grid[env_id, grid_idx].v_in += weight * (
                            p_mass * self.particles[env_id, p].v
                            + p_mass * self.particles[env_id, p].C @ dpos
                        )
                        self.grid[env_id, grid_idx].force += weight * (stress @ dpos)
                    else:
                        self.grid[env_id, grid_idx].v_in += weight * (
                            p_mass * self.particles[env_id, p].v + affine @ dpos
                        )
                    self.grid[env_id, grid_idx].mass += weight * p_mass

                # update deformation gradient
                F_new = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)

                if self.particles_i[p].mat_cls == MAT_LIQUID:
                    J_liquid = J
                    if ti.static(self.liquid_j_clamped):
                        # lam*J*(J-1) peaks at J = 0.5 and softens below it, so an
                        # isolated droplet carrying a compressive APIC gradient
                        # collapses to J = 0 and the next update is NaN. Flowing
                        # liquid stays within a few percent of J = 1.
                        J_liquid = ti.min(ti.max(J, self.liquid_j_min), self.liquid_j_max)
                    F_new = ti.Matrix.identity(DTYPE_TI, self.dim) * ti.pow(J_liquid, 1.0/self.dim)
                elif self.particles_i[p].mat_cls == MAT_ELASTIC:
                    F_new = F_tmp
                elif self.particles_i[p].mat_cls == MAT_RIGID:
                    F_new = F_tmp
                elif self.particles_i[p].mat_cls == MAT_PLASTO_ELASTIC:
                    S_new = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                    for d in ti.static(range(self.dim)):
                        S_new[d, d] = min(max(S[d, d], 1 - 2e-3), 1 + 3e-3)
                    F_new = U @ S_new @ V.transpose()
                elif self.particles_i[p].mat_cls == MAT_PLASTO_ELASTIC_DEMO:
                    S_new = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                    for d in ti.static(range(self.dim)):
                        S_new[d, d] = min(max(S[d, d], 1 - 2e-3), 1 + 3e-3)
                    F_new = U @ S_new @ V.transpose()

                self.particles[env_id, p].F = F_new

    @ti.func
    def _add_boundary_impulse(self, env_id, channel: ti.template(), mass, dv):
        if ti.static(self.boundary_impulse_diagnostics):
            if dv.norm_sqr() > 0.0:  # most nodes are untouched; skip their atomics
                ti.atomic_add(self.boundary_impulses[env_id, channel], mass * dv)

    @ti.func
    def _add_particle_impulse(self, env_id, p, channel: ti.template(), dv):
        if ti.static(self.boundary_impulse_diagnostics):
            if dv.norm_sqr() > 0.0:
                p_mass = self.particles_i[p].mass
                if self.use_per_env_params[env_id] == 1:
                    p_mass *= self.mass_scale_per_env[env_id]
                ti.atomic_add(self.boundary_impulses[env_id, channel], p_mass * dv)

    def read_boundary_impulses(self, reset=True):
        """Momentum imparted to the material by each boundary since the last reset.

        Returns an array (num_envs, len(BOUNDARY_IMPULSE_CHANNELS), dim) in kg m/s, world frame.
        Requires RHEO_BOUNDARY_IMPULSES=1 when the simulator is constructed.
        """
        if self.boundary_impulses is None:
            raise RuntimeError('boundary impulse diagnostics are off; set RHEO_BOUNDARY_IMPULSES=1 before building the simulator')
        impulses = self.boundary_impulses.to_numpy()
        if reset:
            self.boundary_impulses.fill(0)
        return impulses

    def grid_op_kernel(self):
        """Dispatch to sparse or full grid_op based on block tracking."""
        if hasattr(self, '_block_tracking_enabled') and self._block_tracking_enabled and self.dim == 3:
            self._grid_op_sparse_kernel()
        else:
            self._grid_op_full_kernel()

    @ti.kernel
    def _grid_op_sparse_kernel(self):
        """Run grid operations only over cells in the compact active list."""
        bs = ti.static(self.block_size)
        cells_per_block = ti.static(self.cells_per_block)
        active_count = self.n_active_blocks[None]

        for flat_index in range(active_count * cells_per_block):
            block_slot = flat_index // cells_per_block
            cell_offset = flat_index % cells_per_block
            active = self.active_block_coords[block_slot]
            env_id, bi, bj, bk = active[0], active[1], active[2], active[3]
            di = cell_offset // (bs * bs)
            dj = (cell_offset // bs) % bs
            dk = cell_offset % bs
            gi = bi * bs + di
            gj = bj * bs + dj
            gk = bk * bs + dk

            if self.grid[env_id, gi, gj, gk].mass > EPS:
                I = ti.Vector([gi, gj, gk])
                inv_mass = 1 / self.grid[env_id, gi, gj, gk].mass
                v_before = inv_mass * self.grid[env_id, gi, gj, gk].v_in
                self.grid[env_id, gi, gj, gk].v_before = v_before
                v_out = v_before + inv_mass * self.grid[env_id, gi, gj, gk].force
                v_out += self.dt * self.gravity

                node_mass = self.grid[env_id, gi, gj, gk].mass
                if ti.static(self.n_statics > 0):
                    for i in ti.static(range(self.n_statics)):
                        v_prev = v_out
                        v_out = self.statics[i].collide(env_id, self.domain_origin + I * self.dx, v_out)
                        self._add_boundary_impulse(env_id, IMPULSE_STATICS, node_mass, v_out - v_prev)

                if ti.static(self.has_agent):
                    if ti.static(self.agent_collide_grid):
                        v_prev = v_out
                        v_out = self.agent.collide(env_id, self.domain_origin + I * self.dx, v_out)
                        self._add_boundary_impulse(env_id, IMPULSE_AGENT, node_mass, v_out - v_prev)

                if ti.static(self.has_kinematic_boundary):
                    v_prev = v_out
                    v_out = self.kinematic_boundary.collide(env_id, self.domain_origin + I * self.dx, v_out, node_mass)
                    self._add_boundary_impulse(env_id, IMPULSE_CUP_GRID, node_mass, v_out - v_prev)

                v_prev = v_out
                _, v_out = self.boundary.impose_x_v(
                    self.domain_origin + I * self.dx, v_out
                )
                self._add_boundary_impulse(env_id, IMPULSE_DOMAIN, node_mass, v_out - v_prev)
                self.grid[env_id, gi, gj, gk].v_out = v_out

            if ti.static(self.implicit_viscosity_enabled):
                if self.grid[env_id, gi, gj, gk].mass > 0.0:
                    I = ti.Vector([gi, gj, gk])
                    slot = ti.atomic_add(self.n_solver_active_cells[None], 1)
                    if slot < ti.static(self.max_solver_active_cells):
                        self.solver_active_cell_indices[slot] = (
                            self._flatten_grid_cell_index(env_id, I)
                        )
                        v_out = self.grid[env_id, I].v_out
                        self.solver_input[env_id, I] = v_out
                        self.solver_Ap[env_id, I] = (
                            self.grid[env_id, I].mass * v_out
                        )

    @ti.kernel
    def _grid_op_full_kernel(self):
        """Grid operations on full grid (original, fallback for 2D or no block tracking)."""
        if ti.static(self.dim == 3):
            for env_id, gi, gj, gk in ti.ndrange(self.num_envs, self.res[0], self.res[1], self.res[2]):
                if self.grid[env_id, gi, gj, gk].mass > EPS:
                    I = ti.Vector([gi, gj, gk])
                    inv_mass = 1 / self.grid[env_id, gi, gj, gk].mass
                    v_before = inv_mass * self.grid[env_id, gi, gj, gk].v_in
                    self.grid[env_id, gi, gj, gk].v_before = v_before
                    v_out = v_before + inv_mass * self.grid[env_id, gi, gj, gk].force
                    v_out += self.dt * self.gravity

                    node_mass = self.grid[env_id, gi, gj, gk].mass
                    if ti.static(self.n_statics>0):
                        for i in ti.static(range(self.n_statics)):
                            v_prev = v_out
                            v_out = self.statics[i].collide(env_id, self.domain_origin + I * self.dx, v_out)
                            self._add_boundary_impulse(env_id, IMPULSE_STATICS, node_mass, v_out - v_prev)

                    if ti.static(self.has_agent):
                        if ti.static(self.agent_collide_grid):
                            v_prev = v_out
                            v_out = self.agent.collide(env_id, self.domain_origin + I * self.dx, v_out)
                            self._add_boundary_impulse(env_id, IMPULSE_AGENT, node_mass, v_out - v_prev)

                    if ti.static(self.has_kinematic_boundary):
                        v_prev = v_out
                        v_out = self.kinematic_boundary.collide(env_id, self.domain_origin + I * self.dx, v_out, node_mass)
                        self._add_boundary_impulse(env_id, IMPULSE_CUP_GRID, node_mass, v_out - v_prev)

                    v_prev = v_out
                    _, v_out = self.boundary.impose_x_v(self.domain_origin + I * self.dx, v_out)
                    self._add_boundary_impulse(env_id, IMPULSE_DOMAIN, node_mass, v_out - v_prev)
                    self.grid[env_id, gi, gj, gk].v_out = v_out
        else:  # dim == 2
            for env_id, gi, gj in ti.ndrange(self.num_envs, self.res[0], self.res[1]):
                if self.grid[env_id, gi, gj].mass > EPS:
                    I = ti.Vector([gi, gj])
                    inv_mass = 1 / self.grid[env_id, gi, gj].mass
                    v_before = inv_mass * self.grid[env_id, gi, gj].v_in
                    self.grid[env_id, gi, gj].v_before = v_before
                    v_out = v_before + inv_mass * self.grid[env_id, gi, gj].force
                    v_out += self.dt * self.gravity

                    if ti.static(self.n_statics>0):
                        for i in ti.static(range(self.n_statics)):
                            v_out = self.statics[i].collide(env_id, self.domain_origin + I * self.dx, v_out)

                    if ti.static(self.has_agent):
                        if ti.static(self.agent_collide_grid):
                            v_out = self.agent.collide(env_id, self.domain_origin + I * self.dx, v_out)

                    _, self.grid[env_id, gi, gj].v_out = self.boundary.impose_x_v(self.domain_origin + I * self.dx, v_out)

    @ti.kernel
    def _solver_reset_scalars_kernel(self):
        for env_id in range(self.num_envs):
            self.solver_rr[env_id] = 0.0
            self.solver_rr_new[env_id] = 0.0
            self.solver_pAp[env_id] = 0.0

    @ti.kernel
    def _solver_apply_viscosity_kernel(self, accumulate_pAp: ti.i32):
        """Add dt * integral(2 mu D(u):D(w)) to the matrix product."""
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if (
                self.particles_ng[env_id, p].used
                and self.implicit_solve_per_env[env_id] != 0
                and self.particles_i[p].mat_cls == MAT_LIQUID
            ):
                grid_x = (
                    self.particles[env_id, p].x - self.domain_origin
                ) * self.inv_dx
                base = (grid_x - 0.5).cast(int)
                fx = grid_x - base.cast(DTYPE_TI)
                w = [
                    0.5 * (1.5 - fx) ** 2,
                    0.75 - (fx - 1.0) ** 2,
                    0.5 * (fx - 0.5) ** 2,
                ]
                dw = [fx - 1.5, 2.0 * (1.0 - fx), fx - 0.5]
                velocity_gradient = ti.Matrix.zero(
                    DTYPE_TI, self.dim, self.dim
                )
                for offset in ti.static(ti.grouped(self.stencil_range())):
                    weight_gradient = ti.Vector.zero(DTYPE_TI, self.dim)
                    for derivative_axis in ti.static(range(self.dim)):
                        value = ti.cast(self.inv_dx, DTYPE_TI)
                        for axis in ti.static(range(self.dim)):
                            if axis == derivative_axis:
                                value *= dw[offset[axis]][axis]
                            else:
                                value *= w[offset[axis]][axis]
                        weight_gradient[derivative_axis] = value
                    velocity_gradient += self.solver_input[
                        env_id, base + offset
                    ].outer_product(weight_gradient)

                strain_rate = 0.5 * (
                    velocity_gradient + velocity_gradient.transpose()
                )
                scale = (
                    ti.static(self.implicit_viscosity_theta)
                    * self.dt
                    * self.p_vol
                    * 2.0
                    * self.implicit_mu[env_id, p]
                )
                if accumulate_pAp != 0:
                    strain_energy = ti.cast(0.0, DTYPE_TI)
                    for row in ti.static(range(self.dim)):
                        for column in ti.static(range(self.dim)):
                            strain_energy += (
                                strain_rate[row, column]
                                * strain_rate[row, column]
                            )
                    ti.atomic_add(
                        self.solver_pAp[env_id], scale * strain_energy
                    )
                for offset in ti.static(ti.grouped(self.stencil_range())):
                    weight_gradient = ti.Vector.zero(DTYPE_TI, self.dim)
                    for derivative_axis in ti.static(range(self.dim)):
                        value = ti.cast(self.inv_dx, DTYPE_TI)
                        for axis in ti.static(range(self.dim)):
                            if axis == derivative_axis:
                                value *= dw[offset[axis]][axis]
                            else:
                                value *= w[offset[axis]][axis]
                        weight_gradient[derivative_axis] = value
                    self.solver_Ap[env_id, base + offset] += (
                        scale * (strain_rate @ weight_gradient)
                    )

    @ti.kernel
    def _solver_init_residual_and_prepare_kernel(self):
        active_count = self.n_solver_active_cells[None]
        for slot in range(active_count):
            env_id, I = self._solver_active_cell_index(slot)
            cell = self.grid[env_id, I]
            residual = cell.mass * cell.v_out - self.solver_Ap[env_id, I]
            self.solver_r[env_id, I] = residual
            self.solver_p[env_id, I] = residual
            self.solver_input[env_id, I] = residual
            mass_direction = cell.mass * residual
            self.solver_Ap[env_id, I] = mass_direction
            ti.atomic_add(self.solver_rr[env_id], residual.dot(residual))
            ti.atomic_add(
                self.solver_pAp[env_id], residual.dot(mass_direction)
            )

    @ti.kernel
    def _solver_update_solution_kernel(self):
        active_count = self.n_solver_active_cells[None]
        for slot in range(active_count):
            env_id, I = self._solver_active_cell_index(slot)
            denominator = self.solver_pAp[env_id]
            alpha = ti.cast(0.0, DTYPE_TI)
            if denominator > EPS:
                alpha = self.solver_rr[env_id] / denominator
            self.grid[env_id, I].v_out += alpha * self.solver_p[env_id, I]
            residual = self.solver_r[env_id, I] - (
                alpha * self.solver_Ap[env_id, I]
            )
            self.solver_r[env_id, I] = residual
            ti.atomic_add(self.solver_rr_new[env_id], residual.dot(residual))

    @ti.kernel
    def _solver_update_direction_and_prepare_kernel(self):
        active_count = self.n_solver_active_cells[None]
        for slot in range(active_count):
            env_id, I = self._solver_active_cell_index(slot)
            direction = (
                self.solver_r[env_id, I]
                + self.solver_beta[env_id] * self.solver_p[env_id, I]
            )
            self.solver_p[env_id, I] = direction
            self.solver_input[env_id, I] = direction
            mass_direction = self.grid[env_id, I].mass * direction
            self.solver_Ap[env_id, I] = mass_direction
            ti.atomic_add(
                self.solver_pAp[env_id], direction.dot(mass_direction)
            )

    @ti.kernel
    def _solver_commit_residual_and_compute_beta_kernel(self):
        for env_id in range(self.num_envs):
            beta = ti.cast(0.0, DTYPE_TI)
            if self.solver_rr[env_id] > EPS:
                beta = self.solver_rr_new[env_id] / self.solver_rr[env_id]
            self.solver_beta[env_id] = beta
            self.solver_rr[env_id] = self.solver_rr_new[env_id]
            self.solver_pAp[env_id] = 0.0
            self.solver_rr_new[env_id] = 0.0

    def implicit_viscosity_solve(self):
        """Solve (M + dt K_mu) v = M v* with fixed-iteration CG."""
        if not self.implicit_viscosity_enabled or not self.has_particles:
            return
        if not bool(np.any(self._implicit_solve_required)):
            return
        self._solver_reset_scalars_kernel()
        self._solver_apply_viscosity_kernel(0)
        self._solver_init_residual_and_prepare_kernel()
        for iteration in range(self.implicit_viscosity_iterations):
            self._solver_apply_viscosity_kernel(1)
            self._solver_update_solution_kernel()
            self._solver_commit_residual_and_compute_beta_kernel()
            if iteration + 1 < self.implicit_viscosity_iterations:
                self._solver_update_direction_and_prepare_kernel()

    def get_implicit_solver_diagnostics(self):
        if not self.implicit_viscosity_enabled:
            return None
        residual_squared = self.solver_rr.to_numpy()
        return {
            "iterations": self.implicit_viscosity_iterations,
            "residual_norm": np.sqrt(np.maximum(residual_squared, 0.0)),
            "finite": np.isfinite(residual_squared),
        }

    @ti.kernel
    def g2p_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used:
                grid_x = (self.particles[env_id, p].x - self.domain_origin) * self.inv_dx
                base = (grid_x - 0.5).cast(int)
                fx   = grid_x - base.cast(DTYPE_TI)
                w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
                pic_v = ti.Vector.zero(DTYPE_TI, self.dim)
                flip_delta_v = ti.Vector.zero(DTYPE_TI, self.dim)
                new_C = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                for offset in ti.static(ti.grouped(self.stencil_range())):
                    dpos = offset.cast(DTYPE_TI) - fx
                    g_v = self.grid[env_id, base + offset].v_out
                    weight = ti.cast(1.0, DTYPE_TI)
                    for d in ti.static(range(self.dim)):
                        weight *= w[offset[d]][d]
                    pic_v += weight * g_v
                    if ti.static(self.flip_pic_enabled):
                        g_v_before = self.grid[env_id, base + offset].v_before
                        flip_delta_v += weight * (g_v - g_v_before)
                    new_C += 4 * self.inv_dx * weight * g_v.outer_product(dpos)

                new_v = pic_v
                if ti.static(self.flip_pic_enabled):
                    flip_v = self.particles[env_id, p].v + flip_delta_v
                    flip_ratio = ti.cast(self.flip_pic_ratio, DTYPE_TI)
                    new_v = flip_ratio * flip_v + (1.0 - flip_ratio) * pic_v

                if ti.static(self.has_agent):
                    if ti.static(self.agent_collide_particle):
                        new_x_tmp = self.particles[env_id, p].x + self.dt * new_v
                        v_prev = new_v
                        new_v = self.agent.collide(env_id, new_x_tmp, new_v)
                        self._add_particle_impulse(env_id, p, IMPULSE_AGENT, new_v - v_prev)

                if ti.static(self.n_statics > 0):
                    new_x_tmp = self.particles[env_id, p].x + self.dt * new_v
                    for i in ti.static(range(self.n_statics)):
                        v_prev = new_v
                        new_v = self.statics[i].collide(env_id, new_x_tmp, new_v)
                        self._add_particle_impulse(env_id, p, IMPULSE_STATICS, new_v - v_prev)

                # Velocity clamping
                max_vel = ti.cast(2.0, DTYPE_TI)
                vel_norm = new_v.norm()
                if vel_norm > max_vel:
                    v_prev = new_v
                    new_v = new_v / vel_norm * max_vel
                    self._add_particle_impulse(env_id, p, IMPULSE_CLAMP, new_v - v_prev)

                # Boundary constraint
                new_x_check = self.particles[env_id, p].x + self.dt * new_v
                if ti.static(self.has_kinematic_boundary):
                    v_prev = new_v
                    _, new_v = self.kinematic_boundary.impose_particle_x_v(
                        env_id, new_x_check, new_v
                    )
                    self._add_particle_impulse(env_id, p, IMPULSE_CUP_PARTICLE, new_v - v_prev)
                    new_x_check = self.particles[env_id, p].x + self.dt * new_v
                v_prev = new_v
                _, new_v = self.boundary.impose_x_v(new_x_check, new_v)
                self._add_particle_impulse(env_id, p, IMPULSE_DOMAIN, new_v - v_prev)

                self.particles[env_id, p].v = new_v
                self.particles[env_id, p].C = new_C

    def advect(self):
        if self.has_rigid_bodies:
            self.reset_bodies_kernel()
            self.compute_COM_kernel()
            self.compute_H_kernel()
            self.compute_H_svd_kernel()
            self.compute_R_kernel()
        self.advect_kernel()

    @ti.kernel
    def reset_bodies_kernel(self):
        for env_id, body_id in ti.ndrange(self.num_envs, self.n_bodies):
            if self.bodies_i[body_id].mat_cls == MAT_RIGID:
                self.bodies[env_id, body_id].COM_t0 = ti.Vector.zero(DTYPE_TI, self.dim)
                self.bodies[env_id, body_id].COM_t1 = ti.Vector.zero(DTYPE_TI, self.dim)
                self.bodies[env_id, body_id].H = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                self.bodies[env_id, body_id].R = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                self.bodies[env_id, body_id].U = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                self.bodies[env_id, body_id].S = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                self.bodies[env_id, body_id].V = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)

    @ti.kernel
    def compute_COM_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used and self.particles_i[p].mat_cls == MAT_RIGID:
                body_id = self.particles_i[p].body_id
                self.bodies[env_id, body_id].COM_t0 += self.particles[env_id, p].x / ti.cast(self.bodies_i[body_id].n_particles, DTYPE_TI)
                self.bodies[env_id, body_id].COM_t1 += (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v) / ti.cast(self.bodies_i[body_id].n_particles, DTYPE_TI)

    @ti.kernel
    def compute_H_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used and self.particles_i[p].mat_cls == MAT_RIGID:
                body_id = self.particles_i[p].body_id
                self.bodies[env_id, body_id].H[0, 0] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[0] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[0]
                self.bodies[env_id, body_id].H[0, 1] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[0] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[1]
                self.bodies[env_id, body_id].H[0, 2] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[0] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[2]
                self.bodies[env_id, body_id].H[1, 0] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[1] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[0]
                self.bodies[env_id, body_id].H[1, 1] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[1] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[1]
                self.bodies[env_id, body_id].H[1, 2] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[1] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[2]
                self.bodies[env_id, body_id].H[2, 0] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[2] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[0]
                self.bodies[env_id, body_id].H[2, 1] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[2] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[1]
                self.bodies[env_id, body_id].H[2, 2] += (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0)[2] * (self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v - self.bodies[env_id, body_id].COM_t1)[2]

    @ti.kernel
    def compute_H_svd_kernel(self):
        for env_id, body_id in ti.ndrange(self.num_envs, self.n_bodies):
            if self.bodies_i[body_id].mat_cls == MAT_RIGID:
                self.bodies[env_id, body_id].U, self.bodies[env_id, body_id].S, self.bodies[env_id, body_id].V = ti.svd(self.bodies[env_id, body_id].H, DTYPE_TI)

    @ti.kernel
    def compute_R_kernel(self):
        for env_id, body_id in ti.ndrange(self.num_envs, self.n_bodies):
            if self.bodies_i[body_id].mat_cls == MAT_RIGID:
                self.bodies[env_id, body_id].R = self.bodies[env_id, body_id].V @ self.bodies[env_id, body_id].U.transpose()

    @ti.kernel
    def advect_kernel(self):
        for env_id, p in ti.ndrange(self.num_envs, self.n_particles):
            if self.particles_ng[env_id, p].used:
                new_x = self.particles[env_id, p].x
                
                if self.particles_i[p].mat_cls == MAT_RIGID:
                    body_id = self.particles_i[p].body_id
                    new_x = self.bodies[env_id, body_id].R @ (self.particles[env_id, p].x - self.bodies[env_id, body_id].COM_t0) + self.bodies[env_id, body_id].COM_t1
                else:
                    new_x = self.particles[env_id, p].x + self.dt * self.particles[env_id, p].v
                
                if ti.static(self.has_kinematic_boundary):
                    new_v = self.particles[env_id, p].v
                    new_x, new_v = self.kinematic_boundary.impose_particle_x_v(
                        env_id, new_x, new_v
                    )
                    self._add_particle_impulse(
                        env_id, p, IMPULSE_CUP_PARTICLE, new_v - self.particles[env_id, p].v
                    )
                    self.particles[env_id, p].v = new_v
                new_x, _ = self.boundary.impose_x_v(new_x, self.particles[env_id, p].v)
                self.particles[env_id, p].x = new_x

    def agent_move(self, action):
        if action is not None:
            self.agent.move(action)

    def substep(self, action=None):
        """Execute one substep of simulation.
        
        Args:
            action: Action to apply, or None for no action
        """
        if self.has_particles:
            self.reset_grid()

        if self.has_particles:
            self.p2g_kernel()

        self.agent_move(action)

        if self.has_particles:
            self.grid_op_kernel()
            self.implicit_viscosity_solve()
            self.g2p_kernel()
            self.advect()

    # ------------------------------------ io -------------------------------------#
    
    @ti.kernel
    def _readframe_kernel(self, env_ids: ti.types.ndarray(), 
                          x: ti.types.ndarray(), v: ti.types.ndarray(), 
                          C: ti.types.ndarray(), F: ti.types.ndarray(), 
                          used: ti.types.ndarray()):
        """Unified kernel for reading frame data."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            for j in ti.static(range(self.dim)):
                x[k, i, j] = self.particles[env_id, i].x[j]
                v[k, i, j] = self.particles[env_id, i].v[j]
                for d in ti.static(range(self.dim)):
                    C[k, i, j, d] = self.particles[env_id, i].C[j, d]
                    F[k, i, j, d] = self.particles[env_id, i].F[j, d]
            used[k, i] = self.particles_ng[env_id, i].used
    
    def readframe(self, env_ids=None):
        """Read frame data for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids)
        
        x = np.zeros((n_envs, self.n_particles, self.dim), dtype=DTYPE_NP)
        v = np.zeros((n_envs, self.n_particles, self.dim), dtype=DTYPE_NP)
        C = np.zeros((n_envs, self.n_particles, self.dim, self.dim), dtype=DTYPE_NP)
        F = np.zeros((n_envs, self.n_particles, self.dim, self.dim), dtype=DTYPE_NP)
        used = np.zeros((n_envs, self.n_particles), dtype=np.int32)
        
        if self.has_particles:
            self._readframe_kernel(env_ids, x, v, C, F, used)
        
        return {'x': x, 'v': v, 'C': C, 'F': F, 'used': used}
    
    @ti.kernel
    def _setframe_kernel(self, env_ids: ti.types.ndarray(),
                         x: ti.types.ndarray(), v: ti.types.ndarray(),
                         C: ti.types.ndarray(), F: ti.types.ndarray(),
                         used: ti.types.ndarray()):
        """Unified kernel for setting frame data."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            for j in ti.static(range(self.dim)):
                self.particles[env_id, i].x[j] = x[k, i, j]
                self.particles[env_id, i].v[j] = v[k, i, j]
                for d in ti.static(range(self.dim)):
                    self.particles[env_id, i].C[j, d] = C[k, i, j, d]
                    self.particles[env_id, i].F[j, d] = F[k, i, j, d]
            self.particles_ng[env_id, i].used = used[k, i]
    
    def setframe(self, x, v, C, F, used, env_ids=None):
        """Set frame data for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        if self.has_particles:
            self._setframe_kernel(env_ids, x, v, C, F, used)
    
    @ti.kernel
    def _set_x_kernel(self, env_ids: ti.types.ndarray(), x: ti.types.ndarray()):
        """Unified kernel for setting x."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            for j in ti.static(range(self.dim)):
                self.particles[env_id, i].x[j] = x[k, i, j]
    
    def set_x(self, x, env_ids=None):
        """Set particle positions for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        if self.has_particles:
            self._set_x_kernel(env_ids, x)
    
    @ti.kernel
    def _set_used_kernel(self, env_ids: ti.types.ndarray(), used: ti.types.ndarray()):
        """Unified kernel for setting used."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            self.particles_ng[env_id, i].used = used[k, i]
    
    def set_used(self, used, env_ids=None):
        """Set particle used flags for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        if self.has_particles:
            self._set_used_kernel(env_ids, used)

    def get_state(self, env_ids=None):
        """Get full simulation state for specified environments."""
        state = {}
        
        if self.has_particles:
            frame_data = self.readframe(env_ids=env_ids)
            state.update(frame_data)
        
        if self.agent is not None:
            state['agent'] = self.agent.get_state(env_ids=env_ids)
        
        return state

    def set_state(self, state, env_ids=None):
        """Set simulation state for specified environments."""
        if self.has_particles:
            self.setframe(state['x'], state['v'], state['C'], state['F'], state['used'], env_ids=env_ids)
        
        if self.agent is not None:
            self.agent.set_state(state['agent'], env_ids=env_ids)

    @ti.kernel
    def _get_x_kernel(self, env_ids: ti.types.ndarray(), x: ti.types.ndarray()):
        """Unified kernel for getting x."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            for j in ti.static(range(self.dim)):
                x[k, i, j] = self.particles[env_id, i].x[j]

    def get_x(self, env_ids=None):
        """Get particle positions for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids)
        
        x = np.zeros((n_envs, self.n_particles, self.dim), dtype=DTYPE_NP)
        if self.has_particles:
            self._get_x_kernel(env_ids, x)
        return x

    @ti.kernel
    def _get_used_kernel(self, env_ids: ti.types.ndarray(), used: ti.types.ndarray()):
        """Unified kernel for getting used."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            used[k, i] = self.particles_ng[env_id, i].used

    def get_used(self, env_ids=None):
        """Get particle used flags for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids)
        
        used = np.zeros((n_envs, self.n_particles), dtype=np.int32)
        if self.has_particles:
            self._get_used_kernel(env_ids, used)
        return used

    @ti.kernel
    def _get_rl_state_kernel(self, env_ids: ti.types.ndarray(), 
                              x: ti.types.ndarray(), v: ti.types.ndarray(), 
                              used: ti.types.ndarray()):
        """Unified kernel for getting RL state."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            for j in ti.static(range(self.dim)):
                x[k, i, j] = self.particles[env_id, i].x[j]
                v[k, i, j] = self.particles[env_id, i].v[j]
            used[k, i] = self.particles_ng[env_id, i].used

    # --------------------------------- GPU-Only (Zero-Copy) Methods -----------------------------------
    
    def _ensure_buffers(self, device='cuda'):
        """Lazy initialization of PyTorch buffers."""
        if not hasattr(self, '_torch_x') or self._torch_device != device:
            self._torch_device = device
            if self.has_particles:
                self._torch_x_single = torch.zeros(
                    (self.n_particles, self.dim), dtype=DTYPE_TC, device=device
                )
                self._torch_v_single = torch.zeros(
                    (self.n_particles, self.dim), dtype=DTYPE_TC, device=device
                )
                self._torch_used_single = torch.zeros(
                    (self.n_particles,), dtype=torch.int32, device=device
                )
                self._torch_x = torch.zeros(
                    (self.num_envs, self.n_particles, self.dim), dtype=DTYPE_TC, device=device
                )
                self._torch_v = torch.zeros(
                    (self.num_envs, self.n_particles, self.dim), dtype=DTYPE_TC, device=device
                )
                self._torch_used = torch.zeros(
                    (self.num_envs, self.n_particles), dtype=torch.int32, device=device
                )
    
    def get_rl_state(self, env_ids=None, device='cuda'):
        """Get RL state as tensors."""
        self._ensure_buffers(device)
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids_arr)
        
        state = {}
        
        if self.has_particles:
            if env_ids is None and n_envs == self.num_envs:
                x_buf = self._torch_x
                v_buf = self._torch_v
                used_buf = self._torch_used
            else:
                x_buf = torch.zeros((n_envs, self.n_particles, self.dim), dtype=DTYPE_TC, device=device)
                v_buf = torch.zeros((n_envs, self.n_particles, self.dim), dtype=DTYPE_TC, device=device)
                used_buf = torch.zeros((n_envs, self.n_particles), dtype=torch.int32, device=device)
            
            self._get_rl_state_kernel(env_ids_arr, x_buf, v_buf, used_buf)
            state['x'] = x_buf
            state['v'] = v_buf
            state['used'] = used_buf
        
        if self.agent is not None:
            state['agent'] = self.agent.get_state(env_ids=env_ids, device=device)
        
        return state

    @ti.kernel
    def get_state_render_kernel(self):
        """Get render state for all environments."""
        for env_id, i in ti.ndrange(self.num_envs, self.n_particles):
            global_idx = env_id * self.n_particles + i
            for j in ti.static(range(self.dim)):
                self.particles_render[global_idx].x[j] = ti.cast(self.particles[env_id, i].x[j], ti.f32)
            self.particles_render[global_idx].used = ti.cast(self.particles_ng[env_id, i].used, ti.i32)

    def get_state_render(self):
        if self.particles_render is None:
            return None
        self.get_state_render_kernel()
        return self.particles_render

    @ti.kernel
    def _get_v_kernel(self, env_ids: ti.types.ndarray(), v: ti.types.ndarray()):
        """Unified kernel for getting v."""
        for k, i in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[k]
            for j in ti.static(range(self.dim)):
                v[k, i, j] = self.particles[env_id, i].v[j]

    def get_v(self, env_ids=None):
        """Get particle velocities for specified environments."""
        env_ids = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids)
        
        v = np.zeros((n_envs, self.n_particles, self.dim), dtype=DTYPE_NP)
        if self.has_particles:
            self._get_v_kernel(env_ids, v)
        return v

    def redistribute_particles(self):
        """Regularize positions once per outer step, independently of CFL dt."""
        if self.has_particles and self.particle_redistribution_iterations:
            if self.particle_redistribution is None:
                self.particle_redistribution = ParticleRedistribution(
                    self, iterations=self.particle_redistribution_iterations
                )
            self.particle_redistribution.step()

    def step(self, action=None):
        """Execute one simulation step.
        
        Args:
            action: Action to apply (velocity, applied to each substep)
        """
        for i in range(self.n_substeps):
            self.substep(action)
            self.step_count += 1
        self.redistribute_particles()

    # --------------------------------- Reset Kernels -----------------------------------
    
    @ti.kernel
    def reset_particles_kernel(self, env_ids: ti.types.ndarray(), 
                       all_x: ti.types.ndarray(), all_used: ti.types.ndarray()):
        """Reset particles."""
        for idx, p in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[idx]
            for d in ti.static(range(self.dim)):
                self.particles[env_id, p].x[d] = all_x[idx, p, d]
            self.particles[env_id, p].v = ti.Vector.zero(DTYPE_TI, self.dim)
            self.particles[env_id, p].F = ti.Matrix.identity(DTYPE_TI, self.dim)
            self.particles[env_id, p].C = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.particles[env_id, p].F_tmp = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.particles[env_id, p].U = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.particles[env_id, p].S = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.particles[env_id, p].V = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.particles_ng[env_id, p].used = all_used[idx, p]
            self.diagnostic_last_shear_rate[env_id, p] = 0.0
            self.diagnostic_last_mu_eff_raw[env_id, p] = 0.0
            self.diagnostic_last_mu_eff_capped[env_id, p] = 0.0
            self.diagnostic_peak_shear_rate[env_id, p] = 0.0
            self.diagnostic_peak_mu_eff_raw[env_id, p] = 0.0
    
    @ti.kernel
    def reset_grid_kernel(self, env_ids: ti.types.ndarray()):
        """Reset grid."""
        if ti.static(self.dim == 3):
            for idx, gi, gj, gk in ti.ndrange(env_ids.shape[0], self.res[0], self.res[1], self.res[2]):
                env_id = env_ids[idx]
                self.grid[env_id, gi, gj, gk].v_in = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, gi, gj, gk].mass = 0.0
                self.grid[env_id, gi, gj, gk].v_out = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, gi, gj, gk].force = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, gi, gj, gk].v_before = ti.Vector.zero(DTYPE_TI, self.dim)
        else:
            for idx, gi, gj in ti.ndrange(env_ids.shape[0], self.res[0], self.res[1]):
                env_id = env_ids[idx]
                self.grid[env_id, gi, gj].v_in = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, gi, gj].mass = 0.0
                self.grid[env_id, gi, gj].v_out = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, gi, gj].force = ti.Vector.zero(DTYPE_TI, self.dim)
                self.grid[env_id, gi, gj].v_before = ti.Vector.zero(DTYPE_TI, self.dim)
    
    @ti.kernel
    def reset_bodies_kernel_for_envs(self, env_ids: ti.types.ndarray()):
        """Reset bodies for specified envs."""
        for idx, body_id in ti.ndrange(env_ids.shape[0], self.n_bodies):
            env_id = env_ids[idx]
            self.bodies[env_id, body_id].COM_t0 = ti.Vector.zero(DTYPE_TI, self.dim)
            self.bodies[env_id, body_id].COM_t1 = ti.Vector.zero(DTYPE_TI, self.dim)
            self.bodies[env_id, body_id].H = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.bodies[env_id, body_id].R = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.bodies[env_id, body_id].U = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.bodies[env_id, body_id].S = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
            self.bodies[env_id, body_id].V = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)

    def reset_envs(self, env_ids=None, init_x=None, init_used=None):
        """Reset environments to initial state."""
        if init_x is None or init_used is None:
            raise ValueError("init_x and init_used are required")
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids_arr)
        
        init_x = np.asarray(init_x, dtype=DTYPE_NP)
        init_used = np.asarray(init_used, dtype=np.int32)
        
        if init_x.ndim == 2:
            init_x = np.broadcast_to(init_x, (n_envs, self.n_particles, self.dim)).copy()
        if init_used.ndim == 1:
            init_used = np.broadcast_to(init_used, (n_envs, self.n_particles)).copy()
        
        self.reset_particles_kernel(env_ids_arr, init_x, init_used)
        self.reset_grid_kernel(env_ids_arr)
        if self.n_bodies > 0:
            self.reset_bodies_kernel_for_envs(env_ids_arr)
    
    def reset_env_with_particles(self, env_ids=None, particles_x=None, particles_used=None):
        """Reset envs with custom particle positions."""
        if not self.has_particles:
            return
        
        if particles_x is None:
            raise ValueError("particles_x is required")
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids_arr)
        
        particles_x = np.asarray(particles_x, dtype=DTYPE_NP)
        
        if particles_x.ndim == 2:
            if particles_x.shape[0] != self.n_particles:
                raise ValueError(f'Particle count mismatch: expected {self.n_particles}, got {particles_x.shape[0]}')
            particles_x = np.broadcast_to(particles_x, (n_envs, self.n_particles, self.dim)).copy()
        elif particles_x.shape[0] != n_envs or particles_x.shape[1] != self.n_particles:
            raise ValueError(f'Shape mismatch: expected ({n_envs}, {self.n_particles}, {self.dim}), got {particles_x.shape}')
        
        if particles_used is None:
            particles_used = np.ones((n_envs, self.n_particles), dtype=np.int32)
        else:
            particles_used = np.asarray(particles_used, dtype=np.int32)
            if particles_used.ndim == 1:
                particles_used = np.broadcast_to(particles_used, (n_envs, self.n_particles)).copy()
        
        self.reset_particles_kernel(env_ids_arr, particles_x, particles_used)
        self.reset_grid_kernel(env_ids_arr)
        if self.n_bodies > 0:
            self.reset_bodies_kernel_for_envs(env_ids_arr)
    
    @ti.kernel
    def offset_particles_kernel(self, env_ids: ti.types.ndarray(), offsets: ti.types.ndarray()):
        """Offset particle positions."""
        for idx, p in ti.ndrange(env_ids.shape[0], self.n_particles):
            env_id = env_ids[idx]
            if self.particles_ng[env_id, p].used:
                for d in ti.static(range(self.dim)):
                    self.particles[env_id, p].x[d] += offsets[idx, d]
    
    def apply_particle_offset(self, env_ids=None, offset=None):
        """Apply offset to particles."""
        if not self.has_particles or offset is None:
            return
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        offset = np.asarray(offset, dtype=DTYPE_NP)
        if offset.ndim == 1:
            offset = np.broadcast_to(offset, (n, self.dim)).copy()
        
        self.offset_particles_kernel(env_ids_arr, offset)

    # --------------------------------- Particle Injection -----------------------------------
    
    @ti.kernel
    def _inject_particles_kernel(
        self, 
        env_ids: ti.types.ndarray(),
        particle_ids: ti.types.ndarray(),
        positions: ti.types.ndarray(),
        velocities: ti.types.ndarray(),
        n_inject: ti.i32
    ):
        """Inject (activate) particles at specified positions with velocities."""
        for idx in range(env_ids.shape[0]):
            env_id = env_ids[idx]
            for i in range(n_inject):
                p_id = particle_ids[i]
                # Set position
                for d in ti.static(range(self.dim)):
                    self.particles[env_id, p_id].x[d] = positions[i, d]
                    self.particles[env_id, p_id].v[d] = velocities[i, d]
                # Reset other states
                self.particles[env_id, p_id].F = ti.Matrix.identity(DTYPE_TI, self.dim)
                self.particles[env_id, p_id].C = ti.Matrix.zero(DTYPE_TI, self.dim, self.dim)
                # Activate particle
                self.particles_ng[env_id, p_id].used = 1
    
    def inject_particles(self, env_ids=None, particle_ids=None, positions=None, velocities=None):
        """Inject (activate) particles at specified positions.
        
        Args:
            env_ids: Environment IDs to inject particles into
            particle_ids: Array of particle indices to activate (must be currently unused)
            positions: (N, 3) array of positions for each particle
            velocities: (N, 3) array of velocities for each particle (default: zero)
        """
        if not self.has_particles:
            return
        
        if particle_ids is None or positions is None:
            raise ValueError("particle_ids and positions are required")
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        
        particle_ids = np.asarray(particle_ids, dtype=np.int32)
        positions = np.asarray(positions, dtype=DTYPE_NP)
        n_inject = len(particle_ids)
        
        if positions.shape[0] != n_inject:
            raise ValueError(f"positions shape mismatch: expected {n_inject}, got {positions.shape[0]}")
        
        if velocities is None:
            velocities = np.zeros((n_inject, self.dim), dtype=DTYPE_NP)
        else:
            velocities = np.asarray(velocities, dtype=DTYPE_NP)
            if velocities.shape[0] != n_inject:
                raise ValueError(f"velocities shape mismatch: expected {n_inject}, got {velocities.shape[0]}")
        
        self._inject_particles_kernel(env_ids_arr, particle_ids, positions, velocities, n_inject)
