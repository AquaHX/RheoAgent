"""Optional minimum-separation redistribution for under-resolved liquid MPM.

This is a geometric regularizer, not a pressure or incompressibility solve.
It removes particle clustering without damping particle velocities or changing
constitutive parameters. Corrections preserve mass-weighted position in the
absence of contact; wall projection can exchange position with the boundary.
Angular momentum and potential energy are not guaranteed to be preserved by
position redistribution, so transport and free-motion validation are required.
"""

from numbers import Integral

from rheo.macros import DTYPE_TI, EPS, MAT_LIQUID
from rheo.taichi_compat import ti


def validate_redistribution_iterations(iterations):
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 0:
        raise ValueError("particle redistribution iterations must be a non-negative integer")
    return int(iterations)


@ti.data_oriented
class ParticleRedistribution:
    """Jacobi pair corrections using bins local to each vector environment.

    The rest separation is the simulator's particle diameter (dx / 2). Each
    iteration bounds displacement to 0.2 diameters and applies equal, opposite
    mass-weighted pair corrections. It changes positions only. Bins are rebuilt
    from live state, including after partial environment resets.
    """

    def __init__(self, simulator, *, iterations=3):
        self.iterations = validate_redistribution_iterations(iterations)
        if simulator is None or simulator.dim != 3:
            raise ValueError("particle redistribution requires a 3D simulator")
        self.sim = simulator
        self.distance = simulator.particle_size
        shape = (simulator.num_envs, simulator.n_particles)
        self.head = ti.field(ti.i32, shape=(simulator.num_envs, *simulator.res))
        self.head.fill(-1)
        self.next_particle = ti.field(ti.i32, shape=shape)
        self.cell = ti.Vector.field(3, ti.i32, shape=shape)
        self.degree = ti.field(ti.i32, shape=shape)
        self.delta = ti.Vector.field(3, DTYPE_TI, shape=shape)

    @ti.func
    def _is_liquid(self, env_id, particle_id):
        return (
            self.sim.particles_ng[env_id, particle_id].used != 0
            and self.sim.particles_i[particle_id].mat_cls == MAT_LIQUID
        )

    @ti.func
    def _valid_cell(self, cell):
        valid = True
        for axis in ti.static(range(3)):
            valid = valid and 0 <= cell[axis] < self.sim.res[axis]
        return valid

    @ti.kernel
    def _clear_bins(self):
        # Clear previous occupied cells before rebuilding, even for dead lanes.
        for env_id, particle_id in ti.ndrange(self.sim.num_envs, self.sim.n_particles):
            self.head[env_id, self.cell[env_id, particle_id]] = -1

    @ti.kernel
    def _build_bins(self):
        # Each environment owns its linked lists. Serial insertion within an
        # environment is deterministic and avoids fixed-capacity bin overflow.
        for env_id in range(self.sim.num_envs):
            for particle_id in range(self.sim.n_particles):
                if self._is_liquid(env_id, particle_id):
                    cell = (
                        (self.sim.particles[env_id, particle_id].x - self.sim.domain_origin)
                        * self.sim.inv_dx
                    ).cast(ti.i32)
                    if self._valid_cell(cell):
                        self.cell[env_id, particle_id] = cell
                        self.next_particle[env_id, particle_id] = self.head[env_id, cell]
                        self.head[env_id, cell] = particle_id

    @ti.kernel
    def _count_neighbors(self):
        for env_id, particle_id in ti.ndrange(self.sim.num_envs, self.sim.n_particles):
            count = 0
            if self._is_liquid(env_id, particle_id):
                position = self.sim.particles[env_id, particle_id].x
                for offset in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
                    cell = self.cell[env_id, particle_id] + offset
                    if self._valid_cell(cell):
                        other = self.head[env_id, cell]
                        while other >= 0:
                            if other != particle_id:
                                distance = (position - self.sim.particles[env_id, other].x).norm()
                                if distance < self.distance:
                                    count += 1
                            other = self.next_particle[env_id, other]
            self.degree[env_id, particle_id] = count

    @ti.kernel
    def _compute_shifts(self):
        for env_id, particle_id in ti.ndrange(self.sim.num_envs, self.sim.n_particles):
            delta = ti.Vector.zero(DTYPE_TI, 3)
            if self._is_liquid(env_id, particle_id):
                position = self.sim.particles[env_id, particle_id].x
                mass = self.sim.particles_i[particle_id].mass
                for offset in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
                    cell = self.cell[env_id, particle_id] + offset
                    if self._valid_cell(cell):
                        other = self.head[env_id, cell]
                        while other >= 0:
                            if other != particle_id:
                                difference = position - self.sim.particles[env_id, other].x
                                distance = difference.norm()
                                if distance < self.distance:
                                    direction = ti.Vector.zero(DTYPE_TI, 3)
                                    if distance > 1e-10:
                                        direction = difference / distance
                                    else:
                                        # Antisymmetric tie-break for coincident particles.
                                        axis = (ti.min(particle_id, other) * 17 + ti.max(particle_id, other) * 13) % 3
                                        direction[axis] = 1.0 if particle_id < other else -1.0
                                    degree = ti.max(self.degree[env_id, particle_id], self.degree[env_id, other])
                                    other_mass = self.sim.particles_i[other].mass
                                    weight = other_mass / ti.max(mass + other_mass, EPS)
                                    correction = ti.min(self.distance - distance, 0.2 * self.distance)
                                    delta += weight * correction * direction / ti.max(degree, 1)
                            other = self.next_particle[env_id, other]
            self.delta[env_id, particle_id] = delta

    @ti.kernel
    def _apply_shifts(self):
        for env_id, particle_id in ti.ndrange(self.sim.num_envs, self.sim.n_particles):
            if self._is_liquid(env_id, particle_id):
                position = self.sim.particles[env_id, particle_id].x + self.delta[env_id, particle_id]
                velocity = self.sim.particles[env_id, particle_id].v
                if ti.static(self.sim.n_statics > 0):
                    for static_id in ti.static(range(self.sim.n_statics)):
                        if ti.static(self.sim.statics[static_id].has_dynamics):
                            phi = self.sim.statics[static_id].sdf(env_id, position)
                            if phi < 0:
                                normal = self.sim.statics[static_id].normal(env_id, position)
                                if normal.norm() > EPS:
                                    position += (-phi + 1e-6) * normal / normal.norm()
                if ti.static(self.sim.has_kinematic_boundary):
                    position, _ = self.sim.kinematic_boundary.impose_particle_x_v(env_id, position, velocity)
                position, _ = self.sim.boundary.impose_x_v(position, velocity)
                self.sim.particles[env_id, particle_id].x = position

    def step(self):
        for _ in range(self.iterations):
            self._clear_bins()
            self._build_bins()
            self._count_neighbors()
            self._compute_shifts()
            self._apply_shifts()
