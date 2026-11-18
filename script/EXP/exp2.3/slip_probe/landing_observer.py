"""Material landing-plane observer used before the formal receiver scan."""
import numpy as np


class LandingObserver:
    """Record each particle's first downward crossing of a horizontal plane."""

    def __init__(self, env, plane_y, output_path):
        self.env = env.unwrapped
        self.sim = self.env.taichi_env.simulator
        self.plane_y = float(plane_y)
        self.output_path = output_path
        self.crossing_points = []
        self.crossing_lanes = []
        self.crossing_masses = []
        self.previous = None
        self.previous_used = None
        self.crossed = None
        self.mass = None
        self.samples = 0
        self.sum_mass = None
        self.sum_xz = None
        self.min_xz = None
        self.max_xz = None

    def sample(self):
        state = self.sim.get_rl_state(device=self.env.device)
        x = state['x'].cpu().numpy().astype(float)
        used = state['used'].cpu().numpy().astype(bool)
        if self.previous is None:
            base = self.sim.particles_i.mass.to_numpy().astype(float)
            factor = np.where(self.sim.use_per_env_params.to_numpy() == 1,
                              self.sim.mass_scale_per_env.to_numpy(), 1.)
            self.mass = base[None] * factor[:, None]
            n_envs = x.shape[0]
            self.previous = x.copy()
            self.previous_used = used.copy()
            self.crossed = np.zeros(used.shape, dtype=bool)
            self.sum_mass = np.zeros(n_envs)
            self.sum_xz = np.zeros((n_envs, 2))
            self.min_xz = np.full((n_envs, 2), np.inf)
            self.max_xz = np.full((n_envs, 2), -np.inf)
            self.samples = 1
            return np.zeros(used.shape, dtype=bool)
        dy = x[..., 1] - self.previous[..., 1]
        fraction = np.divide(self.plane_y-self.previous[..., 1], dy,
                             out=np.zeros_like(dy), where=np.abs(dy) > 1e-12)
        crossing = self.previous + fraction[..., None] * (x-self.previous)
        event = (used & self.previous_used & ~self.crossed &
                 (self.previous[..., 1] > self.plane_y) &
                 (x[..., 1] <= self.plane_y))
        for env_id in range(x.shape[0]):
            ids = event[env_id]
            if np.any(ids):
                weights = self.mass[env_id, ids]
                points = crossing[env_id, ids][:, [0, 2]]
                self.crossing_points.append(points.copy())
                self.crossing_lanes.append(np.full(len(points), env_id, dtype=int))
                self.crossing_masses.append(weights.copy())
                self.sum_mass[env_id] += weights.sum()
                self.sum_xz[env_id] += (points * weights[:, None]).sum(axis=0)
                self.min_xz[env_id] = np.minimum(self.min_xz[env_id], points.min(axis=0))
                self.max_xz[env_id] = np.maximum(self.max_xz[env_id], points.max(axis=0))
        self.crossed |= event
        self.previous = x.copy()
        self.previous_used = used.copy()
        self.samples += 1
        return event

    def deactivate_crossed(self, event):
        """Remove crossed particles from the preflight-only scene.

        This prevents the exploratory run from piling all material onto the
        table and becoming a different stability problem. Formal runs never
        call this method and retain all particles.
        """
        if np.any(event):
            used = self.previous_used.copy()
            used[event] = False
            self.sim.set_used(used.astype(np.int32))
            self.previous_used[event] = False

    def summary(self):
        np.savez_compressed(self.output_path,
                            points_xz=np.concatenate(self.crossing_points) if self.crossing_points else np.empty((0, 2)),
                            lane=np.concatenate(self.crossing_lanes) if self.crossing_lanes else np.empty(0, dtype=int),
                            mass_kg=np.concatenate(self.crossing_masses) if self.crossing_masses else np.empty(0))
        centroid = np.divide(self.sum_xz, self.sum_mass[:, None],
                             out=np.full_like(self.sum_xz, np.nan), where=self.sum_mass[:, None] > 0)
        return [dict(landing_plane_y_m=self.plane_y,
                     first_crossing_mass_g=float(1000*self.sum_mass[e]),
                     crossing_count=int(self.crossed[e].sum()),
                     weighted_centroid_x_m=float(centroid[e, 0]) if self.sum_mass[e] else None,
                     weighted_centroid_z_m=float(centroid[e, 1]) if self.sum_mass[e] else None,
                     min_crossing_x_m=float(self.min_xz[e, 0]) if self.sum_mass[e] else None,
                     max_crossing_x_m=float(self.max_xz[e, 0]) if self.sum_mass[e] else None,
                     min_crossing_z_m=float(self.min_xz[e, 1]) if self.sum_mass[e] else None,
                     max_crossing_z_m=float(self.max_xz[e, 1]) if self.sum_mass[e] else None,
                     samples=self.samples) for e in range(len(self.sum_mass))]
