"""Read-only receiver geometry and particle-mass observation (y-up, z-spin)."""
from pathlib import Path
import hashlib

import numpy as np
from scipy.spatial import ConvexHull


def classify_receiver(x, used, inside, rim_y, aperture, margin=0.0):
    """Inventory is geometric, not a contact-force/scale measurement.

    Aperture contains 2-D half-space equations in world XZ. Margin only clips
    the SDF inventory at the rim; it never expands the inventory outside SDF.
    """
    live_inside = np.asarray(inside, bool) & used
    below = live_inside & (x[..., 1] <= rim_y[:, None] + margin)
    projected = np.einsum('epd,kd->epk', x[..., [0, 2]], aperture[:, :2]) + aperture[:, 2]
    above = used & (x[..., 1] > rim_y[:, None]) & np.all(projected <= 1e-8, axis=-1)
    return below, live_inside, above


class EntryTracker:
    """Unique downward rim crossings, interpolated at the plane, never recounted."""
    def __init__(self, x, used, rim_y, aperture):
        self.previous = x.copy()
        self.previous_used = used.copy()
        self.rim_y = rim_y
        self.aperture = aperture
        self.entered = np.zeros(used.shape, dtype=bool)
        self.crossed_outside = np.zeros(used.shape, dtype=bool)

    def update(self, x, used):
        dy = x[..., 1] - self.previous[..., 1]
        fraction = np.divide(self.rim_y[:, None] - self.previous[..., 1], dy,
                             out=np.zeros_like(dy), where=np.abs(dy) > 1e-12)
        crossing = self.previous + fraction[..., None] * (x - self.previous)
        plane = np.einsum('epd,kd->epk', crossing[..., [0, 2]], self.aperture[:, :2]) + self.aperture[:, 2]
        downward = (used & self.previous_used & (self.previous[..., 1] > self.rim_y[:, None])
                    & (x[..., 1] <= self.rim_y[:, None]))
        inside_aperture = np.all(plane <= 1e-8, axis=-1)
        entered = downward & inside_aperture
        self.crossed_outside |= downward & ~inside_aperture & ~self.entered
        self.entered |= entered
        self.previous = x.copy()
        self.previous_used = used.copy()
        return self.entered


def make_sdf_classifier(region):
    # Taichi kernels need evaluated type annotations (no postponed annotations).
    from rheo.taichi_compat import ti

    @ti.data_oriented
    class Classifier:
        def __init__(self):
            self.region = region

        @ti.kernel
        def run(self, x: ti.types.ndarray(), used: ti.types.ndarray(), inside: ti.types.ndarray()):
            for e, p in ti.ndrange(x.shape[0], x.shape[1]):
                if used[e, p] > 0:
                    point = ti.Vector([x[e, p, 0], x[e, p, 1], x[e, p, 2]])
                    inside[e, p] = ti.cast(self.region.sdf(e, point) <= 0, ti.i32)
    return Classifier()


class ReceiverObserver:
    def __init__(self, env, rim_margin_cells=0.0):
        self.env = env.unwrapped
        self.sim = self.env.taichi_env.simulator
        self.region = self.env.region_manager.get_region()
        if not np.allclose(self.region.euler, (0, 0, 0)):
            raise ValueError('receiver observer requires an upright receiving cup')
        self.classifier = make_sdf_classifier(self.region)
        vertices = np.asarray(self.region.get_vertices_np(env_id=0))
        rim = vertices[:, 1].max()
        top = vertices[np.abs(vertices[:, 1] - rim) < 1e-5][:, [0, 2]]
        self.aperture = ConvexHull(top).equations
        self.rim_y = np.array([self.region.get_vertices_np(env_id=e)[:, 1].max()
                               for e in range(self.env.num_envs)], dtype=float)
        if not np.allclose(self.region.pos_offset.to_numpy(), self.region.pos_offset.to_numpy()[0]):
            raise ValueError('receiver lanes must share one geometry and position')
        base = self.sim.particles_i.mass.to_numpy().astype(float)
        factor = np.where(self.sim.use_per_env_params.to_numpy() == 1,
                          self.sim.mass_scale_per_env.to_numpy(), 1.)
        self.mass = base[None] * factor[:, None]
        self.margin = float(rim_margin_cells) * float(self.sim.dx)
        self.tracker = None
        self.fill = None

    def sample(self, time_s, since_end_s, phase, step):
        import torch
        state = self.sim.get_rl_state(device=self.env.device)
        inside_t = torch.zeros_like(state['used'], dtype=torch.int32)
        self.classifier.run(state['x'].contiguous(), state['used'].contiguous(), inside_t)
        x = state['x'].cpu().numpy().astype(float)
        used = state['used'].cpu().numpy().astype(bool)
        inside = inside_t.cpu().numpy().astype(bool)
        below, inventory, above = classify_receiver(x, used, inside, self.rim_y, self.aperture, self.margin)
        if self.tracker is None:
            self.tracker = EntryTracker(x, used, self.rim_y, self.aperture)
            self.fill = (self.mass * used).sum(1)
            if np.any(self.fill <= 0):
                raise ValueError('initial fill mass must be positive')
        entered = self.tracker.update(x, used)
        below_uncaptured = used & (x[..., 1] <= self.rim_y[:, None]) & ~entered & ~below
        pose = self.env.agent.effectors[0].get_state(env_ids=None, device='cpu').numpy()
        rows = []
        for e in range(self.env.num_envs):
            q = pose[e, 3:7]
            yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
            mass = lambda mask: float(1000 * np.sum(self.mass[e] * mask[e]))
            total = mass(used)
            receiving = mass(below)
            row = dict(step=step, time_s=round(time_s, 9), time_since_spin_end_s=round(since_end_s, 9),
                       phase=phase, fill_mass_g=float(1000*self.fill[e]),
                       receiver_particle_count=int(below[e].sum()), receiver_mass_g=receiving,
                       receiver_mass_pct=100*receiving/(1000*self.fill[e]),
                       receiver_inventory_mass_g=mass(inventory), receiver_above_rim_mass_g=mass(above),
                       receiver_cumulative_crossed_g=mass(entered), total_mass_g=total,
                       receiver_uncaptured_below_rim_g=mass(below_uncaptured),
                       receiver_crossed_outside_before_entry_g=mass(self.tracker.crossed_outside),
                       receiver_entered_now_outside_g=mass(entered & used & ~below),
                       mass_conservation_pct=100*total/(1000*self.fill[e]), cup_yaw_rad=float(yaw))
            row.update({f'cup_pos_{a}_m': float(pose[e, j]) for j, a in enumerate('xyz')})
            row.update({f'cup_quat_{a}': float(q[j]) for j, a in enumerate('wxyz')})
            rows.append(row)
        return rows

    def metadata(self):
        sdf = Path(self.region.processed_sdf_path)
        return dict(receiver_mass_mode='target_sdf_inside_below_rim',
                    receiver_rim_y_m=self.rim_y.tolist(), receiver_rim_margin_m=self.margin,
                    receiver_region_mesh=self.region.raw_file, receiver_region_scale=list(self.region.scale),
                    receiver_sdf_path=str(sdf), receiver_sdf_sha256=hashlib.sha256(sdf.read_bytes()).hexdigest(),
                    receiver_aperture_halfspaces_xz=self.aperture.tolist(),
                    observable_limit='Geometric inventory includes in-cup free flight; not a contact force or scale response.',
                    crossing_definition='Unique downward interpolated rim crossings; re-entry never counted twice.',
                    capture_diagnostic_limit='Uncaptured below rim/outside-aperture crossings flag possible misses, not source residue. Sampling may miss crossings; inventory below 100% alone is not spill evidence.')
