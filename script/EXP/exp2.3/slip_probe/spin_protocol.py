"""Shared ideal constant-spin protocol for simulation and calibration.

The sixth action is angular velocity about world ``z``.  With world ``y`` up,
clockwise means negative ``z`` when viewed from ``+z`` toward the origin.
The environment executes whole control steps, so requested durations are
rounded up and both values are recorded in metadata.
"""

from dataclasses import dataclass
import math
import numpy as np


YAW_AXIS = 5
DIRECTION_SIGN = {"clockwise": -1.0, "counterclockwise": 1.0}


@dataclass(frozen=True)
class SpinProtocol:
    omega_rad_s: float
    requested_duration_s: float
    direction: str
    control_dt_s: float
    spin_steps: int
    executed_duration_s: float
    action: np.ndarray

    @property
    def total_angle_rad(self) -> float:
        return self.signed_omega_rad_s * self.executed_duration_s

    @property
    def signed_omega_rad_s(self) -> float:
        return DIRECTION_SIGN[self.direction] * self.omega_rad_s


def duration_steps(seconds: float, control_dt_s: float) -> int:
    seconds, control_dt_s = float(seconds), float(control_dt_s)
    if not (math.isfinite(seconds) and math.isfinite(control_dt_s)):
        raise ValueError("seconds and control_dt_s must be finite")
    if seconds < 0 or control_dt_s <= 0:
        raise ValueError("seconds must be non-negative and control_dt_s positive")
    return max(0, int(math.ceil(seconds / control_dt_s - 1.0e-12)))


def build_spin_protocol(
    omega_rad_s: float,
    duration_s: float,
    direction: str = "clockwise",
    control_dt_s: float = 0.1,
) -> SpinProtocol:
    """Create a constant-yaw action and its discrete execution clock."""
    omega = float(omega_rad_s)
    duration = float(duration_s)
    dt = float(control_dt_s)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError("omega_rad_s must be positive; use direction for the sign")
    if not (math.isfinite(duration) and duration > 0.0):
        raise ValueError("duration_s must be positive")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError("control_dt_s must be positive")
    if direction not in DIRECTION_SIGN:
        raise ValueError(f"direction must be one of {tuple(DIRECTION_SIGN)}")
    steps = max(1, duration_steps(duration, dt))
    action = np.zeros(6, dtype=np.float32)
    action[YAW_AXIS] = np.float32(DIRECTION_SIGN[direction])
    return SpinProtocol(
        omega_rad_s=omega,
        requested_duration_s=duration,
        direction=direction,
        control_dt_s=dt,
        spin_steps=steps,
        executed_duration_s=steps * dt,
        action=action,
    )


def protocol_actions(protocol: SpinProtocol) -> np.ndarray:
    """Return one copy of the normalized action per spin decision step."""
    return np.repeat(protocol.action[None, :], protocol.spin_steps, axis=0)


def observed_spin(rows):
    """Measure rotation from the pre-motion pose through the last motion pose."""
    motion = [i for i, row in enumerate(rows) if row['phase'] == 'motion']
    if not motion:
        raise ValueError('no motion samples')
    first, last = max(0, motion[0]-1), motion[-1]
    angles = np.unwrap([row['cup_yaw_rad'] for row in rows])
    angle = float(angles[last]-angles[first])
    duration = rows[last]['time_s']-rows[first]['time_s']
    return dict(angle_rad=angle, mean_omega_rad_s=angle/duration)

