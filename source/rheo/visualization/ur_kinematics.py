# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure NumPy UR7e forward/inverse kinematics for visualization.

This module intentionally avoids Taichi and simulator dependencies.  It is used
only to drive a renderer overlay; it does not model dynamics or collision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

KINEMATIC_SECTIONS = (
    "shoulder",
    "upper_arm",
    "forearm",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)

CHILD_LINKS = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
)


def _rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rpy_matrix(rpy: Iterable[float]) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in rpy]
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    return Rotation.from_rotvec(axis * float(angle)).as_matrix()


def _make_transform(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rpy_matrix(rpy)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return transform


def pose_from_xyz_rpy(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Return a 4x4 pose matrix from URDF-style xyz/rpy values."""
    return _make_transform(xyz, rpy)


def pose_from_pos_quat(pos: Iterable[float], quat_wxyz: Iterable[float]) -> np.ndarray:
    """Return a 4x4 pose matrix from position and a wxyz quaternion."""
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64)
    quat_xyzw = np.array(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    transform[:3, 3] = np.asarray(pos, dtype=np.float64)
    return transform


def _joint_transform(xyz, rpy, axis, angle: float) -> np.ndarray:
    transform = _make_transform(xyz, rpy)
    joint_motion = np.eye(4, dtype=np.float64)
    joint_motion[:3, :3] = _axis_angle_matrix(axis, angle)
    return transform @ joint_motion


def _wrap_to_near(value: float, reference: float) -> float:
    return float(reference + np.arctan2(np.sin(value - reference), np.cos(value - reference)))


def _load_yaml(path: Path) -> Mapping:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


class _JointLimitLoader(yaml.SafeLoader):
    pass


def _degrees_constructor(loader, node):
    return np.deg2rad(float(loader.construct_scalar(node)))


_JointLimitLoader.add_constructor("!degrees", _degrees_constructor)


def _load_joint_limits(path: Path) -> Dict[str, Tuple[float, float]]:
    if not path.exists():
        return {
            name: (-2.0 * np.pi, 2.0 * np.pi)
            for name in JOINT_NAMES
        }

    with path.open("r", encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=_JointLimitLoader)

    limits = {}
    for name in JOINT_NAMES:
        section = data.get("joint_limits", {}).get(name, {})
        limits[name] = (
            float(section.get("min_position", -2.0 * np.pi)),
            float(section.get("max_position", 2.0 * np.pi)),
        )
    return limits


@dataclass
class IKSolution:
    q: np.ndarray
    converged: bool
    position_error: float
    orientation_error: float
    iterations: int


class UR7eKinematics:
    """Forward/inverse kinematics for UR7e visualization."""

    def __init__(
        self,
        description_root: str,
        ur_type: str = "ur7e",
        base_pos=(0.0, 0.0, 0.0),
        base_rpy=(-np.pi / 2.0, 0.0, 0.0),
        length_scale: float = 1.0,
        joint_limits: Optional[Mapping[str, Tuple[float, float]]] = None,
    ):
        self.description_root = Path(description_root)
        self.ur_type = ur_type
        self.length_scale = float(length_scale)
        self.base_transform = pose_from_xyz_rpy(base_pos, base_rpy)
        self.joint_axes = tuple(np.array([0.0, 0.0, 1.0], dtype=np.float64) for _ in JOINT_NAMES)
        self.joint_origins = self._load_joint_origins()
        self.joint_limits = (
            dict(joint_limits)
            if joint_limits is not None
            else _load_joint_limits(
                self.description_root / "config" / ur_type / "joint_limits.yaml"
            )
        )
        self.q = np.zeros(len(JOINT_NAMES), dtype=np.float64)

    def _load_joint_origins(self):
        path = self.description_root / "config" / self.ur_type / "default_kinematics.yaml"
        if not path.exists():
            raise FileNotFoundError(f"UR kinematics file not found: {path}")
        data = _load_yaml(path)
        kinematics = data["kinematics"]
        origins = []
        for section in KINEMATIC_SECTIONS:
            values = kinematics[section]
            origins.append(
                (
                    np.array([values["x"], values["y"], values["z"]], dtype=np.float64),
                    np.array([values["roll"], values["pitch"], values["yaw"]], dtype=np.float64),
                )
            )
        return tuple((xyz * self.length_scale, rpy) for xyz, rpy in origins)

    def set_base_pose(self, base_pos, base_rpy):
        self.base_transform = pose_from_xyz_rpy(base_pos, base_rpy)

    def clamp_q(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).copy()
        for i, name in enumerate(JOINT_NAMES):
            lower, upper = self.joint_limits[name]
            q[i] = np.clip(q[i], lower, upper)
        return q

    def continuous_q(self, q: np.ndarray, reference: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).copy()
        reference = np.asarray(reference, dtype=np.float64)
        for i in range(len(q)):
            q[i] = _wrap_to_near(q[i], reference[i])
        return self.clamp_q(q)

    def fk(self, q: Optional[Iterable[float]] = None) -> Dict[str, np.ndarray]:
        q = self.q if q is None else self.clamp_q(np.asarray(q, dtype=np.float64))
        transforms: Dict[str, np.ndarray] = {}
        current = self.base_transform.copy()
        transforms["base_link"] = current.copy()

        current = current @ _make_transform(rpy=(0.0, 0.0, np.pi))
        transforms["base_link_inertia"] = current.copy()

        for i, link_name in enumerate(CHILD_LINKS):
            xyz, rpy = self.joint_origins[i]
            current = current @ _joint_transform(xyz, rpy, self.joint_axes[i], q[i])
            transforms[link_name] = current.copy()

        current = current @ _make_transform(rpy=(0.0, -np.pi / 2.0, -np.pi / 2.0))
        transforms["flange"] = current.copy()
        current = current @ _make_transform(rpy=(np.pi / 2.0, 0.0, np.pi / 2.0))
        transforms["tool0"] = current.copy()
        return transforms

    def tool_pose(self, q: Optional[Iterable[float]] = None) -> np.ndarray:
        return self.fk(q)["tool0"]

    @staticmethod
    def pose_error(current: np.ndarray, target: np.ndarray, orientation_weight: float = 1.0) -> np.ndarray:
        pos_error = target[:3, 3] - current[:3, 3]
        rot_error = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
        return np.concatenate([pos_error, orientation_weight * rot_error])

    def numerical_jacobian(
        self,
        q: np.ndarray,
        orientation_weight: float,
        eps: float = 1e-5,
    ) -> np.ndarray:
        base_pose = self.tool_pose(q)
        jacobian = np.zeros((6, len(JOINT_NAMES)), dtype=np.float64)
        for i in range(len(JOINT_NAMES)):
            q_step = q.copy()
            q_step[i] += eps
            pose_step = self.tool_pose(q_step)
            delta = self.pose_error(base_pose, pose_step, orientation_weight=orientation_weight)
            jacobian[:, i] = delta / eps
        return jacobian

    def solve_ik(
        self,
        target_pose: np.ndarray,
        seed: Optional[Iterable[float]] = None,
        max_iterations: int = 80,
        damping: float = 5e-2,
        tolerance_position: float = 2e-3,
        tolerance_orientation: float = 3e-2,
        orientation_weight: float = 0.5,
        max_step: float = 0.25,
    ) -> IKSolution:
        q = self.q.copy() if seed is None else np.asarray(seed, dtype=np.float64).copy()
        q = self.clamp_q(q)
        converged = False
        pos_norm = np.inf
        rot_norm = np.inf

        for iteration in range(1, max_iterations + 1):
            current = self.tool_pose(q)
            raw_error = self.pose_error(current, target_pose, orientation_weight=1.0)
            pos_norm = float(np.linalg.norm(raw_error[:3]))
            rot_norm = float(np.linalg.norm(raw_error[3:]))
            if pos_norm <= tolerance_position and rot_norm <= tolerance_orientation:
                converged = True
                break

            error = raw_error.copy()
            error[3:] *= orientation_weight
            jacobian = self.numerical_jacobian(q, orientation_weight=orientation_weight)
            system = jacobian @ jacobian.T + (damping * damping) * np.eye(6)
            dq = jacobian.T @ np.linalg.solve(system, error)
            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > max_step:
                dq *= max_step / dq_norm
            q = self.continuous_q(q + dq, q)

        self.q = q.copy()
        return IKSolution(
            q=q.copy(),
            converged=converged,
            position_error=pos_norm,
            orientation_error=rot_norm,
            iterations=iteration,
        )
