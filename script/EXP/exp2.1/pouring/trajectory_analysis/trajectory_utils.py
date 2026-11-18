#!/usr/bin/env python3
"""Shared data utilities for pouring trajectory collection and analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


PARAM_NAMES = ("mu", "rho", "yield_stress", "flow_index", "slip_length")
TRAJECTORY_CHANNELS = (
    "relative_pos_x",
    "relative_pos_y",
    "relative_pos_z",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
    "linear_vel_x",
    "linear_vel_y",
    "linear_vel_z",
    "angular_vel_x",
    "angular_vel_y",
    "angular_vel_z",
    "action_0",
    "action_1",
    "action_2",
    "action_3",
    "action_4",
    "action_5",
    "collection_rate",
)


@dataclass(frozen=True)
class TrajectoryDataset:
    episode_offsets: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    linear_velocities: np.ndarray
    angular_velocities: np.ndarray
    actions: np.ndarray
    collection_rates: np.ndarray
    latent: np.ndarray | None

    @property
    def num_episodes(self) -> int:
        return int(self.episode_offsets.size - 1)

    def episode_slice(self, episode_index: int) -> slice:
        start = int(self.episode_offsets[episode_index])
        stop = int(self.episode_offsets[episode_index + 1])
        return slice(start, stop)


def load_dataset(path: Path) -> TrajectoryDataset:
    with np.load(path, allow_pickle=False) as data:
        latent = data["latent"].astype(np.float32) if "latent" in data.files else None
        return TrajectoryDataset(
            episode_offsets=data["episode_offsets"].astype(np.int64),
            positions=data["positions"].astype(np.float32),
            quaternions=data["quaternions"].astype(np.float32),
            linear_velocities=data["linear_velocities"].astype(np.float32),
            angular_velocities=data["angular_velocities"].astype(np.float32),
            actions=data["actions"].astype(np.float32),
            collection_rates=data["collection_rates"].astype(np.float32),
            latent=latent,
        )


def resample_sequence(sequence: np.ndarray, target_steps: int) -> np.ndarray:
    if sequence.ndim != 2:
        raise ValueError(f"Expected a 2D sequence, got shape {sequence.shape}")
    if sequence.shape[0] == 0:
        raise ValueError("Cannot resample an empty sequence")
    if target_steps < 2:
        raise ValueError("target_steps must be at least 2")
    if sequence.shape[0] == 1:
        return np.repeat(sequence, target_steps, axis=0).astype(np.float32)

    source_t = np.linspace(0.0, 1.0, sequence.shape[0], dtype=np.float64)
    target_t = np.linspace(0.0, 1.0, target_steps, dtype=np.float64)
    output = np.empty((target_steps, sequence.shape[1]), dtype=np.float32)
    for channel in range(sequence.shape[1]):
        output[:, channel] = np.interp(target_t, source_t, sequence[:, channel])
    return output


def canonicalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    output = quaternions.astype(np.float32, copy=True)
    for index in range(1, output.shape[0]):
        if float(np.dot(output[index - 1], output[index])) < 0.0:
            output[index] *= -1.0
    return output


def yaw_z_from_quaternions(quaternions: np.ndarray) -> np.ndarray:
    """从四元数 (w,x,y,z) 提取绕世界 z 轴的扭转角，返回 (T, 2) 的 (cos, sin)。

    Pour 任务只有绕 z 的倾倒角在变化（action_scale_v 把 wx, wy 置零），其余两个转角恒定。
    因此把 4 维四元数降到 z 倾角的 (cos, sin) 两维：既去掉冗余/近常数维，又用 cos/sin
    规避角度 wrap 的跳变。twist_z = 2 * atan2(qz, qw) 对纯 z 旋转精确。
    """
    w = quaternions[:, 0]
    z = quaternions[:, 3]
    angle = 2.0 * np.arctan2(z, w)
    return np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)


def _episode_sequence(
    dataset: TrajectoryDataset,
    episode_index: int,
    orientation: str = "quat",
) -> Tuple[np.ndarray, List[str]]:
    """拼出单条 episode 的 (T, C) 原始序列及其通道名。"""
    episode = dataset.episode_slice(episode_index)
    positions = dataset.positions[episode]
    relative_positions = positions - positions[:1]
    quaternions = canonicalize_quaternions(dataset.quaternions[episode])
    if orientation == "quat":
        orient_block = quaternions
        orient_names = ["quat_w", "quat_x", "quat_y", "quat_z"]
    elif orientation == "yaw_z":
        orient_block = yaw_z_from_quaternions(quaternions)
        orient_names = ["yaw_z_cos", "yaw_z_sin"]
    else:
        raise ValueError(f"unknown orientation mode: {orientation}")
    sequence = np.concatenate(
        [
            relative_positions,
            orient_block,
            dataset.linear_velocities[episode],
            dataset.angular_velocities[episode],
            dataset.actions[episode],
            dataset.collection_rates[episode, None],
        ],
        axis=1,
    )
    names = (
        ["relative_pos_x", "relative_pos_y", "relative_pos_z"]
        + orient_names
        + ["linear_vel_x", "linear_vel_y", "linear_vel_z"]
        + ["angular_vel_x", "angular_vel_y", "angular_vel_z"]
        + [f"action_{i}" for i in range(dataset.actions.shape[1])]
        + ["collection_rate"]
    )
    return sequence, names


def _pad_and_hold(sequence: np.ndarray, target_len: int, zero_on_pad: np.ndarray) -> np.ndarray:
    """把 (T, C) 序列补齐/截断到 (target_len, C)。

    提前结束(T<target_len)：用最后一帧填充，``zero_on_pad`` 为真的通道(速度/动作)置零，
    其余(位置/姿态/collection_rate)保持末值 —— 表示"任务完成、杯子冻结在末位姿"。
    """
    length = sequence.shape[0]
    if length >= target_len:
        return sequence[:target_len].astype(np.float32)
    pad_row = sequence[-1].copy()
    pad_row[zero_on_pad] = 0.0
    pad = np.tile(pad_row, (target_len - length, 1))
    return np.vstack([sequence, pad]).astype(np.float32)


def build_trajectory_features(
    dataset: TrajectoryDataset,
    target_steps: int,
    *,
    drop_channels: Sequence[str] = (),
    window: str = "resample",
    fixed_window_len: int | None = None,
    orientation: str = "quat",
) -> Tuple[np.ndarray, List[str]]:
    """把变长轨迹变成定长特征向量。

    balancing 选项（用于隔离"完成时间"这一混淆变量）：
    - ``drop_channels``：剔除指定通道（如 ``collection_rate`` 这种"结果"而非"控制"
      的通道），避免聚类/分类围绕成功与否而非控制策略展开。
    - ``window="resample"``：按归一化时间插值到 ``target_steps``（默认，去掉绝对时长
      但会把提前终止的轨迹拉伸，残留"截断阶段"混淆）。
    - ``window="fixed"``：取每条轨迹的前 ``fixed_window_len`` 步（默认取所有 episode
      的最短长度），不拉伸、不截断到成功点，apples-to-apples 比较早期"控制阶段"。
    - ``window="pad"``：补齐到公共最大长度（默认所有 episode 的最长长度），提前结束的
      episode 用"最后姿态保持、速度/动作置零、collection_rate 保持末值"填充，表示
      "任务完成、杯子冻结在末位姿"。最物理诚实，保留真实节奏与完整轨迹；但会强编码
      完成时间（受物理排空速率驱动，未必是策略适应）——想隔离控制适应用 ``fixed``。
    - ``orientation="quat"``（默认，4 维四元数）或 ``"yaw_z"``（绕 z 倾角的 cos/sin，
      2 维；Pour 只有 z 转角在变，其余两转角恒定）。
    """
    _, all_names = _episode_sequence(dataset, 0, orientation)
    keep = [i for i, name in enumerate(all_names) if name not in set(drop_channels)]
    kept_channels = [all_names[i] for i in keep]
    # pad 填充时置零的通道（速度/动作），其余（位置/姿态/collection_rate）保持末值
    zero_on_pad = np.asarray(
        ["vel" in name or name.startswith("action") for name in kept_channels], dtype=bool
    )

    lengths = [dataset.episode_slice(i).stop - dataset.episode_slice(i).start
               for i in range(dataset.num_episodes)]
    if window == "fixed":
        length = int(fixed_window_len) if fixed_window_len else int(min(lengths))
        if length < 2:
            raise ValueError("fixed window length must be at least 2")
        if length > min(lengths):
            raise ValueError(
                f"fixed window length {length} exceeds shortest episode length {min(lengths)}"
            )
        steps = length
    elif window == "pad":
        steps = int(fixed_window_len) if fixed_window_len else int(max(lengths))
        if steps < 2:
            raise ValueError("pad window length must be at least 2")
    elif window == "resample":
        steps = target_steps
    else:
        raise ValueError(f"unknown window mode: {window}")

    features: List[np.ndarray] = []
    for episode_index in range(dataset.num_episodes):
        sequence = _episode_sequence(dataset, episode_index, orientation)[0][:, keep]
        if window == "pad":
            sequence = _pad_and_hold(sequence, steps, zero_on_pad)
        elif window == "fixed":
            sequence = sequence[:steps]
        else:
            sequence = resample_sequence(sequence, steps)
        features.append(sequence.reshape(-1))

    channel_names = [
        f"t{step:03d}_{channel}"
        for step in range(steps)
        for channel in kept_channels
    ]
    return np.stack(features).astype(np.float32), channel_names


def build_latent_features(dataset: TrajectoryDataset) -> Tuple[np.ndarray, List[str]]:
    if dataset.latent is None:
        raise ValueError("Dataset does not contain latent features; recollect with --record_latent")

    rows: List[np.ndarray] = []
    for episode_index in range(dataset.num_episodes):
        latent = dataset.latent[dataset.episode_slice(episode_index)]
        rows.append(np.concatenate([latent.mean(axis=0), latent.max(axis=0), latent[-1]], axis=0))

    latent_dim = dataset.latent.shape[1]
    names = [f"latent_mean_{i}" for i in range(latent_dim)]
    names += [f"latent_max_{i}" for i in range(latent_dim)]
    names += [f"latent_final_{i}" for i in range(latent_dim)]
    return np.stack(rows).astype(np.float32), names


def generate_sobol_samples(
    n_samples: int,
    seed: int,
    ranges: Dict[str, Tuple[float, float]],
    log_scale_names: Sequence[str] = ("mu",),
) -> np.ndarray:
    from scipy.stats import qmc

    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    exponent = int(np.ceil(np.log2(n_samples)))
    unit_samples = qmc.Sobol(d=len(PARAM_NAMES), scramble=True, seed=seed).random_base2(exponent)
    unit_samples = unit_samples[:n_samples]

    output = np.empty_like(unit_samples, dtype=np.float32)
    log_scale_names = set(log_scale_names)
    for column, name in enumerate(PARAM_NAMES):
        low, high = ranges[name]
        if name in log_scale_names:
            if low <= 0.0:
                raise ValueError(f"Log-scale range for {name} must be positive: {(low, high)}")
            output[:, column] = np.exp(
                np.log(low) + unit_samples[:, column] * (np.log(high) - np.log(low))
            )
        else:
            output[:, column] = low + unit_samples[:, column] * (high - low)
    return output


def robust_standardize(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.median(features, axis=0)
    q25, q75 = np.percentile(features, [25.0, 75.0], axis=0)
    scale = q75 - q25
    # 近常数通道（如确定性初始条件下的早期步、pad 尾部）IQR 极小但非零，若只除以它会被
    # 放大到主导距离。对 IQR 设相对下限（典型 IQR 的 1%），再对标准化结果 winsorize 到
    # ±10 IQR，使这类通道无法凭单个离群值主导 L2 距离。
    positive = scale[scale > 1e-12]
    floor = 1e-2 * float(np.median(positive)) if positive.size else 1.0
    scale = np.maximum(scale, max(floor, 1e-8))
    standardized = np.clip((features - center) / scale, -10.0, 10.0)
    return standardized.astype(np.float32), center, scale
