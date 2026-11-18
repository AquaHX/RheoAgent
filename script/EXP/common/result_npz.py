#!/usr/bin/env python3
"""Canonical NPZ schema for Pouring sensitivity-analysis results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


SCHEMA_VERSION = 2
PARAMETER_NAMES = ("mu", "rho", "yield_stress", "flow_index", "slip_length")


def result_npz_name(stem: str) -> str:
    stem = Path(stem).name
    for suffix in ("_rate_curves.npz", "_results.npz", ".npz"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return f"{stem}_results.npz"


def result_npz_candidates(stem: str) -> tuple[str, ...]:
    canonical = result_npz_name(stem).replace("friction", "slip_length")
    legacy = canonical.replace("slip_length", "friction")
    return tuple(dict.fromkeys((canonical, legacy)))


def resolve_result_path(input_dir: Path, stem: str) -> Path:
    candidates = result_npz_candidates(stem)
    for name in candidates:
        path = input_dir / name
        if path.is_file():
            return path
    return input_dir / candidates[0]


def save_columns_npz(path: Path, columns: Mapping[str, np.ndarray]) -> None:
    """Save table-like columns without colliding with NumPy's ``file`` argument."""
    arrays: dict[str, np.ndarray] = {
        "table_schema_version": np.asarray(1, dtype=np.int32),
        "column_names": np.asarray(list(columns)),
    }
    for name, values in columns.items():
        value = np.asarray(values)
        if value.dtype.kind == "O":
            value = value.astype(str)
        arrays[f"column__{name}"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **arrays)


def _trace_matrix(episode_traces: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray([len(trace) for trace in episode_traces], dtype=np.int32)
    max_len = int(lengths.max()) if lengths.size else 0
    matrix = np.full((len(episode_traces), max_len), np.nan, dtype=np.float32)
    for index, trace in enumerate(episode_traces):
        if trace:
            matrix[index, : len(trace)] = np.asarray(trace, dtype=np.float32)
    return matrix, lengths


def _validate_parameters(parameters: np.ndarray, parameter_names: Sequence[str]) -> np.ndarray:
    values = np.asarray(parameters, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(parameter_names):
        raise ValueError(
            f"parameters must have shape [N, {len(parameter_names)}], got {values.shape}"
        )
    return values


def save_single_result(
    path: Path,
    *,
    model_name: str,
    parameters: np.ndarray,
    episode_traces: Sequence[Sequence[float]],
    terminal_ratios: np.ndarray,
    episode_steps: np.ndarray,
    invalid_episodes: np.ndarray,
    extra_fields: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Save one model. Rates in the NPZ use percent units throughout."""
    parameters = _validate_parameters(parameters, PARAMETER_NAMES)
    rate_matrix, lengths = _trace_matrix(episode_traces)
    terminal_rates = np.asarray(terminal_ratios, dtype=np.float32).reshape(-1) * 100.0
    episode_steps = np.asarray(episode_steps, dtype=np.int32).reshape(-1)
    invalid_episodes = np.asarray(invalid_episodes, dtype=bool).reshape(-1)
    n = parameters.shape[0]
    if not (
        rate_matrix.shape[0]
        == terminal_rates.size
        == episode_steps.size
        == invalid_episodes.size
        == n
    ):
        raise ValueError(
            "parameters, traces, terminal ratios, steps, and invalid flags must have equal rows"
        )
    if np.any(lengths - 1 != episode_steps):
        raise ValueError("trace lengths must equal episode_steps + 1")

    for index, length in enumerate(lengths):
        if length > 0:
            rate_matrix[index, length - 1] = terminal_rates[index]

    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int32),
        "model_name": np.asarray(model_name),
        "parameter_names": np.asarray(PARAMETER_NAMES),
        "parameters": parameters,
        "rate_matrix": rate_matrix,
        "lengths": lengths,
        "terminal_rates": terminal_rates,
        "episode_steps": episode_steps,
        "efficiency": terminal_rates / np.maximum(episode_steps, 1),
        "invalid_episodes": invalid_episodes,
    }
    for name, values in (extra_fields or {}).items():
        value = np.asarray(values)
        if value.shape != (n,):
            raise ValueError(f"extra field {name!r} must have shape {(n,)}, got {value.shape}")
        arrays[f"extra__{name}"] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def save_condition_result(
    path: Path,
    *,
    model_name: str,
    condition_names: Sequence[str],
    parameters: np.ndarray,
    episode_traces: Sequence[Sequence[float]],
    terminal_ratios: np.ndarray,
    episode_steps: np.ndarray,
    invalid_episodes: np.ndarray,
    extra_fields: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Save interleaved conditions with arrays shaped [condition, sample, ...]."""
    parameters = _validate_parameters(parameters, PARAMETER_NAMES)
    conditions = tuple(condition_names)
    n_samples = parameters.shape[0]
    n_conditions = len(conditions)
    expected = n_samples * n_conditions
    if len(episode_traces) != expected:
        raise ValueError(f"expected {expected} interleaved traces, got {len(episode_traces)}")

    condition_traces = [
        [episode_traces[sample * n_conditions + condition] for sample in range(n_samples)]
        for condition in range(n_conditions)
    ]
    matrices_and_lengths = [_trace_matrix(traces) for traces in condition_traces]
    max_len = max((matrix.shape[1] for matrix, _ in matrices_and_lengths), default=0)
    rate_matrix = np.full(
        (n_conditions, n_samples, max_len), np.nan, dtype=np.float32
    )
    lengths = np.zeros((n_conditions, n_samples), dtype=np.int32)
    for condition, (matrix, condition_lengths) in enumerate(matrices_and_lengths):
        rate_matrix[condition, :, : matrix.shape[1]] = matrix
        lengths[condition] = condition_lengths

    terminal_rates = np.asarray(terminal_ratios, dtype=np.float32)
    steps = np.asarray(episode_steps, dtype=np.int32)
    invalid = np.asarray(invalid_episodes, dtype=bool)
    if terminal_rates.shape == (n_samples, n_conditions):
        terminal_rates = terminal_rates.T
    if steps.shape == (n_samples, n_conditions):
        steps = steps.T
    if invalid.shape == (n_samples, n_conditions):
        invalid = invalid.T
    if terminal_rates.shape != (n_conditions, n_samples):
        raise ValueError(f"terminal_ratios has invalid shape {terminal_rates.shape}")
    if steps.shape != (n_conditions, n_samples):
        raise ValueError(f"episode_steps has invalid shape {steps.shape}")
    if invalid.shape != (n_conditions, n_samples):
        raise ValueError(f"invalid_episodes has invalid shape {invalid.shape}")
    if np.any(lengths - 1 != steps):
        raise ValueError("condition trace lengths must equal episode_steps + 1")
    terminal_rates = terminal_rates * 100.0

    for condition in range(n_conditions):
        for sample, length in enumerate(lengths[condition]):
            if length > 0:
                rate_matrix[condition, sample, length - 1] = terminal_rates[condition, sample]

    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int32),
        "model_name": np.asarray(model_name),
        "condition_names": np.asarray(conditions),
        "parameter_names": np.asarray(PARAMETER_NAMES),
        "parameters": parameters,
        "rate_matrix": rate_matrix,
        "lengths": lengths,
        "terminal_rates": terminal_rates,
        "episode_steps": steps,
        "efficiency": terminal_rates / np.maximum(steps, 1),
        "invalid_episodes": invalid,
    }
    for name, values in (extra_fields or {}).items():
        value = np.asarray(values)
        if value.shape != (n_samples,):
            raise ValueError(
                f"extra field {name!r} must have shape {(n_samples,)}, got {value.shape}"
            )
        arrays[f"extra__{name}"] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


@dataclass(frozen=True)
class ResultData:
    path: Path
    model_name: str
    parameter_names: tuple[str, ...]
    parameters: np.ndarray
    rate_matrix: np.ndarray
    lengths: np.ndarray
    terminal_rates: np.ndarray
    episode_steps: np.ndarray
    efficiency: np.ndarray
    invalid_episodes: np.ndarray
    condition_names: tuple[str, ...]
    extras: dict[str, np.ndarray]

    def condition_index(self, condition: str | None = None) -> int | None:
        if self.rate_matrix.ndim == 2:
            if condition not in (None, self.model_name, "real"):
                raise KeyError(f"{self.path.name} has no condition {condition!r}")
            return None
        if condition is None:
            raise ValueError(f"condition is required for multi-condition file {self.path.name}")
        try:
            return self.condition_names.index(condition)
        except ValueError as exc:
            raise KeyError(
                f"condition {condition!r} not found in {self.path.name}: {self.condition_names}"
            ) from exc

    def arrays_for(self, condition: str | None = None) -> tuple[np.ndarray, ...]:
        index = self.condition_index(condition)
        if index is None:
            rate_matrix = self.rate_matrix.copy()
            terminal_rates = self.terminal_rates.copy()
            rate_matrix[self.invalid_episodes] = np.nan
            terminal_rates[self.invalid_episodes] = np.nan
            return rate_matrix, self.lengths, terminal_rates, self.episode_steps
        rate_matrix = self.rate_matrix[index].copy()
        terminal_rates = self.terminal_rates[index].copy()
        invalid = self.invalid_episodes[index]
        rate_matrix[invalid] = np.nan
        terminal_rates[invalid] = np.nan
        return rate_matrix, self.lengths[index], terminal_rates, self.episode_steps[index]

    def to_frame(self) -> pd.DataFrame:
        import pandas as pd

        frame = pd.DataFrame(self.parameters, columns=self.parameter_names)
        if self.rate_matrix.ndim == 2:
            ratio_column = "real_ratio" if self.model_name in ("oracle", "oracle_real") else "ratio"
            terminal_rates = self.terminal_rates.copy()
            efficiency = self.efficiency.copy()
            terminal_rates[self.invalid_episodes] = np.nan
            efficiency[self.invalid_episodes] = np.nan
            frame[ratio_column] = terminal_rates / 100.0
            frame["step"] = self.episode_steps
            frame["efficiency"] = efficiency
            frame["invalid_episode"] = self.invalid_episodes
            for name, values in self.extras.items():
                frame[name] = values
            return frame

        for index, condition in enumerate(self.condition_names):
            prefix = "real" if condition == "real" else condition
            terminal_rates = self.terminal_rates[index].copy()
            efficiency = self.efficiency[index].copy()
            invalid = self.invalid_episodes[index]
            terminal_rates[invalid] = np.nan
            efficiency[invalid] = np.nan
            frame[f"{prefix}_ratio"] = terminal_rates / 100.0
            frame[f"{prefix}_step"] = self.episode_steps[index]
            frame[f"{prefix}_efficiency"] = efficiency
            frame[f"{prefix}_invalid_episode"] = invalid
        for name, values in self.extras.items():
            frame[name] = values
        return frame


def load_result(path: Path) -> ResultData:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing sensitivity result NPZ: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = {
            "schema_version", "model_name", "parameter_names", "parameters",
            "rate_matrix", "lengths", "terminal_rates", "episode_steps", "efficiency",
            "invalid_episodes",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                f"{path} is not an extended sensitivity-result NPZ; missing {sorted(missing)}. "
                "Rerun collect_data.py with the unified NPZ writer."
            )
        version = int(data["schema_version"])
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported NPZ schema version {version}: {path}")
        parameter_names = tuple(str(value) for value in data["parameter_names"].tolist())
        parameters = data["parameters"].astype(np.float64)
        if parameters.ndim != 2 or parameters.shape[1] != len(parameter_names):
            raise ValueError(f"parameter shape/name mismatch in {path}")
        condition_names = tuple(
            str(value) for value in data["condition_names"].tolist()
        ) if "condition_names" in data else ()
        extras = {
            key.removeprefix("extra__"): data[key].copy()
            for key in data.files if key.startswith("extra__")
        }
        result = ResultData(
            path=path,
            model_name=str(data["model_name"]),
            parameter_names=parameter_names,
            parameters=parameters,
            rate_matrix=data["rate_matrix"].astype(np.float64),
            lengths=data["lengths"].astype(np.int64),
            terminal_rates=data["terminal_rates"].astype(np.float64),
            episode_steps=data["episode_steps"].astype(np.int64),
            efficiency=data["efficiency"].astype(np.float64),
            invalid_episodes=data["invalid_episodes"].astype(bool),
            condition_names=condition_names,
            extras=extras,
        )

    n = result.parameters.shape[0]
    if result.parameter_names != PARAMETER_NAMES:
        raise ValueError(
            f"parameter_names must be {PARAMETER_NAMES}, got {result.parameter_names}: {path}"
        )
    if result.rate_matrix.ndim == 2:
        expected = (n,)
        if (
            result.lengths.shape != expected
            or result.terminal_rates.shape != expected
            or result.episode_steps.shape != expected
            or result.efficiency.shape != expected
            or result.invalid_episodes.shape != expected
        ):
            raise ValueError(f"single-result row mismatch in {path}")
    elif result.rate_matrix.ndim == 3:
        expected = (len(result.condition_names), n)
        if not result.condition_names:
            raise ValueError(f"multi-condition result has no condition_names: {path}")
        if (
            result.rate_matrix.shape[:2] != expected
            or result.lengths.shape != expected
            or result.terminal_rates.shape != expected
            or result.episode_steps.shape != expected
            or result.efficiency.shape != expected
            or result.invalid_episodes.shape != expected
        ):
            raise ValueError(f"condition-result shape mismatch in {path}")
    else:
        raise ValueError(f"rate_matrix must be 2D or 3D in {path}")

    if np.any(result.lengths < 1) or np.any(result.lengths > result.rate_matrix.shape[-1]):
        raise ValueError(f"invalid trajectory lengths in {path}")
    if np.any(result.lengths != result.episode_steps + 1):
        raise ValueError(f"trajectory lengths must equal episode_steps + 1 in {path}")

    if result.rate_matrix.ndim == 2:
        terminal_from_curves = result.rate_matrix[
            np.arange(n), result.lengths - 1
        ]
    else:
        condition_indices = np.arange(len(result.condition_names))[:, None]
        sample_indices = np.arange(n)[None, :]
        terminal_from_curves = result.rate_matrix[
            condition_indices, sample_indices, result.lengths - 1
        ]
    if not np.allclose(
        terminal_from_curves,
        result.terminal_rates,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    ):
        raise ValueError(f"terminal_rates do not match trajectory endpoints in {path}")
    return result


def load_result_frame(path: Path) -> pd.DataFrame:
    return load_result(path).to_frame()
