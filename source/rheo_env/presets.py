"""Small user-facing presets for common environment customization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class TaskPreset:
    """High-leverage user configuration compiled into a full task config."""

    num_envs: int = 1
    seed: int = 0
    material: Optional[str] = None
    sampling_method: str = "fixed"
    max_episode_length: Optional[int] = None
    decimation: Optional[int] = None
    gravity: Optional[Tuple[float, float, float]] = None
    render: bool = False

    task_name: str = ""

    def build(self) -> Any:
        cfg = self._config_class()()
        cfg.num_envs = self.num_envs
        cfg.seed = self.seed
        cfg.domain_randomization.sampling_method = self.sampling_method
        if self.max_episode_length is not None:
            cfg.max_episode_length = self.max_episode_length
        if self.decimation is not None:
            cfg.decimation = self.decimation
        if self.gravity is not None:
            cfg.gravity = self.gravity
        if self.material is not None and cfg.scene.bodies:
            cfg.scene.bodies[0].material = self.material
            cfg.bodies = cfg.scene.bodies
        return cfg

    def with_overrides(self, **changes: Any) -> "TaskPreset":
        return replace(self, **changes)

    def _config_class(self):
        raise NotImplementedError



@dataclass(frozen=True)
class PouringPreset(TaskPreset):
    task_name: str = "pouring"

    def _config_class(self):
        from rheo_env.pouring.pouring_env_cfg import PouringEnvCfg
        return PouringEnvCfg


@dataclass(frozen=True)
class TransportPreset(TaskPreset):
    task_name: str = "transport"

    def _config_class(self):
        from rheo_env.transport.transport_env_cfg import TransportEnvCfg
        return TransportEnvCfg




__all__ = [
    "PouringPreset",
    "TaskPreset",
    "TransportPreset",
]
