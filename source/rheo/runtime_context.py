from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional


@dataclass
class TaskRuntimeState:
    """Mutable task state split into shared and per-environment scopes."""

    num_envs: int
    shared: Dict[str, Any] = field(default_factory=dict)
    _per_env: List[Dict[str, Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        self._per_env = [{} for _ in range(self.num_envs)]

    def for_env(self, env_id: int) -> Dict[str, Any]:
        if not 0 <= env_id < self.num_envs:
            raise IndexError(f"environment id {env_id} is out of range")
        return self._per_env[env_id]

    def reset(self, env_ids: Optional[Iterable[int]] = None) -> None:
        if env_ids is None:
            self.shared.clear()
            env_ids = range(self.num_envs)

        for env_id in env_ids:
            self.for_env(env_id).clear()


@dataclass
class TaskContext:
    """Runtime dependencies and task-owned state for a vectorized environment."""

    cfg: Any
    num_envs: int
    device: Any = "cpu"
    services: Mapping[str, Any] = field(default_factory=dict)
    runtime: TaskRuntimeState = field(init=False)

    def __post_init__(self) -> None:
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.services = dict(self.services)
        self.runtime = TaskRuntimeState(self.num_envs)

    @property
    def state(self) -> Dict[str, Any]:
        """Shared task state retained as the simplest migration seam."""
        return self.runtime.shared
