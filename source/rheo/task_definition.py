from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Tuple

from rheo.runtime_context import TaskContext


@dataclass(frozen=True)
class TaskDefinition:
    """Immutable task metadata consumed by the shared environment runtime."""

    name: str
    env_id: str = ""
    default_target_file: Optional[str] = None
    friction_static_index: int = 0
    target_static_index: int = 0
    wall_parameter_kind: str = "friction"
    supports_material_override: bool = False
    internal_target_observation: bool = False
    shared_behaviors: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must not be blank")
        if self.friction_static_index < 0 or self.target_static_index < 0:
            raise ValueError("static indices must be non-negative")
        if self.wall_parameter_kind not in {"friction", "slip_length"}:
            raise ValueError("wall_parameter_kind must be 'friction' or 'slip_length'")
        object.__setattr__(
            self,
            "shared_behaviors",
            MappingProxyType({key: tuple(value) for key, value in self.shared_behaviors.items()}),
        )

    def create_context(
        self,
        cfg: Any,
        num_envs: int,
        device: Any = "cpu",
        services: Optional[Mapping[str, Any]] = None,
    ) -> TaskContext:
        return TaskContext(cfg=cfg, num_envs=num_envs, device=device, services=services or {})

    def reset(self, context: TaskContext, env_ids: Optional[Iterable[int]] = None) -> None:
        context.runtime.reset(env_ids)
