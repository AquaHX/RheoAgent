"""Declarative metadata for the registered RheoAgent tasks."""

from types import MappingProxyType

from rheo.task_definition import TaskDefinition


GATHER_TASK = TaskDefinition(
    name="gather",
    env_id="Gathering-v0",
    default_target_file="gather_target.npz",
    supports_material_override=True,
)
POURING_TASK = TaskDefinition(
    name="pouring",
    env_id="Pouring-v0",
    default_target_file="",
    wall_parameter_kind="slip_length",
    supports_material_override=True,
    internal_target_observation=True,
)
TRANSPORT_TASK = TaskDefinition(
    name="transport",
    env_id="Transport-v0",
    default_target_file="",
    wall_parameter_kind="slip_length",
    supports_material_override=True,
    internal_target_observation=True,
)
TRANSPORT2D_TASK = TaskDefinition(
    name="transport2d",
    env_id="Transport2D-v0",
    default_target_file="",
    wall_parameter_kind="slip_length",
    supports_material_override=True,
    internal_target_observation=True,
)
SWEEPOFF_TASK = TaskDefinition(
    name="sweepoff",
    env_id="SweepOff-v0",
    default_target_file="sweepoff_target.npz",
    target_static_index=1,
    supports_material_override=True,
    shared_behaviors={
        "table_fluid": (
            "friction",
            "body_setup",
            "fluid_randomization",
            "evaluation_metrics",
        )
    },
)

TASK_DEFINITIONS = MappingProxyType({
    definition.name: definition
    for definition in (
        GATHER_TASK,
        POURING_TASK,
        TRANSPORT_TASK,
        TRANSPORT2D_TASK,
        SWEEPOFF_TASK,
    )
})
_TASK_ALIASES = MappingProxyType(
    {
        "gather": "gather",
        "gathering": "gather",
        "gathering-v0": "gather",
        "pouring": "pouring",
        "pouring-v0": "pouring",
        "transport": "transport",
        "transport-v0": "transport",
        "transport2d": "transport2d",
        "transport_2d": "transport2d",
        "transport2d-v0": "transport2d",
        "sweepoff": "sweepoff",
        "sweep-off": "sweepoff",
        "sweepoff-v0": "sweepoff",
    }
)


def get_task_definition(name_or_env_id: str) -> TaskDefinition:
    normalized = name_or_env_id.strip().lower()
    try:
        return TASK_DEFINITIONS[_TASK_ALIASES[normalized]]
    except KeyError as error:
        supported = ", ".join(TASK_DEFINITIONS)
        raise KeyError(f"unknown task {name_or_env_id!r}; supported tasks: {supported}") from error


__all__ = [
    "GATHER_TASK",
    "POURING_TASK",
    "TRANSPORT_TASK",
    "TRANSPORT2D_TASK",
    "SWEEPOFF_TASK",
    "TASK_DEFINITIONS",
    "TaskDefinition",
    "get_task_definition",
]
