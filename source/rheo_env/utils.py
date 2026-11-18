# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RheoEnv 统一配置加载工具

遵循 Gym 设计准则：环境配置定义在环境包内，训练脚本通过 registry 获取配置。

Usage:
    from rheo_env.utils import get_env_cfgs
    
    env_cfg_cls, agent_cfg_cls, model_cls = get_env_cfgs("Pouring-v0")
    env_cfg = env_cfg_cls()
    agent_cfg = agent_cfg_cls(seed=42)
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Tuple, Type

import gymnasium as gym

if TYPE_CHECKING:
    pass


@dataclass
class EnvCfgInfo:
    """环境配置信息
    
    Attributes:
        env_cfg_cls: 环境配置类
        agent_cfg_cls: Agent 配置类
        model_cls: 模型类（延迟加载，首次访问时才导入）
        internal_name: 内部名称
        gym_id: Gym 环境 ID
    """
    env_cfg_cls: Type[Any]
    agent_cfg_cls: Type[Any]
    _model_cls_getter: Any  # Callable that returns the model class
    internal_name: str
    gym_id: str
    wall_parameter_kind: str
    supports_material_override: bool
    internal_target_observation: bool
    
    @property
    def model_cls(self) -> Type[Any]:
        """获取模型类（延迟加载）"""
        if callable(self._model_cls_getter):
            return self._model_cls_getter()
        return self._model_cls_getter


# 环境名称映射表（支持别名）
ENV_NAME_ALIASES = {
    "Pouring-v0": "Pouring-v0",
    "pouring": "Pouring-v0",
    "Gathering-v0": "Gathering-v0",
    "Gather-v0": "Gathering-v0",
    "gather": "Gathering-v0",
    "TableMaterials-v0": "TableMaterials-v0",
    "tablematerials": "TableMaterials-v0",
    "SweepOff-v0": "SweepOff-v0",
    "sweepoff": "SweepOff-v0",
    "sweep_off": "SweepOff-v0",
    "Transport-v0": "Transport-v0",
    "transport": "Transport-v0",
    "Transport2D-v0": "Transport2D-v0",
    "transport2d": "Transport2D-v0",
    "transport_2d": "Transport2D-v0",
}


def normalize_env_id(env_id: str) -> str:
    """标准化环境 ID
    
    Args:
        env_id: 环境名称（支持别名如 "gather", "Gather-v0", "Gathering-v0"）
    
    Returns:
        标准化的 Gym 环境 ID
    
    Raises:
        ValueError: 未知环境名称
    """
    env_id_lower = env_id.lower() if env_id.lower() in ENV_NAME_ALIASES else env_id
    if env_id_lower not in ENV_NAME_ALIASES and env_id not in ENV_NAME_ALIASES:
        available = sorted(set(ENV_NAME_ALIASES.values()))
        raise ValueError(f"Unknown environment: {env_id}. Available: {available}")
    return ENV_NAME_ALIASES.get(env_id_lower, ENV_NAME_ALIASES.get(env_id))


def get_internal_name(gym_id: str) -> str:
    """从 Gym ID 获取内部名称
    
    Args:
        gym_id: Gym 环境 ID (如 "Pouring-v0")
    
    Returns:
        内部名称 (如 "pouring")
    """
    mapping = {
        "Pouring-v0": "pouring",
        "Gathering-v0": "gather",
        "TableMaterials-v0": "tablematerials",
        "SweepOff-v0": "sweepoff",
        "Transport-v0": "transport",
        "Transport2D-v0": "transport2d",
    }
    return mapping.get(gym_id, gym_id.split("-")[0].lower())


def _load_class_from_entry_point(entry_point: str) -> Type[Any]:
    """从 entry point 字符串加载类
    
    Args:
        entry_point: 格式 "module.path:ClassName"
    
    Returns:
        加载的类
    """
    module_path, class_name = entry_point.rsplit(":", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def get_env_cfgs(env_id: str) -> EnvCfgInfo:
    """从 Gym registry 获取环境配置类
    
    这是统一的配置获取接口，训练脚本应使用此函数而非硬编码导入。
    
    Args:
        env_id: 环境名称（支持别名）
    
    Returns:
        EnvCfgInfo 包含:
            - env_cfg_cls: 环境配置类 (如 PouringEnvCfg)
            - agent_cfg_cls: Agent 配置类 (如 PouringPPORunnerCfg)
            - model_cls: 模型类 (如 VisualActorCritic)
            - internal_name: 内部名称 (如 "pouring")
            - gym_id: Gym 环境 ID (如 "Pouring-v0")
    
    Example:
        >>> info = get_env_cfgs("Pouring-v0")
        >>> env_cfg = info.env_cfg_cls()
        >>> agent_cfg = info.agent_cfg_cls(seed=42, max_iterations=5000)
    """
    # 标准化环境 ID
    gym_id = normalize_env_id(env_id)
    internal_name = get_internal_name(gym_id)
    from rheo_env.task_definitions import get_task_definition

    try:
        task_definition = get_task_definition(internal_name)
    except KeyError:
        task_definition = None
    
    # 确保环境已注册（触发 rheo_env 导入）
    import rheo_env  # noqa: F401
    
    # 从 Gym registry 获取环境 spec
    spec = gym.spec(gym_id)
    if spec is None:
        raise ValueError(f"Environment {gym_id} not registered")
    
    kwargs = spec.kwargs or {}
    
    # 加载 env_cfg_cls
    env_cfg_entry = kwargs.get("env_cfg_entry_point")
    if not env_cfg_entry:
        raise ValueError(f"Environment {gym_id} missing 'env_cfg_entry_point' in kwargs")
    env_cfg_cls = _load_class_from_entry_point(env_cfg_entry)
    
    # 加载 agent_cfg_cls (rsl_rl PPO config)
    agent_cfg_entry = kwargs.get("rsl_rl_cfg_entry_point")
    if not agent_cfg_entry:
        raise ValueError(f"Environment {gym_id} missing 'rsl_rl_cfg_entry_point' in kwargs")
    agent_cfg_cls = _load_class_from_entry_point(agent_cfg_entry)
    
    # 创建 model_cls 的延迟加载器
    model_cls_entry = kwargs.get("model_cls_entry_point")
    env_module = spec.entry_point.rsplit(":", 1)[0].rsplit(".", 1)[0]
    
    _cached_model_cls = [None]  # Use list to allow mutation in closure
    
    def _get_model_cls():
        if _cached_model_cls[0] is not None:
            return _cached_model_cls[0]
        
        if model_cls_entry:
            cls = _load_class_from_entry_point(model_cls_entry)
        else:
            try:
                models_module = importlib.import_module(f"{env_module}.models")
                cls = getattr(models_module, "VisualActorCritic")
            except (ImportError, AttributeError):
                from rheo_env.pouring.models import VisualActorCritic
                cls = VisualActorCritic
        
        _cached_model_cls[0] = cls
        return cls
    
    return EnvCfgInfo(
        env_cfg_cls=env_cfg_cls,
        agent_cfg_cls=agent_cfg_cls,
        _model_cls_getter=_get_model_cls,
        internal_name=internal_name,
        gym_id=gym_id,
        wall_parameter_kind=(
            task_definition.wall_parameter_kind if task_definition else "friction"
        ),
        supports_material_override=(
            task_definition.supports_material_override if task_definition else False
        ),
        internal_target_observation=(
            task_definition.internal_target_observation if task_definition else False
        ),
    )


def get_env_cfg(env_id: str, **overrides) -> Any:
    """获取环境配置实例
    
    Args:
        env_id: 环境名称
        **overrides: 覆盖配置的参数
    
    Returns:
        环境配置实例
    """
    info = get_env_cfgs(env_id)
    cfg = info.env_cfg_cls()
    for key, value in overrides.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def get_agent_cfg(env_id: str, **overrides) -> Any:
    """获取 Agent 配置实例
    
    Args:
        env_id: 环境名称
        **overrides: 覆盖配置的参数
    
    Returns:
        Agent 配置实例
    """
    info = get_env_cfgs(env_id)
    return info.agent_cfg_cls(**overrides)
