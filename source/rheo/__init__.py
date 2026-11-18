# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RheoAgent - 流体仿真核心引擎 (Fluid Simulation Core Engine)

基于 Taichi 的 MPM (Material Point Method) 流体仿真引擎 (推理模式)。

使用方式:
    from rheo import init_taichi
    init_taichi(num_envs=1)
    
    from rheo import TaichiEnv
    env = TaichiEnv(...)
"""

# 只导出 init_taichi，其他组件需要在 init_taichi() 之后导入
def init_taichi(num_envs=1, device_memory_GB=None, kernel_profiler=False):
    """初始化 Taichi 环境 (推理模式)
    
    必须在使用任何其他 rheo 组件之前调用。
    
    Args:
        num_envs: 并行环境数量
        device_memory_GB: GPU 显存分配 (GB)
        kernel_profiler: 是否启用 Taichi kernel profiler
    """
    # 自动设置 CUDA_HOME 以支持 KeOps CUDA 加速
    _setup_cuda_env()
    
    from .taichi_env import init_taichi as _init_taichi
    _init_taichi(
        num_envs=num_envs,
        device_memory_GB=device_memory_GB,
        kernel_profiler=kernel_profiler,
    )


def _setup_cuda_env():
    """自动设置 CUDA 环境变量以支持 KeOps"""
    import os
    
    # 如果已设置 CUDA_HOME，跳过
    if os.environ.get('CUDA_HOME'):
        return
    
    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    if not conda_prefix:
        return
    
    # conda 环境中的 CUDA 头文件位置
    cuda_include = os.path.join(conda_prefix, 'targets', 'x86_64-linux', 'include')
    cuda_h = os.path.join(cuda_include, 'cuda.h')
    
    if os.path.exists(cuda_h):
        cuda_home = os.path.join(conda_prefix, 'targets', 'x86_64-linux')
        os.environ['CUDA_HOME'] = cuda_home
        
        # 确保库路径也在 LD_LIBRARY_PATH 中
        ld_path = os.environ.get('LD_LIBRARY_PATH', '')
        conda_lib = os.path.join(conda_prefix, 'lib')
        if conda_lib not in ld_path:
            os.environ['LD_LIBRARY_PATH'] = f"{conda_lib}:{ld_path}"


def __getattr__(name):
    """延迟导入 - 只有在访问时才导入 Taichi 相关组件"""
    if name == "TaichiEnv":
        from .taichi_env import TaichiEnv
        return TaichiEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "init_taichi",
    "TaichiEnv",
    "sensors",
]
