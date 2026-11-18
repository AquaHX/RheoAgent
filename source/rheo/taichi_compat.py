# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Taichi 兼容层
支持使用 gstaichi 作为 taichi 的替代品
"""

import sys

# 尝试导入 gstaichi，如果失败则回退到 taichi
try:
    import gstaichi as ti
    print(f"[RheoAgent] 使用 GsTaichi {ti.__version__}")
    USING_GSTAICHI = True
except ImportError:
    try:
        import taichi as ti
        print(f"[RheoAgent] 使用 Taichi {ti.__version__}")
        USING_GSTAICHI = False
    except ImportError:
        raise ImportError(
            "未找到 taichi 或 gstaichi！\n"
            "请安装其中之一：\n"
            "  pip install taichi  # 标准版本\n"
            "  pip install gstaichi  # GaussianSplat 增强版本"
        )

# 导出 ti，使其他模块可以通过 from rheo.taichi_compat import ti 使用
__all__ = ['ti', 'USING_GSTAICHI']




