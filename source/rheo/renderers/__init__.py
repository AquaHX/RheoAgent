# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""渲染器模块。

The Blender backend is deliberately lazy-loaded because Blender's ``bpy``
module only exists inside a Blender process.
"""

from rheo.utils.misc import is_headless

# GL 渲染器
GLRenderer = None
_BLENDER_OFFLINE_RENDERER = None

def get_gl_renderer():
    """获取 GL 渲染器类"""
    global GLRenderer
    if GLRenderer is None:
        if is_headless():
            raise ImportError("GLRenderer is not available in headless mode.")
        try:
            from .gl_renderer import GLRenderer as _GLRenderer
            GLRenderer = _GLRenderer
        except ImportError as e:
            raise ImportError(
                f"GLRenderer is not available. Please compile flex_renderer first. Error: {e}"
            )
    return GLRenderer


def get_blender_renderer():
    """Return the offline Blender backend without importing ``bpy``."""
    global _BLENDER_OFFLINE_RENDERER
    if _BLENDER_OFFLINE_RENDERER is None:
        from .blender_offline_renderer import BlenderOfflineRenderer as _BlenderOfflineRenderer

        _BLENDER_OFFLINE_RENDERER = _BlenderOfflineRenderer
    return _BLENDER_OFFLINE_RENDERER

def __getattr__(name):
    """延迟加载渲染器类"""
    if name == 'GLRenderer':
        return get_gl_renderer()
    if name == 'BlenderOfflineRenderer':
        return get_blender_renderer()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ['GLRenderer', 'get_gl_renderer', 'BlenderOfflineRenderer', 'get_blender_renderer']
