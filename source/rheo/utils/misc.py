import os
import torch
import socket
import random
import colorsys
import numpy as np
from rheo.taichi_compat import ti  # 使用兼容层
from rheo.macros import *

def get_src_dir():
    """Get the source directory of rheo package."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def get_asset_dir():
    """Get the asset directory (rheo_asset)."""
    src_dir = get_src_dir()
    return os.path.join(os.path.dirname(src_dir), 'rheo_asset')

def get_tgt_path(file):
    """Get path to target file in assets."""
    return os.path.join(get_asset_dir(), 'targets', file)

def get_mesh_path(file):
    """Get path to mesh file in assets."""
    return os.path.join(get_asset_dir(), 'meshes', file)

def eval_str(x):
    if type(x) is str:
        return eval(x)
    else:
        return x

def is_on_server():
    hostname = socket.gethostname()
    if 'matrix' in hostname:
        return True
    else:
        return False

# Headless mode state management
_HEADLESS_MODE = None  # None = not set, True/False = explicit

def set_headless_mode(headless: bool):
    """Set headless mode explicitly."""
    global _HEADLESS_MODE
    _HEADLESS_MODE = headless

def is_headless():
    """Returns True if running in headless mode.
    
    Priority: explicit --headless flag > auto-detection (is_on_server)
    """
    if _HEADLESS_MODE is not None:
        return _HEADLESS_MODE
    # Fallback: auto-detect server environment
    return is_on_server()

def should_render():
    """Returns True if rendering should be performed."""
    return not is_headless()

def alpha_to_transparency(color):
    return np.array([color[0], color[1], color[2], 1.0 - color[3]])

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def random_color(h_low=0.0, h_high=1.0, s=1.0, v=1.0, alpha=1.0):
    color = np.array([0.0, 0.0, 0.0, alpha])
    h_range = h_high - h_low
    color[:3] = colorsys.hsv_to_rgb(np.random.rand()*h_range+h_low, s, v)
    return color


def resolve_env_ids(env_ids, num_envs: int, keep_cuda: bool = True):
    """Resolve env_ids to array compatible with Taichi kernel.
    
    This is a unified utility function for resolving environment IDs across
    different components (simulator, effector, mesh, etc.).
    
    Args:
        env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        num_envs: Total number of environments
        keep_cuda: If True, CUDA tensors are kept on GPU (for Taichi kernels that 
                   accept torch tensors directly). If False, always convert to numpy.
    
    Returns:
        numpy.ndarray (int32) or torch.Tensor (int32) if keep_cuda=True and input is tensor
    """
    if env_ids is None:
        return np.arange(num_envs, dtype=np.int32)
    elif isinstance(env_ids, int):
        return np.array([env_ids], dtype=np.int32)
    elif isinstance(env_ids, torch.Tensor):
        if keep_cuda:
            return env_ids.to(dtype=torch.int32)  # Keep on same device (CUDA/CPU)
        else:
            return env_ids.cpu().numpy().astype(np.int32)
    else:
        return np.asarray(env_ids, dtype=np.int32)
