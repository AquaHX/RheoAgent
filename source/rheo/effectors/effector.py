import torch
from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
from rheo.utils.geom import qmul, w2quat
from rheo.utils.config import make_cls_config
from rheo.utils.misc import *
from rheo.boundaries import create_boundary
from rheo.utils.geom import xyzw_to_wxyz
from scipy.spatial.transform import Rotation

@ti.data_oriented
class Effector:
    """Effector base class with GPU batch parallelism support (inference-only mode).
    
    All state fields have shape (num_envs,) to support vectorized environments.
    No time dimension - single buffer for inference mode.
    """
    state_dim = 7
    
    def __init__(
        self,
        num_envs,
        dim=3,
        action_dim=3,
        action_scale_v=(1.0, 1.0, 1.0),
        init_pos=(0.5, 0.5, 0.5),
        init_euler=(0.0, 0.0, 0.0),
        **kwargs,  # Accept and ignore deprecated args
    ):
        self.num_envs = num_envs
        self.dim = dim
        
        # 时间步长 (必须由 simulator 通过 agent.build() 同步设置)
        self.dt = None
        
        # State fields: shape (num_envs,) - no time dimension
        self.pos = ti.Vector.field(3, DTYPE_TI, shape=(self.num_envs,))
        self.quat = ti.Vector.field(4, DTYPE_TI, shape=(self.num_envs,))
        self.v = ti.Vector.field(3, DTYPE_TI, shape=(self.num_envs,))
        self.w = ti.Vector.field(3, DTYPE_TI, shape=(self.num_envs,))

        self.action_dim = action_dim
        self.init_pos = np.array(eval_str(init_pos))
        self.init_rot = xyzw_to_wxyz(Rotation.from_euler('zyx', eval_str(init_euler)[::-1], degrees=True).as_quat())

        if self.action_dim > 0:
            # Action buffer for position-based actions only
            self.action_buffer_p = ti.Vector.field(
                self.action_dim, DTYPE_TI, 
                shape=(num_envs,)
            )
            self.action_scale = ti.Vector.field(self.action_dim, DTYPE_TI, shape=())
            self.action_scale_p = ti.Vector.field(self.action_dim, DTYPE_TI, shape=())
            
            self.action_scale[None] = eval_str(action_scale_v)
            self.action_scale_p[None] = [1.0] * self.action_dim

        # For rendering: shape (num_envs,)
        self.latest_pos = ti.Vector.field(3, dtype=ti.f32, shape=(num_envs,))

    def setup_boundary(self, **kwargs):
        self.boundary = create_boundary(**kwargs)

    @ti.kernel
    def _get_ckpt_kernel(self, env_ids: ti.types.ndarray(), pos_np: ti.types.ndarray(), 
                         quat_np: ti.types.ndarray(), v_np: ti.types.ndarray(), 
                         w_np: ti.types.ndarray()):
        """Unified kernel for getting checkpoint."""
        for k in range(env_ids.shape[0]):
            env_id = env_ids[k]
            for i in ti.static(range(3)):
                pos_np[k, i] = self.pos[env_id][i]
                v_np[k, i] = self.v[env_id][i]
                w_np[k, i] = self.w[env_id][i]
            for i in ti.static(range(4)):
                quat_np[k, i] = self.quat[env_id][i]

    @ti.kernel
    def _set_ckpt_kernel(self, env_ids: ti.types.ndarray(), pos_np: ti.types.ndarray(), 
                         quat_np: ti.types.ndarray(), v_np: ti.types.ndarray(), 
                         w_np: ti.types.ndarray()):
        """Unified kernel for setting checkpoint."""
        for k in range(env_ids.shape[0]):
            env_id = env_ids[k]
            for i in ti.static(range(3)):
                self.pos[env_id][i] = pos_np[k, i]
                self.v[env_id][i] = v_np[k, i]
                self.w[env_id][i] = w_np[k, i]
            for i in ti.static(range(4)):
                self.quat[env_id][i] = quat_np[k, i]

    def get_ckpt(self, env_ids=None, device='cuda'):
        """Get checkpoint for specified environments.
        
        Args:
            env_ids: None (all), int (single), or array (selected)
            device: Target device for output tensors
            
        Returns:
            dict with 'pos', 'quat', 'v', 'w' as torch.Tensor
        """
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids_arr)
        
        pos = torch.zeros((n_envs, 3), dtype=DTYPE_TC, device=device)
        quat = torch.zeros((n_envs, 4), dtype=DTYPE_TC, device=device)
        v = torch.zeros((n_envs, 3), dtype=DTYPE_TC, device=device)
        w = torch.zeros((n_envs, 3), dtype=DTYPE_TC, device=device)
        
        self._get_ckpt_kernel(env_ids_arr, pos, quat, v, w)
        
        return {'pos': pos, 'quat': quat, 'v': v, 'w': w}

    def set_ckpt(self, ckpt, env_ids=None):
        """Set checkpoint for specified environments.
        
        Args:
            ckpt: Checkpoint dict with 'pos', 'quat', 'v', 'w' as torch.Tensor
            env_ids: None (all), int (single), or array (selected)
        """
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        self._set_ckpt_kernel(env_ids_arr, ckpt['pos'], ckpt['quat'], ckpt['v'], ckpt['w'])

    @ti.func
    def act(self):
        raise NotImplementedError

    def move(self, action, env_ids=None):
        """Move specified environments with given action.
        
        Args:
            action: torch.Tensor or np.ndarray, shape (n_envs, action_dim)
                   Action should already be scaled (e.g., divided by n_substeps)
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        
        if self.action_dim > 0:
            self._set_velocity_from_action_kernel(env_ids_arr, action)
        
        self._move_kernel(env_ids_arr)
        self._update_latest_pos_kernel(env_ids_arr)

    @ti.kernel
    def _move_kernel(self, env_ids: ti.types.ndarray()):
        """Move specified environments (kernel implementation)."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            x_candidate = self.pos[env_id] + self.v[env_id] * self.dt
            v_current = self.v[env_id]
            x_new, v_new = self.boundary.impose_x_v(x_candidate, v_current)
            self.pos[env_id] = x_new
            self.v[env_id] = v_new
            self.quat[env_id] = qmul(w2quat(self.w[env_id] * self.dt, DTYPE_TI), self.quat[env_id])

    @ti.kernel
    def _update_latest_pos_kernel(self, env_ids: ti.types.ndarray()):
        """Update latest_pos for specified environments."""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            self.latest_pos[env_id] = ti.cast(self.pos[env_id], ti.f32)
    
    def update_latest_pos(self, env_ids=None):
        """Update latest_pos for specified environments.
        
        Args:
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        self._update_latest_pos_kernel(env_ids_arr)

    @ti.kernel
    def _get_latest_pos_kernel(self, out: ti.types.ndarray()):
        """Copy latest_pos to torch tensor"""
        for env_id in range(self.num_envs):
            for j in ti.static(range(3)):
                out[env_id, j] = self.latest_pos[env_id][j]
    
    def get_latest_pos(self, device: str = 'cuda') -> torch.Tensor:
        """Get all environments' latest position as torch tensor (num_envs, 3)"""
        out = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self._get_latest_pos_kernel(out)
        return out

    @ti.kernel
    def _get_state_kernel(self, env_ids: ti.types.ndarray(), out: ti.types.ndarray()):
        """Unified kernel to get state for selected environments: env_ids (n,), out (n, 7)"""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            for j in ti.static(range(3)):
                out[i, j] = self.pos[env_id][j]
            for j in ti.static(range(4)):
                out[i, j+3] = self.quat[env_id][j]

    @ti.kernel
    def _set_state_kernel(self, env_ids: ti.types.ndarray(), states: ti.types.ndarray()):
        """Unified kernel to set state for selected environments: env_ids (n,), states (n, 7)"""
        for i in range(env_ids.shape[0]):
            env_id = env_ids[i]
            for j in ti.static(range(3)):
                self.pos[env_id][j] = states[i, j]
            for j in ti.static(range(4)):
                self.quat[env_id][j] = states[i, j+3]

    def get_state(self, env_ids=None, device: str = 'cuda') -> torch.Tensor:
        """Get effector states (vectorized).
        
        Args:
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
            device: torch device
            
        Returns:
            (n, 7) tensor. If single env (int), returns (7,) for backward compatibility.
        """
        is_single = isinstance(env_ids, int)
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        out = torch.zeros((n, 7), dtype=DTYPE_TC, device=device)
        self._get_state_kernel(env_ids_arr, out)
        
        if is_single:
            return out[0]
        return out

    def set_state(self, states, env_ids=None):
        """Set effector states (vectorized).
        
        Args:
            states: State tensor(s)
                - (7,): broadcast to all specified envs
                - (n, 7): one state per specified env
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        if isinstance(states, np.ndarray):
            states = torch.from_numpy(states).to(dtype=DTYPE_TC, device='cuda')
        elif not isinstance(states, torch.Tensor):
            states = torch.tensor(states, dtype=DTYPE_TC, device='cuda')
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n = len(env_ids_arr)
        
        if states.dim() == 1:
            states = states.unsqueeze(0).expand(n, -1).contiguous()
        
        self._set_state_kernel(env_ids_arr, states)

    @property
    def init_state(self):
        return np.append(self.init_pos, self.init_rot)

    def build(self):
        """Initialize all environments with the same init state."""
        if self.dt is None:
            raise ValueError(
                "Effector.dt must be set before build(). "
                "If using Agent, this is done automatically in agent.build(sim). "
                "If using Effector directly, set effector.dt = sim.dt before calling build()."
            )
        self.set_state(self.init_state, env_ids=None)

    @ti.kernel
    def _set_velocity_from_action_kernel(self, env_ids: ti.types.ndarray(), 
                                          action: ti.types.ndarray()):
        """Set velocity directly from action. action shape: (n_envs, action_dim)
        
        Action should already be pre-scaled (e.g., divided by n_substeps).
        """
        for k in range(env_ids.shape[0]):
            env_id = env_ids[k]
            self._set_velocity_from_action(env_id, action, k)

    @ti.func
    def _set_velocity_from_action(
        self,
        env_id: ti.i32,
        action: ti.template(),
        action_row: ti.i32,
    ):
        for d in ti.static(range(3)):
            self.v[env_id][d] = 0.0
            self.w[env_id][d] = 0.0
        for d in ti.static(range(min(self.action_dim, 3))):
            self.v[env_id][d] = ti.cast(
                action[action_row, d] * self.action_scale[None][d], ti.f32
            )
        if ti.static(self.action_dim > 3):
            for d in ti.static(range(min(self.action_dim - 3, 3))):
                self.w[env_id][d] = ti.cast(
                    action[action_row, d + 3] * self.action_scale[None][d + 3],
                    ti.f32,
                )

    @ti.kernel
    def apply_action_p_kernel(self, env_id: ti.i32):
        self.pos[env_id] = self.boundary.impose_x(self.action_buffer_p[env_id][:3] * self.action_scale_p[None][:3])

    def apply_action_p(self, action_p, env_id=0):
        action_p = action_p.astype(DTYPE_NP)
        self.set_action_p_kernel(env_id, action_p)
        self.apply_action_p_kernel(env_id)

    @ti.kernel
    def set_action_p_kernel(self, env_id: ti.i32, action_p: ti.types.ndarray()):
        for j in ti.static(range(self.action_dim)):
            self.action_buffer_p[env_id][j] = action_p[j]
