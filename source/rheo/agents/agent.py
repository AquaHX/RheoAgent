from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
import torch
from rheo.effectors import *
from rheo.utils.misc import *

@ti.data_oriented
class Agent:
    """Agent with GPU batch parallelism support (inference-only mode).
    
    Each effector has shape (num_envs,) for state fields.
    Actions can be:
    - (action_dim,) - broadcast to all envs
    - (num_envs, action_dim) - per-env actions
    """
    def __init__(
        self,
        num_envs,
        collide_type='particle',
        kinematic_boundary_enabled=False,
        kinematic_boundary_geometry="analytic_frustum",
        kinematic_boundary_friction_model="coulomb",
        kinematic_boundary_slip_length=0.0,
        kinematic_boundary_subgrid_diffusion_coefficient=0.1,
        kinematic_boundary_contact_distance=0.0,
        kinematic_boundary_interior_offset=0.0,
        kinematic_boundary_weak_form_wall_force=False,
    ):
        self.num_envs = num_envs
        self.collide_type = collide_type
        assert self.collide_type in ['none', 'particle', 'grid', 'both']
        self.kinematic_boundary_enabled = kinematic_boundary_enabled
        self.kinematic_boundary_geometry = kinematic_boundary_geometry
        self.kinematic_boundary_friction_model = kinematic_boundary_friction_model
        self.kinematic_boundary_slip_length = kinematic_boundary_slip_length
        self.kinematic_boundary_subgrid_diffusion_coefficient = kinematic_boundary_subgrid_diffusion_coefficient
        self.kinematic_boundary_contact_distance = kinematic_boundary_contact_distance
        self.kinematic_boundary_interior_offset = kinematic_boundary_interior_offset
        self.kinematic_boundary_weak_form_wall_force = bool(kinematic_boundary_weak_form_wall_force)

        self.effectors = []
        self.action_dims = [0]

    def add_effector(self, type, params, mesh_cfg, boundary_cfg):
        effector = eval(type)(
            num_envs=self.num_envs,
            **params,
        )
        if mesh_cfg is not None:
            effector.setup_mesh(**mesh_cfg)
        effector.setup_boundary(**boundary_cfg)

        self.effectors.append(effector)
        self.action_dims.append(self.action_dims[-1] + effector.action_dim)

    def build(self, sim):
        self.n_effectors = len(self.effectors)
        self.sim = sim

        for effector in self.effectors:
            effector.dt = sim.dt
            effector.sim = sim  # 传递 simulator 引用，用于 agent-static 碰撞检测
            effector.build()

    @property
    def action_dim(self):
        return self.action_dims[-1]

    @property
    def state_dim(self):
        return sum([i.state_dim for i in self.effectors])

    def move(self, action, env_ids=None):
        """Move all effectors with given action.
        
        Args:
            action: torch.Tensor or np.ndarray, shape (action_dim,) or (num_envs, action_dim)
                   Action should already be scaled (e.g., divided by n_substeps)
            env_ids: None (all envs), int (single env), or array/tensor (selected envs)
        """
        is_tensor = isinstance(action, torch.Tensor)
        ndim = action.dim() if is_tensor else action.ndim
        
        env_ids_arr = resolve_env_ids(env_ids, self.num_envs, keep_cuda=False)
        n_envs = len(env_ids_arr)
        
        if ndim == 1:
            # Broadcast to all envs: (action_dim,) -> (n_envs, action_dim)
            assert action.shape[-1] == self.action_dims[-1], 'Action length does not match agent specifications.'
            if is_tensor:
                action = action.unsqueeze(0).expand(n_envs, -1)
            else:
                action = np.broadcast_to(action, (n_envs, action.shape[0]))
        
        for i in range(self.n_effectors):
            effector_action = action[:, self.action_dims[i]:self.action_dims[i+1]]
            self.effectors[i].move(effector_action, env_ids)

    def get_state(self, env_ids=None, device='cuda'):
        """Get agent state.
        
        Args:
            env_ids: None (all envs), int (single env), or tensor (selected envs)
            device: torch device
            
        Returns:
            List of tensors, one per effector
        """
        out = []
        for i in range(self.n_effectors):
            out.append(self.effectors[i].get_state(env_ids, device))
        return out

    def set_state(self, state, env_ids=None):
        """Set agent state.
        
        Args:
            state: List of states for each effector
            env_ids: None (broadcast or all), int (single env), or tensor (selected)
        """
        for i in range(self.n_effectors):
            self.effectors[i].set_state(state[i], env_ids=env_ids)

    @ti.func
    def collide(self, env_id, pos_world, mat_v):
        """Collision for a specific environment."""
        for i in ti.static(range(self.n_effectors)):
            mat_v = self.effectors[i].collide(env_id, pos_world, mat_v)
        return mat_v

    def get_ckpt(self, env_ids=None, device='cuda'):
        """Get checkpoint for specified environments.
        
        Args:
            env_ids: None (all), int (single), or array (selected)
            device: Target device for output tensors
            
        Returns:
            List of checkpoint dicts for each effector
        """
        out = []
        for effector in self.effectors:
            out.append(effector.get_ckpt(env_ids=env_ids, device=device))
        return out

    def set_ckpt(self, ckpt, env_ids=None):
        """Set checkpoint for specified environments.
        
        Args:
            ckpt: List of checkpoint dicts for each effector
            env_ids: None (all), int (single), or array (selected)
        """
        for effector, ckpt_effector in zip(self.effectors, ckpt):
            effector.set_ckpt(ckpt=ckpt_effector, env_ids=env_ids)
