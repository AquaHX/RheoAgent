import numpy as np
from rheo.taichi_compat import ti  # 使用兼容层
from yacs.config import CfgNode
from rheo.simulators import MPMSimulator
from rheo.agents import *
from rheo.meshes import Statics
from rheo.renderers import get_gl_renderer, get_blender_renderer
from rheo.bodies import Bodies
from rheo.macros import *
from rheo.utils.misc import *

# Global flag to track if Taichi has been initialized
_TAICHI_INITIALIZED = False

def init_taichi(num_envs=1, device_memory_GB=None, kernel_profiler=False):
    """
    Initialize Taichi with appropriate memory settings (inference-only mode).
    IMPORTANT: ti.init can only be called once, so this must be done before creating any fields.
    
    Args:
        num_envs: Number of parallel environments (affects memory allocation)
        device_memory_GB: Override default memory allocation (auto-calculated if None)
        kernel_profiler: Enable Taichi kernel timing collection for diagnostics
    """
    global _TAICHI_INITIALIZED
    if _TAICHI_INITIALIZED:
        return  # Already initialized
    
    if device_memory_GB is None:
        # Dynamic memory allocation based on num_envs (inference mode)
            device_memory_GB = min(8, 2 + num_envs * 0.2)
    
    # GL 渲染器不需要 Taichi 的 GGUI/Vulkan 功能
    # 禁用 offline_cache 避免 Vulkan 初始化问题
    ti.init(
        arch=ti.gpu,
        device_memory_GB=device_memory_GB,
        offline_cache=False,
        kernel_profiler=kernel_profiler,
    )
    
    _TAICHI_INITIALIZED = True
    print(f'===>  Taichi initialized: num_envs={num_envs}, device_memory_GB={device_memory_GB}')

# NOTE: Do NOT auto-initialize here - let scripts call init_taichi() explicitly
# This allows users to customize num_envs parameters

@ti.data_oriented
class TaichiEnv:
    '''
    TaichiEnv wraps all components in a simulation environment (inference-only mode).
    Supports GPU batch parallelism with num_envs parameter.
    '''    
    def __init__(
            self,
            dim=3,
            domain_min=(0.25, 0.0, 0.25),
            domain_max=(0.75, 0.5, 0.75),
            grid_cell_size=1.0 / 128,
            particle_density=1e6,
            max_episode_steps=100,
            gravity=(0.0, -10.0, 0.0),
            num_envs=1,
            simulator_step_time=2e-3,
            mpm_dt_safety_factor=1.0,
            mpm_max_viscosity=200.0,
            mpm_liquid_j_bounds=None,
            mpm_min_density=None,
            mpm_max_dynamic_viscosity=None,
            mpm_implicit_viscosity_enabled=False,
            mpm_implicit_viscosity_iterations=8,
            mpm_implicit_viscosity_theta=1.0,
            mpm_flip_pic_damping_rate=None,
            mpm_particle_redistribution_iterations=0,
        ):
        """
        Initialize TaichiEnv (inference-only mode).
        
        Args:
            num_envs: Number of parallel environments (default 1 for backward compatibility)
        """
        self.num_envs            = num_envs
        self.particle_density    = particle_density
        self.dim                 = dim
        self.max_episode_steps   = max_episode_steps
        self.t                   = 0

        # Per-env random seeds for sample diversity
        self.base_seed = 0
        self.env_seeds = [self.base_seed + env_id for env_id in range(num_envs)]

        # env components
        self.simulator = MPMSimulator(
            dim                 = self.dim,
            domain_min          = domain_min,
            domain_max          = domain_max,
            grid_cell_size      = grid_cell_size,
            max_episode_steps   = self.max_episode_steps,
            gravity             = gravity,
            num_envs            = num_envs,
            simulator_step_time = simulator_step_time,
            dt_safety_factor    = mpm_dt_safety_factor,
            max_viscosity       = mpm_max_viscosity,
            liquid_j_bounds     = mpm_liquid_j_bounds,
            min_density         = mpm_min_density,
            max_dynamic_viscosity = mpm_max_dynamic_viscosity,
            implicit_viscosity_enabled = mpm_implicit_viscosity_enabled,
            implicit_viscosity_iterations = mpm_implicit_viscosity_iterations,
            implicit_viscosity_theta = mpm_implicit_viscosity_theta,
            flip_pic_damping_rate = mpm_flip_pic_damping_rate,
            particle_redistribution_iterations = mpm_particle_redistribution_iterations,
        )
        self.agent           = None
        self.statics         = Statics(num_envs=num_envs)
        self.particle_bodies = Bodies(dim=self.dim, particle_density=self.particle_density)
        self.renderer        = None
        self.loss            = None
        
        # Store initial state for reset
        self.init_x = None
        self.init_used = None

        print(f'===>  TaichiEnv created: num_envs={num_envs}')

    def setup_agent(self, agent_cfg):
        self.agent = eval(agent_cfg.type)(
            num_envs=self.num_envs,
            **agent_cfg.get('params', {}),
        )
        for effector_cfg_dict in agent_cfg.effectors:
            effector_cfg = CfgNode(effector_cfg_dict)
            self.agent.add_effector(
                type=effector_cfg.type,
                params=effector_cfg.params,
                mesh_cfg=effector_cfg.get('mesh', None),
                boundary_cfg=effector_cfg.boundary,
            )

    def setup_renderer(self, **kwargs):
        """设置渲染器。

        ``backend='gl'`` keeps the existing interactive renderer. Use
        ``backend='blender'`` for snapshots and offline PBR rendering.
        
        Args:
            **kwargs: 渲染器参数
        """
        backend = kwargs.pop('backend', 'gl')
        if backend in ('blender', 'blender_offline'):
            Renderer = get_blender_renderer()
        elif backend == 'gl':
            Renderer = get_gl_renderer()
        else:
            raise ValueError(f"Unknown renderer backend: {backend!r}")
        # Pass num_envs to renderer for multi-env visualization
        self.renderer = Renderer(num_envs=self.num_envs, **kwargs)

    def setup_boundary(self, **kwargs):
        self.simulator.setup_boundary(**kwargs)

    def add_static(self, **kwargs):
        self.statics.add_static(**kwargs)

    def add_body(self, **kwargs):
        self.particle_bodies.add_body(**kwargs)

    def setup_loss(self, loss_cls, **kwargs):
        self.loss = loss_cls(
            max_loss_steps=self.max_episode_steps,
            **kwargs
        )

    def build(self):
        # particles
        self.particles = self.particle_bodies.get()

        if self.particles is not None:
            self.n_particles = len(self.particles['x'])
            self.has_particles = True
            # Store initial state for reset
            self.init_x = self.particles['x'].copy().astype(DTYPE_NP)
            self.init_used = self.particles['used'].copy().astype(np.int32)
        else:
            self.n_particles = 0
            self.has_particles = False
            self.init_x = None
            self.init_used = None

        # build and initialize states of all environment components
        self.simulator.build(self.agent, self.statics, self.particles)

        if self.agent is not None:
            self.agent.build(self.simulator)

        if self.renderer is not None:
            self.renderer.build(self.simulator, self.particles)

        if self.loss is not None:
            self.loss.build(self.simulator)

        self.t = 0

    def render(self, mode='human', tgt_particles=None):
        assert self.renderer is not None, 'No renderer available.'
        return self.renderer.render_frame(mode, tgt_particles, self.t)

    def step(self, action=None):
        if action is not None:
            assert self.agent is not None, 'Environment has no agent to execute action.'
        self.simulator.step(action=action)

        if self.loss:
            self.loss.step()

        self.t += 1

    def get_step_loss(self):
        assert self.loss is not None
        return self.loss.get_step_loss()

    def get_final_loss(self):
        assert self.loss is not None
        return self.loss.get_final_loss()

    def get_state(self):
        return {
            'state': self.simulator.get_state(),
        }

    def set_state(self, state):
        """Set state for all environments.
        
        Args:
            state: State dict. If arrays have shape (n_particles, ...) they are broadcast to all envs.
                   If arrays have shape (num_envs, n_particles, ...) they are used per-env.
        """
        self.t = 0
        self.simulator.step_count = 0
        
        # Expected dimensions without env axis for each key type
        expected_ndim_without_env = {
            'x': 2, 'v': 2, 'C': 3, 'F': 3, 'used': 1
        }
        
        # Broadcast state to all environments if needed
        broadcast_state = {}
        for key, val in state.items():
            if isinstance(val, np.ndarray):
                base_ndim = expected_ndim_without_env.get(key, 2)
                has_env_dim = (val.ndim == base_ndim + 1 and val.shape[0] == self.num_envs)
                
                if not has_env_dim:
                    broadcast_state[key] = np.broadcast_to(val, (self.num_envs,) + val.shape).copy()
                else:
                    broadcast_state[key] = val
            else:
                broadcast_state[key] = val
        
        self.simulator.set_state(broadcast_state, env_ids=None)

        if self.loss:
            self.loss.reset()

    # --------------------------------- Multi-Env Support -----------------------------------
    def get_rl_state(self, env_ids=None, device='cuda'):
        """Get RL state for specified environments.
        
        Args:
            env_ids: None (all), int (single), or array (selected)
            device: Target device for tensors
            
        Returns:
            dict with 'x', 'v', 'used' tensors, shape (n_envs, n_particles, ...)
        """
        return self.simulator.get_rl_state(env_ids=env_ids, device=device)

    def get_x(self, env_ids=None):
        """Get particle positions for specified environments.
        
        Args:
            env_ids: None (all), int (single), or array (selected)
            
        Returns:
            np.ndarray with shape (n_envs, n_particles, dim)
        """
        return self.simulator.get_x(env_ids=env_ids)
    
    def get_used(self, env_ids=None):
        """Get particle used flags for specified environments.
        
        Args:
            env_ids: None (all), int (single), or array (selected)
            
        Returns:
            np.ndarray with shape (n_envs, n_particles)
        """
        return self.simulator.get_used(env_ids=env_ids)

    def reset_envs(self, env_ids=None):
        """
        Reset specific environments to initial state.
        
        Args:
            env_ids: array of environment indices to reset, or None to reset all
        """
        if env_ids is None:
            env_ids = np.arange(self.num_envs)
        
        if self.has_particles:
            self.simulator.reset_envs(env_ids, self.init_x, self.init_used)
        
    def reset(self, env_ids=None):
        """Reset specified environments to initial state.
        
        Args:
            env_ids: None (all), int (single), or array (selected)
        """
        self.reset_envs(env_ids)
        if env_ids is None:
            self.t = 0
            if self.loss:
                self.loss.reset()

    def set_seed(self, seed):
        """Set base random seed for all environments."""
        self.base_seed = seed
        self.env_seeds = [self.base_seed + env_id for env_id in range(self.num_envs)]
    
    def get_env_seed(self, env_id):
        """Get random seed for a specific environment."""
        return self.env_seeds[env_id]
