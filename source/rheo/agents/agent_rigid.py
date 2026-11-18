import yaml
from rheo.taichi_compat import ti  # 使用兼容层
import numpy as np
from .agent import Agent
from rheo.effectors import *

@ti.data_oriented
class AgentRigid(Agent):
    """Agent with one Rigid effector and GPU batch parallelism support."""
    
    def __init__(self, **kwargs):
        super(AgentRigid, self).__init__(**kwargs)

    def build(self, sim):
        super(AgentRigid, self).build(sim)

        assert self.n_effectors == 1
        assert isinstance(self.effectors[0], Rigid)
        self.rigid = self.effectors[0]

    @ti.func
    def collide(self, env_id, pos_world, mat_v):
        """Collision for a specific environment."""
        return self.rigid.collide(env_id, pos_world, mat_v)
