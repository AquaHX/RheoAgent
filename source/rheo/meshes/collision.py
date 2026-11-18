from rheo.taichi_compat import ti
from rheo.macros import EPS


@ti.func
def apply_coulomb_friction(tangential_velocity, normal_component, friction):
    tangential_speed = tangential_velocity.norm()
    result = tangential_velocity
    if tangential_speed > EPS:
        result = (
            tangential_velocity
            / tangential_speed
            * ti.max(0.0, tangential_speed + normal_component * friction)
        )
    return result
