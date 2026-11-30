"""An example of a task's own building blocks in Python, for what no built-in block covers (list the file in the
task's "code": ["own_code_example.py"]). Any public function here can be used by name in the task, like a built-in block: a reward returns one value per robot, a termination one True / False per robot.

What a block can read from env (tools/train/brt_env.py): base_pos(), base_height(), base_lin_vel(), base_ang_vel(),
projected_gravity(), joint_pos(), joint_vel(), actions, last_actions, torque, command(name), contacts(part, against),
part(name), body_pos(name), object_top(name), geom_pos(geoms), dt, num_envs, rng.
"""
import numpy as np


def steady_landing(env, part="feet", object="cube"):
    """While the feet are on the cube: 1 when the body is calm (not spinning), less when it wobbles."""
    on = (env.contacts(part, object) > 0).mean(axis=1)
    calm = np.exp(-np.sum(env.base_ang_vel() ** 2, axis=1))
    return on * calm


def front_feet_up(env, object="cube", margin=0.02):
    """Share of the front feet above the cube's top: the first step of climbing (rewarded early on)."""
    feet = env.part("feet")
    front = feet[:2]  # (the profile lists the feet FL, FR, RL, RR)
    z = env.geom_pos(front)[:, :, 2]
    return np.mean(z > env.object_top(object)[:, None] + margin, axis=1)
