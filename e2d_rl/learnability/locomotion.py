"""TEMPORARY "learn to walk forward" task around ForagerWorld (block 010). Not for evolution.

Adds the three things a plain learner needs and ForagerWorld deliberately doesn't give:
- a reward: forward displacement of the torso (A-008: allowed only for learnability checks);
- an observation: generous proprioceptive senses (A-016), until block 005 picks the real ones;
- episodes inside the lifetime: the bird is put back at a random place every
  `episode_steps` and near a wall, but NOT when it falls (A-017).

Everything is a pure function of one agent's state, so a batch of independent tasks is a
`jax.vmap`; no experience is pooled across agents. `foragerworld.step` stays reward-free.
"""
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from flax import struct

from e2d_rl.bodies import biped
from e2d_rl.envs import foragerworld
from e2d_rl.envs.foragerworld import BODY_LAYOUT, NUM_ACTIONS, ForagerWorldConfig, ForagerWorldState

OBS_SIZE = 20  # 5 angles + 5 joint velocities + tilt + turn rate + velocity (2) + height + prev action (5)


@dataclass(frozen=True)
class LocomotionConfig:
    """Static task settings (hashable, so usable as a static `jit` argument)."""

    episode_steps: int = 1000  # A-017: ~67 s at 15 decisions/s (A-010)
    wall_margin: float = 2.0  # A-017: reset when the torso is this close to a wall (body lengths)
    fall_height: float = 0.4  # torso centre below this counts as fallen; logged only, never reset


@struct.dataclass
class TaskState:
    world: ForagerWorldState
    prev_action: jnp.ndarray  # (NUM_ACTIONS,): fed back as an efference copy (A-016)
    episode_t: jnp.ndarray  # int32: steps since the last reset
    key: jnp.ndarray  # source of fresh start positions for auto-resets


def _torso(world: ForagerWorldState):
    """Position, rotation, velocity and angular velocity of the torso polygon."""
    p, t = world.sim.polygon, BODY_LAYOUT.torso
    return p.position[t], p.rotation[t], p.velocity[t], p.angular_velocity[t]


def joint_velocities(world: ForagerWorldState) -> jnp.ndarray:
    """Relative angular velocity (rad/s) of each motorised joint, in `biped.JOINT_NAMES` order."""
    sim = world.sim
    ang_vel = jnp.concatenate([sim.polygon.angular_velocity, sim.circle.angular_velocity])  # global index
    j = jnp.array(BODY_LAYOUT.motor_joints)
    return ang_vel[sim.joint.b_index[j]] - ang_vel[sim.joint.a_index[j]]


def proprioception(world: ForagerWorldState, prev_action: jnp.ndarray) -> jnp.ndarray:
    """The temporary senses (A-016). Deliberately no x position, so no place-specific tricks."""
    pos, tilt, vel, turn = _torso(world)
    return jnp.concatenate([
        biped.joint_angles(world.sim, BODY_LAYOUT),  # proprioception: posture
        joint_velocities(world),  # proprioception: how the joints are moving
        jnp.stack([tilt, turn]),  # vestibular: tilt and turning rate of the torso
        vel,  # sense of its own velocity (vestibular / optic flow), approved for this check
        pos[1:2],  # torso height above the ground (ground surface is y = 0)
        prev_action,  # efference copy, as the manuscript feeds the previous action
    ]).astype(jnp.float32)


def forward_reward(world_before: ForagerWorldState, world_after: ForagerWorldState) -> jnp.ndarray:
    """Torso displacement in x over one env step (body lengths). +x is the way the head faces."""
    return _torso(world_after)[0][0] - _torso(world_before)[0][0]


def task_reset(key, world_config: ForagerWorldConfig, task_config: LocomotionConfig = LocomotionConfig()):
    key, world_key = jax.random.split(key)
    world, _ = foragerworld.reset(world_key, world_config)
    zeros = jnp.zeros(NUM_ACTIONS, jnp.float32)
    state = TaskState(world=world, prev_action=zeros, episode_t=jnp.int32(0), key=key)
    return state, proprioception(world, zeros)


def task_step(state: TaskState, action, engine, world_config: ForagerWorldConfig,
              task_config: LocomotionConfig = LocomotionConfig()):
    """One step: (state, obs, reward, episode_done, info). Auto-resets at an episode boundary.

    On a boundary the returned `obs` is the first observation of the NEW episode (gymnax style),
    while reward and info describe the step that just happened.
    """
    action = jnp.clip(action, -1.0, 1.0)
    world, _, _, _ = foragerworld.step(state.world, action, engine, world_config)
    reward = forward_reward(state.world, world)

    pos, tilt, _, _ = _torso(world)
    hit_wall = (pos[0] < task_config.wall_margin) | (pos[0] > world_config.world_width - task_config.wall_margin)
    episode_t = state.episode_t + 1
    done = hit_wall | (episode_t >= task_config.episode_steps)  # A-017: a fall alone never resets
    info = {
        "forward_distance": reward,  # kept apart from "reward" so analyses survive a reward change
        "torso_x": pos[0],
        "torso_height": pos[1],
        "fallen": (pos[1] < task_config.fall_height) | (jnp.abs(tilt) > jnp.pi / 2),
        "hit_wall": hit_wall,
    }

    continued = TaskState(world=world, prev_action=action, episode_t=episode_t, key=state.key)
    # `lax.cond` only rebuilds the world when needed for one agent; under vmap JAX computes both
    # branches and selects, which is still correct.
    state = jax.lax.cond(done, lambda: task_reset(state.key, world_config, task_config)[0], lambda: continued)
    return state, proprioception(state.world, state.prev_action), reward, done, info


def zero_policy(key, obs):
    """Baseline: always hold the neutral posture (A-013)."""
    return jnp.zeros(NUM_ACTIONS)


def random_policy(key, obs):
    """Baseline: uniform random target angles every step."""
    return jax.random.uniform(key, (NUM_ACTIONS,), minval=-1.0, maxval=1.0)


def run_lifetime(policy_fn: Callable, key, n_steps: int, engine, world_config: ForagerWorldConfig,
                 task_config: LocomotionConfig = LocomotionConfig()) -> dict:
    """Run `policy_fn(key, obs) -> action` for `n_steps`; returns per-step logs, each (n_steps,)."""
    key, reset_key = jax.random.split(key)
    state, obs = task_reset(reset_key, world_config, task_config)

    def one(carry, step_key):
        state, obs = carry
        state, obs, reward, done, info = task_step(state, policy_fn(step_key, obs), engine, world_config, task_config)
        return (state, obs), {**info, "reward": reward, "episode_done": done}

    _, logs = jax.lax.scan(one, (state, obs), jax.random.split(key, n_steps))
    return logs
