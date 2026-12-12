"""Tests for the TEMPORARY locomotion learnability task (block 010).

Rollouts are kept to <= 300 steps, because long Jax2D rollouts make the suite slow (block 013).
"""
import inspect
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import e2d_rl
from e2d_rl.bodies import biped
from e2d_rl.envs.foragerworld import BODY_LAYOUT, NUM_ACTIONS, ForagerWorldConfig, make_engine, step
from e2d_rl.learnability import locomotion as loco

CONFIG = ForagerWorldConfig()
L = BODY_LAYOUT
BODY_POLYGONS = jnp.array([L.torso] + [i for leg in L.legs for i in leg])
STANDING_HEIGHT = 0.08 + 0.3 + 0.3 + 0.4 / 2  # foot + shank + thigh + half torso (BodyParams defaults)


@pytest.fixture(scope="module")
def engine():
    return make_engine(CONFIG)


@pytest.fixture(scope="module")
def start():
    return loco.task_reset(jax.random.PRNGKey(1), CONFIG)[0]


def shift_body(task_state, dx):
    """Move every body shape (polygons and head) by dx in x. Joints are stored relative to shapes."""
    sim = task_state.world.sim
    poly = sim.polygon.replace(position=sim.polygon.position.at[BODY_POLYGONS, 0].add(dx))
    circ = sim.circle.replace(position=sim.circle.position.at[L.head, 0].add(dx))
    return task_state.replace(world=task_state.world.replace(sim=sim.replace(polygon=poly, circle=circ)))


def run_steps(engine, state, actions, task_config=loco.LocomotionConfig()):
    """Scan task_step over a (T, NUM_ACTIONS) action sequence; returns final state and stacked logs."""

    def one(s, a):
        s, obs, reward, done, info = loco.task_step(s, a, engine, CONFIG, task_config)
        return s, {**info, "reward": reward, "done": done, "episode_t": s.episode_t, "obs": obs}

    return jax.jit(lambda s, a: jax.lax.scan(one, s, a))(state, actions)


def test_forward_reward_is_torso_displacement(start):
    w = start.world
    assert float(loco.forward_reward(w, shift_body(start, 0.3).world)) == pytest.approx(0.3, abs=1e-5)
    assert float(loco.forward_reward(w, shift_body(start, -0.3).world)) == pytest.approx(-0.3, abs=1e-5)
    sim = w.sim
    lifted = w.replace(sim=sim.replace(polygon=sim.polygon.replace(
        position=sim.polygon.position.at[L.torso, 1].add(0.5))))
    assert float(loco.forward_reward(w, lifted)) == pytest.approx(0.0, abs=1e-6)


def test_proprioception_shape_and_contents(start):
    prev = jnp.array([0.1, -0.2, 0.3, -0.4, 0.5])
    obs = loco.proprioception(start.world, prev)
    assert obs.shape == (loco.OBS_SIZE,) and bool(jnp.isfinite(obs).all())
    np.testing.assert_allclose(obs[:5], biped.joint_angles(start.world.sim, L), atol=1e-6)
    np.testing.assert_allclose(obs[-5:], prev, atol=1e-6)
    shifted = loco.proprioception(shift_body(start, 5.0).world, prev)
    np.testing.assert_allclose(shifted, obs, atol=1e-5)  # no position leak


@pytest.mark.slow
def test_standing_bird_observation_is_near_rest(engine, start):
    final, _ = run_steps(engine, start, jnp.zeros((45, NUM_ACTIONS)))
    obs = loco.proprioception(final.world, final.prev_action)
    assert float(jnp.abs(obs[5:10]).max()) < 0.2  # joint velocities
    assert float(jnp.abs(obs[11:14]).max()) < 0.2  # turn rate and torso velocity
    assert float(obs[14]) == pytest.approx(STANDING_HEIGHT, abs=0.1)


@pytest.mark.slow
def test_env_step_stays_reward_free(engine, start):
    out = step(start.world, jnp.zeros(NUM_ACTIONS), engine, CONFIG)
    assert len(out) == 4  # (state, obs, done, info): no reward
    assert not any("reward" in k for k in out[3])


@pytest.mark.slow
def test_episode_resets_after_episode_steps(engine, start):
    cfg = loco.LocomotionConfig(episode_steps=20)
    _, logs = run_steps(engine, start, jnp.zeros((60, NUM_ACTIONS)), cfg)
    done_at = np.flatnonzero(np.asarray(logs["done"])) + 1  # 1-based step numbers
    np.testing.assert_array_equal(done_at, [20, 40, 60])
    episode_t = np.asarray(logs["episode_t"])
    assert (episode_t[done_at - 1] == 0).all()
    # The first observation of each new episode is a standing bird at rest.
    first_obs = np.asarray(logs["obs"])[done_at - 1]
    np.testing.assert_allclose(first_obs[:, :14], 0.0, atol=1e-5)
    np.testing.assert_allclose(first_obs[:, 14], STANDING_HEIGHT, atol=1e-4)
    # Each episode starts at a new random place.
    starts = np.asarray(logs["torso_x"])[np.r_[0, done_at[:-1]]]
    assert len(np.unique(np.round(starts, 4))) == 3


@pytest.mark.slow
def test_episode_resets_near_a_wall(engine, start):
    x = float(start.world.sim.polygon.position[L.torso, 0])
    near_wall = shift_body(start, CONFIG.world_width - 1.5 - x)
    final, _, _, done, info = loco.task_step(near_wall, jnp.zeros(NUM_ACTIONS), engine, CONFIG)
    assert bool(info["hit_wall"]) and bool(done)
    new_x = float(final.world.sim.polygon.position[L.torso, 0])
    assert 2.0 < new_x < CONFIG.world_width - 2.0 and int(final.episode_t) == 0


@pytest.mark.slow
def test_fall_is_logged_but_does_not_reset(engine, start):
    actions = jax.random.uniform(jax.random.PRNGKey(3), (300, NUM_ACTIONS), minval=-1.0, maxval=1.0)
    _, logs = run_steps(engine, start, actions)
    hit_wall = np.asarray(logs["hit_wall"])
    assert not hit_wall.any(), "pick another key: this bird reached a wall"
    assert np.asarray(logs["fallen"]).any()  # random flailing knocks the bird over (block 002 video)
    assert not np.asarray(logs["done"]).any()  # ... but only the episode clock or a wall resets


@pytest.mark.slow
def test_baselines_run_and_do_not_walk(engine):
    for name, policy in [("zero", loco.zero_policy), ("random", loco.random_policy)]:
        logs = jax.jit(lambda k: loco.run_lifetime(policy, k, 300, engine, CONFIG))(jax.random.PRNGKey(4))
        assert all(v.shape == (300,) for v in logs.values())
        total = float(logs["forward_distance"].sum())
        speed = total / (300 / 15.0)  # body lengths per simulated second (A-010)
        print(f"{name} policy: {total:+.3f} body lengths in 20 s ({speed:+.4f} BL/s)")
        if name == "zero":
            assert abs(total) < 0.5
        else:
            assert abs(speed) < 0.2  # below the "learnable" bar set for block 015


@pytest.mark.slow
def test_task_works_under_jit_and_vmap(engine):
    keys = jax.random.split(jax.random.PRNGKey(5), 4)
    states, obs = jax.vmap(lambda k: loco.task_reset(k, CONFIG))(keys)
    assert obs.shape == (4, loco.OBS_SIZE)
    actions = jax.random.uniform(jax.random.PRNGKey(6), (4, NUM_ACTIONS), minval=-1.0, maxval=1.0)
    batched = jax.jit(jax.vmap(lambda s, a: loco.task_step(s, a, engine, CONFIG)))
    states, obs, reward, done, _ = batched(states, actions)
    assert obs.shape == (4, loco.OBS_SIZE) and reward.shape == (4,) and done.shape == (4,)
    x = states.world.sim.polygon.position[:, L.torso, 0]
    assert len(np.unique(np.round(np.asarray(x), 4))) == 4  # independent worlds


def test_nothing_outside_learnability_imports_it():
    root = Path(inspect.getfile(e2d_rl)).parent
    offenders = [
        str(p.relative_to(root)) for p in root.rglob("*.py")
        if "learnability" not in p.relative_to(root).parts and "learnability" in p.read_text()
    ]
    assert offenders == [], f"temporary learnability code is imported by {offenders}"
