"""Tests for the shorebird-like biped and its action mapping (block 002)."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from e2d_rl.bodies import biped
from e2d_rl.envs.foragerworld import (
    BODY_LAYOUT,
    GROUND_SLOT,
    NUM_ACTIONS,
    BodyParams,
    ForagerWorldConfig,
    make_engine,
    reset,
    step,
)

CONFIG = ForagerWorldConfig()
L = BODY_LAYOUT
BODY_POLYGONS = [L.torso] + [i for leg in L.legs for i in leg]
HEAD = CONFIG.num_polygons + L.head  # global shape index of the head circle


@pytest.fixture(scope="module")
def engine():
    return make_engine(CONFIG)


@pytest.fixture(scope="module")
def start():
    state, _ = reset(jax.random.PRNGKey(1), CONFIG)
    return state


def rollout(engine, state, actions):
    """Run a (T, NUM_ACTIONS) action sequence with `lax.scan`; returns final state and joint angles per step."""

    def one(s, a):
        s, _, _, _ = step(s, a, engine, CONFIG)
        return s, biped.joint_angles(s.sim, L)

    return jax.jit(lambda s, a: jax.lax.scan(one, s, a))(state, actions)


def hold(action, n):
    return jnp.tile(jnp.asarray(action, jnp.float32), (n, 1))


def random_actions(key, n, scale=1.0):
    return scale * jax.random.uniform(key, (n, NUM_ACTIONS), minval=-1.0, maxval=1.0)


def test_body_spawns_standing_on_ground(start):
    poly = start.sim.polygon
    assert poly.active[jnp.array(BODY_POLYGONS)].all()
    assert start.sim.circle.active[L.head]
    # Every body part is built at rotation 0, so its world vertices are position + local vertices.
    lowest = min(float((poly.position[i] + poly.vertices[i][:4])[:, 1].min()) for i in BODY_POLYGONS)
    assert lowest == pytest.approx(0.0, abs=1e-4)  # resting on the surface, not inside the ground
    for _, _, foot in L.legs:
        foot_bottom = poly.position[foot, 1] + poly.vertices[foot][:4, 1].min()
        assert float(foot_bottom) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.slow
def test_feet_are_fixed_to_shanks(engine, start):
    joint = start.sim.joint
    for j in L.ankle_joints:
        assert joint.active[j] and joint.is_fixed_joint[j]
    final, _ = rollout(engine, start, random_actions(jax.random.PRNGKey(2), 60))
    rot = final.sim.polygon.rotation
    for _, shank, foot in L.legs:
        assert abs(float(rot[foot] - rot[shank])) < 0.05


def test_body_parts_do_not_collide_with_each_other(start):
    m = start.sim.collision_matrix
    parts = BODY_POLYGONS + [HEAD]
    for a in parts:
        for b in parts:
            assert not m[a, b]
        assert m[a, GROUND_SLOT] and m[GROUND_SLOT, a]


@pytest.mark.slow
def test_zero_action_holds_a_standing_posture(engine, start):
    final, _ = rollout(engine, start, hold(jnp.zeros(NUM_ACTIONS), 45))  # 3 simulated seconds
    torso_y = float(final.sim.polygon.position[L.torso, 1])
    torso_rot = float(final.sim.polygon.rotation[L.torso])
    start_y = float(start.sim.polygon.position[L.torso, 1])
    assert torso_y > start_y - 0.1  # it hasn't collapsed or sat down
    assert abs(torso_rot) < 0.15  # roughly upright


@pytest.mark.slow
def test_each_action_moves_its_own_joint(engine, start):
    # Gravity off: without weight on the feet, ground friction doesn't hold the legs still, so
    # each joint's response to its own action is seen on its own (A-013's controller only).
    floating = start.replace(sim=start.sim.replace(gravity=jnp.zeros(2)))
    for j in range(NUM_ACTIONS):
        for sign, limit in ((1.0, biped.JOINT_MAX[j]), (-1.0, biped.JOINT_MIN[j])):
            _, angles = rollout(engine, floating, hold(jnp.zeros(NUM_ACTIONS).at[j].set(sign), 15))
            assert float(angles[-1, j]) == pytest.approx(float(limit), abs=0.1), (biped.JOINT_NAMES[j], sign)


@pytest.mark.slow
def test_actions_are_clipped_and_joint_limits_hold(engine, start):
    big, _ = rollout(engine, start, hold(jnp.full(NUM_ACTIONS, 10.0), 10))
    one, _ = rollout(engine, start, hold(jnp.ones(NUM_ACTIONS), 10))
    for a, b in zip(jax.tree.leaves(big), jax.tree.leaves(one)):
        assert jnp.array_equal(a, b)
    _, angles = rollout(engine, start, random_actions(jax.random.PRNGKey(3), 300, scale=3.0))
    # Jax2D's joint limits are soft: they push back after being crossed, and an impact (e.g. the
    # head hitting the ground in a fall) can push a joint briefly past its limit. So the check is
    # that overshoot stays small and brief, not that it never happens.
    overshoot = jnp.maximum(angles - biped.JOINT_MAX, 0) + jnp.maximum(biped.JOINT_MIN - angles, 0)
    assert float(overshoot.max()) < 0.25
    assert float((overshoot > 0.05).mean()) < 0.05


@pytest.mark.slow
def test_random_actions_stay_physical(engine, start):
    final, _ = rollout(engine, start, random_actions(jax.random.PRNGKey(4), 300))
    poly = final.sim.polygon
    assert jnp.isfinite(poly.position).all() and jnp.isfinite(final.sim.circle.position).all()
    body_xy = poly.position[jnp.array(BODY_POLYGONS)]
    assert ((body_xy[:, 0] > 0) & (body_xy[:, 0] < CONFIG.world_width)).all()
    assert (body_xy[:, 1] > -0.1).all()  # nothing has fallen through the ground


def test_spawn_position_depends_on_key_and_avoids_walls():
    keys = jax.random.split(jax.random.PRNGKey(5), 20)
    states, _ = jax.jit(jax.vmap(partial(reset, config=CONFIG)))(keys)
    x = np.asarray(states.sim.polygon.position[:, L.torso, 0])
    margin = 1.0 + BodyParams().torso_length  # A-014, as in `reset`
    assert (x >= margin).all() and (x <= CONFIG.world_width - margin).all()
    assert len(np.unique(x.round(4))) == len(x)  # different keys, different places
    again, _ = reset(keys[0], CONFIG)
    assert float(again.sim.polygon.position[L.torso, 0]) == pytest.approx(float(x[0]))


@pytest.mark.slow
def test_body_params_vmap_over_different_bodies(engine):
    n = 4
    params = BodyParams(
        torso_length=jnp.linspace(0.8, 1.2, n), thigh_length=jnp.linspace(0.25, 0.35, n)
    )
    params = jax.tree.map(lambda v: jnp.broadcast_to(jnp.asarray(v, jnp.float32), (n,)), params)
    keys = jax.random.split(jax.random.PRNGKey(6), n)
    states, _ = jax.jit(jax.vmap(lambda k, p: reset(k, CONFIG, p)))(keys, params)
    vstep = jax.jit(jax.vmap(partial(step, engine=engine, config=CONFIG)))
    shapes0 = jax.tree.map(jnp.shape, states)
    for _ in range(3):
        states, _, _, _ = vstep(states, jnp.zeros((n, NUM_ACTIONS)))
    assert jax.tree.map(jnp.shape, states) == shapes0
    # The bodies really differ: torso widths follow torso_length.
    torso_width = np.ptp(np.asarray(states.sim.polygon.vertices[:, L.torso, :4, 0]), axis=1)
    np.testing.assert_allclose(torso_width, np.linspace(0.8, 1.2, n), rtol=1e-5)
