"""Tests for the ForagerWorld scaffold (block 001; updated in block 002 for the agent body and its action)."""
from functools import partial

import jax
import jax.numpy as jnp
import pytest
from jax2d.scene import add_circle_to_scene

from e2d_rl.envs.foragerworld import (
    BODY_LAYOUT,
    GROUND_SLOT,
    LEFT_WALL_SLOT,
    NUM_ACTIONS,
    NUM_WORLD_POLYGONS,
    RIGHT_WALL_SLOT,
    ForagerWorldConfig,
    make_engine,
    reset,
    step,
)

CONFIG = ForagerWorldConfig(max_steps=50)
RADIUS = 0.5
# Since block 002 every world holds the agent's body. KEY places it near x = 12.5, clear of the
# test balls below; circle slot 0 is its head, so a test ball goes in the next circle slot.
KEY = jax.random.PRNGKey(1)
BALL = BODY_LAYOUT.head + 1


@pytest.fixture(scope="module")
def world():
    """A jitted step function plus a zero action, shared across tests (engine is built once)."""
    engine = make_engine(CONFIG)
    jstep = jax.jit(partial(step, engine=engine, config=CONFIG))
    action = jnp.zeros(NUM_ACTIONS)  # posture control: hold the neutral standing posture
    return jstep, action


def with_circle(state, position, velocity=(0.0, 0.0)):
    """Drop a test circle into the world (stand-in for the agents and pebbles of later blocks)."""
    sim, _ = add_circle_to_scene(
        state.sim, CONFIG.static_sim_params(), jnp.array(position), RADIUS, velocity=jnp.array(velocity)
    )
    return state.replace(sim=sim)


def run(jstep, action, state, n):
    for _ in range(n):
        state, _, _, _ = jstep(state, action)
    return state


def test_reset_has_static_ground_and_walls_and_only_the_body():
    state, obs = reset(KEY, CONFIG)
    poly, circ = state.sim.polygon, state.sim.circle
    world_slots = [GROUND_SLOT, LEFT_WALL_SLOT, RIGHT_WALL_SLOT]
    assert poly.active[jnp.array(world_slots)].all()
    # Every other active slot belongs to the body (its own tests are in tests/test_biped.py).
    body_polygons = [BODY_LAYOUT.torso] + [i for leg in BODY_LAYOUT.legs for i in leg]
    assert sorted(int(i) for i in jnp.flatnonzero(poly.active[NUM_WORLD_POLYGONS:]) + NUM_WORLD_POLYGONS) == sorted(body_polygons)
    assert [int(i) for i in jnp.flatnonzero(circ.active)] == [BODY_LAYOUT.head]
    # Infinite mass and inertia: the world cannot be pushed around.
    assert (poly.inverse_mass[jnp.array(world_slots)] == 0).all()
    assert (poly.inverse_inertia[jnp.array(world_slots)] == 0).all()
    assert int(state.t) == 0
    assert obs.shape == (0,)


@pytest.mark.slow
def test_dropped_object_falls_and_rests_on_ground(world):
    jstep, action = world
    state, _ = reset(KEY, CONFIG)
    state = with_circle(state, (10.0, 3.0))
    after_one = run(jstep, action, state, 1)
    assert after_one.sim.circle.position[BALL, 1] < 3.0  # gravity pulls it down
    rested = run(jstep, action, after_one, 45)  # 3 simulated seconds
    y = float(rested.sim.circle.position[BALL, 1])
    assert y == pytest.approx(RADIUS, abs=0.05)  # sitting on the surface at y = 0, not inside it
    assert abs(float(rested.sim.circle.velocity[BALL, 1])) < 0.1


@pytest.mark.parametrize("x0, vx", [(25.0, 15.0), (5.0, -15.0)])
def test_walls_keep_objects_inside(world, x0, vx):
    jstep, action = world
    state, _ = reset(KEY, CONFIG)
    state = with_circle(state, (x0, 1.0), velocity=(vx, 0.0))
    for _ in range(30):
        state = run(jstep, action, state, 1)
        x = float(state.sim.circle.position[BALL, 0])
        assert RADIUS - 0.1 <= x <= CONFIG.world_width - RADIUS + 0.1


def test_step_counts_time_and_signals_done_at_max_steps(world):
    jstep, action = world
    state, _ = reset(KEY, CONFIG)
    for i in range(1, CONFIG.max_steps + 1):
        state, _, done, _ = jstep(state, action)
        assert int(state.t) == i
        assert bool(done) == (i >= CONFIG.max_steps)


def test_step_returns_no_reward(world):
    jstep, action = world
    state, _ = reset(KEY, CONFIG)
    out = jstep(state, action)
    assert len(out) == 4  # (state, obs, done, info): no reward slot
    _, obs, done, info = out
    assert obs.shape == (0,)
    assert done.shape == () and done.dtype == jnp.bool_
    assert isinstance(info, dict)
    assert not any("reward" in k.lower() for k in info)


def test_world_is_wider_than_jax2d_default_clip(world):
    jstep, action = world
    state, _ = reset(KEY, CONFIG)
    state = with_circle(state, (29.0, RADIUS))
    state = run(jstep, action, state, 10)
    # Jax2D's default clip (15) would have snapped x to 15.
    assert float(state.sim.circle.position[BALL, 0]) == pytest.approx(29.0, abs=0.05)


@pytest.mark.slow
def test_reset_and_step_work_under_jit_and_vmap():
    engine = make_engine(CONFIG)
    keys = jax.random.split(jax.random.PRNGKey(1), 8)
    states, obs = jax.jit(jax.vmap(partial(reset, config=CONFIG)))(keys)
    assert obs.shape == (8, 0)
    actions = jnp.zeros((8, NUM_ACTIONS))
    vstep = jax.jit(jax.vmap(partial(step, engine=engine, config=CONFIG)))
    shapes0 = jax.tree.map(jnp.shape, states)
    for _ in range(3):
        states, obs, done, info = vstep(states, actions)
    assert jax.tree.map(jnp.shape, states) == shapes0  # shapes fixed across steps
    assert done.shape == (8,)
    assert (states.t == 3).all()
    assert not (states.key[0] == states.key[1]).all()  # each world keeps its own key


def test_step_is_deterministic(world):
    jstep, action = world
    state, _ = reset(KEY, CONFIG)
    state = with_circle(state, (6.0, 2.0), velocity=(3.0, 0.0))
    a = run(jstep, action, state, 20)
    b = run(jstep, action, state, 20)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert jnp.array_equal(x, y)
