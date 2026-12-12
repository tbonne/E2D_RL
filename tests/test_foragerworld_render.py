"""Tests for the ForagerWorld renderer (block 009; updated in block 002, whose worlds always hold a body)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax2d.scene import add_circle_to_scene
from PIL import Image

from e2d_rl.envs.foragerworld import NUM_ACTIONS, ForagerWorldConfig, make_engine, reset, step
from e2d_rl.envs.foragerworld.render import (
    BACKGROUND,
    SOIL,
    render_frame,
    save_gif,
    shape_colour,
    steps_per_second,
    unstack,
)
from e2d_rl.envs.foragerworld.world import WALL_THICKNESS

CONFIG = ForagerWorldConfig()
VIEW_HEIGHT, SCALE = 12.0, 30


def pixel(image, x, y):
    """Colour of the pixel at world position (x, y), using the renderer's default view."""
    x0 = -WALL_THICKNESS - 0.5
    col, row = int((x - x0) * SCALE), int((VIEW_HEIGHT - y) * SCALE)
    return tuple(int(v) for v in image[row, col])


@pytest.fixture(scope="module")
def empty_world():
    state, _ = reset(jax.random.PRNGKey(0), CONFIG)
    return state


def with_circle(state, position):
    sim, _ = add_circle_to_scene(state.sim, CONFIG.static_sim_params(), jnp.array(position), 0.5)
    return state.replace(sim=sim)


def test_frame_has_expected_shape_and_dtype(empty_world):
    image = render_frame(empty_world, CONFIG)
    width = round((CONFIG.world_width + 2 * WALL_THICKNESS + 1.0) * SCALE)
    height = round((VIEW_HEIGHT + CONFIG.ground_height + 0.3) * SCALE)
    assert image.shape == (height, width, 3)
    assert image.dtype == np.uint8


def test_ground_and_walls_are_drawn_where_they_are(empty_world):
    image = render_frame(empty_world, CONFIG)
    assert pixel(image, 12.3, -1.0) == SOIL  # inside the ground, below the surface
    assert pixel(image, -0.5, 6.0) == SOIL  # inside the left wall
    assert pixel(image, CONFIG.world_width + 0.5, 6.0) == SOIL  # inside the right wall
    assert pixel(image, 12.3, 6.0) == BACKGROUND  # open air


def test_circle_is_drawn_at_its_position(empty_world):
    position = (12.3, 6.0)
    # Look a little left of the centre: the rotation spoke runs from the centre to the right.
    probe = (position[0] - 0.25, position[1])
    assert pixel(render_frame(empty_world, CONFIG), *probe) == BACKGROUND
    image = render_frame(with_circle(empty_world, position), CONFIG)
    # Circle slot 0 is the agent's head, so the test circle goes in slot 1.
    assert pixel(image, *probe) == shape_colour(CONFIG.num_polygons + 1)


def test_inactive_slots_are_not_drawn(empty_world):
    # Inactive slots hold zeros or stale positions; none of them may show up. Put a stale
    # position in an inactive circle slot, in open air, and check nothing is drawn there.
    stale = empty_world.sim.circle.replace(position=empty_world.sim.circle.position.at[2].set(jnp.array([12.3, 6.0])))
    state = empty_world.replace(sim=empty_world.sim.replace(circle=stale))
    assert not bool(state.sim.circle.active[2])
    assert pixel(render_frame(state, CONFIG), 12.3 - 0.25, 6.0) == BACKGROUND


def test_render_does_not_change_state(empty_world):
    state = with_circle(empty_world, (5.0, 3.0))
    before = jax.tree.map(np.array, jax.device_get(state))
    render_frame(state, CONFIG)
    for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(state)):
        assert np.array_equal(a, np.asarray(b))


@pytest.fixture(scope="module")
def rollout(empty_world):
    """A 5-step `lax.scan` rollout with a falling ball: one state with a leading time axis."""
    engine = make_engine(CONFIG)
    action = jnp.zeros(NUM_ACTIONS)

    def body(state, _):
        state, _, _, _ = step(state, action, engine, CONFIG)
        return state, state

    start = with_circle(empty_world, (10.0, 4.0))
    _, trajectory = jax.jit(lambda s: jax.lax.scan(body, s, None, length=5))(start)
    return trajectory


@pytest.mark.slow
def test_unstack_splits_a_scan_rollout(rollout):
    states = unstack(rollout)
    assert len(states) == 5
    assert [int(s.t) for s in states] == [1, 2, 3, 4, 5]
    assert states[0].sim.circle.position.shape == (CONFIG.num_circles, 2)  # no time axis left
    assert unstack(states) == states  # a list passes straight through


def test_save_gif_writes_real_time_animation(rollout, tmp_path):
    path = save_gif(rollout, CONFIG, tmp_path / "videos" / "run.gif")
    with Image.open(path) as gif:
        assert gif.n_frames == 5
        # 1000 / 15 = 67 ms, rounded to GIF's 10 ms resolution -> 70 ms.
        expected_ms = round(1000.0 / steps_per_second(CONFIG), -1)
        assert expected_ms == 70
        for i in range(gif.n_frames):
            gif.seek(i)
            assert gif.info["duration"] == expected_ms
    assert steps_per_second(CONFIG) == pytest.approx(15.0)
