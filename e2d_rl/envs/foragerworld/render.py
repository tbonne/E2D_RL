"""Draw ForagerWorld states and save runs as GIF videos, for reviewing blocks by eye (block 009).

This is a review tool only. It reads a `ForagerWorldState` and never changes it, and it is
never called inside training or evolution, so it cannot affect learning or selection.
It draws ONE world; to look at a population, pick one individual from the vmapped batch.

Drawing happens in NumPy + Pillow outside JAX: speed doesn't matter here, and a JAX
rasteriser would be far more code.

Demo: `python -m e2d_rl.envs.foragerworld.render videos/demo.gif`. Videos go in `videos/`,
which git ignores.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

from .world import NUM_ACTIONS, NUM_WORLD_POLYGONS, WALL_THICKNESS, ForagerWorldConfig, ForagerWorldState

BACKGROUND = (238, 244, 250)
GRID = (214, 224, 234)
LABEL = (136, 153, 170)  # grid labels
TEXT = (34, 34, 51)
OUTLINE = (40, 30, 20)
SOIL = (139, 107, 74)  # ground and walls
# Other shapes get a colour from their global slot index (polygons first, then circles),
# so the same shape keeps its colour from frame to frame.
PALETTE = [(217, 83, 79), (91, 141, 239), (240, 173, 78), (92, 184, 92), (155, 89, 182), (23, 162, 184)]
GRID_SPACING = 5  # body lengths between grid lines


def shape_colour(global_index: int) -> tuple:
    return SOIL if global_index < NUM_WORLD_POLYGONS else PALETTE[global_index % len(PALETTE)]


def steps_per_second(config: ForagerWorldConfig) -> float:
    """Env steps per simulated second, read from the physics so video timing can't drift (A-010)."""
    return 1.0 / (config.sim_params().dt * config.physics_substeps)


def _rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])  # row vectors, so this is R(angle) applied to each


def render_frame(
    state: ForagerWorldState, config: ForagerWorldConfig, view_height: float = 12.0, scale: int = 30
) -> np.ndarray:
    """One world as an RGB uint8 image of shape (H, W, 3). `scale` is pixels per body length."""
    s = jax.device_get(state)  # one transfer to host; everything below is NumPy
    x0 = -WALL_THICKNESS - 0.5
    x1 = config.world_width + WALL_THICKNESS + 0.5
    y0, y1 = -config.ground_height - 0.3, view_height
    width, height = round((x1 - x0) * scale), round((y1 - y0) * scale)

    def px(points) -> list:
        """World coordinates -> pixel coordinates (image y runs downward)."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        return [(float((x - x0) * scale), float((y1 - y) * scale)) for x, y in p]

    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for x in range(0, int(config.world_width) + 1, GRID_SPACING):
        draw.line(px([(x, y0), (x, y1)]), fill=GRID)
        draw.text(px((x + 0.1, y1 - 0.8))[0], f"x={x}", fill=LABEL)

    # Only active slots are drawn: inactive ones keep stale positions and must not appear.
    poly = s.sim.polygon
    for i in np.flatnonzero(poly.active):
        local = poly.vertices[i][: poly.n_vertices[i]]
        draw.polygon(px(poly.position[i] + _rotate(local, poly.rotation[i])),
                     fill=shape_colour(i), outline=OUTLINE)
    circ = s.sim.circle
    for i in np.flatnonzero(circ.active):
        centre, r = circ.position[i], circ.radius[i]
        (left, top), (right, bottom) = px([centre + (-r, r), centre + (r, -r)])
        draw.ellipse([left, top, right, bottom], fill=shape_colour(config.num_polygons + i), outline=OUTLINE)
        # A spoke from the centre shows how far the circle has rolled.
        spoke = centre + _rotate(np.array([[r, 0.0]]), circ.rotation[i])[0]
        draw.line(px([centre, spoke]), fill=OUTLINE, width=2)
    joint = s.sim.joint
    for i in np.flatnonzero(joint.active):
        (cx, cy), = px(joint.global_position[i])
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=OUTLINE)

    seconds = int(s.t) / steps_per_second(config)
    draw.text((10, 10), f"t = {int(s.t)} steps   {seconds:.2f} s   grid = {GRID_SPACING} body lengths", fill=TEXT)
    return np.asarray(image)


def unstack(trajectory) -> list:
    """A state with a leading time axis (a `lax.scan` rollout) -> list of single states."""
    if isinstance(trajectory, (list, tuple)):
        return list(trajectory)
    trajectory = jax.device_get(trajectory)
    return [jax.tree.map(lambda x: x[i], trajectory) for i in range(len(trajectory.t))]


def save_gif(states, config: ForagerWorldConfig, path, **frame_kwargs) -> Path:
    """Write a looping GIF with one frame per env step, at (close to) real simulated speed.

    At 15 steps/s each frame should last 67 ms; GIF can only store 70 ms, so the video runs
    about 5% slow.
    """
    frames = [Image.fromarray(render_frame(s, config, **frame_kwargs)) for s in unstack(states)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # GIF stores whole hundredths of a second and Pillow truncates, so round to the nearest 10 ms
    # ourselves (67 ms -> 70 ms) rather than letting it fall to 60 ms.
    frame_ms = round(1000.0 / steps_per_second(config), -1)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
    return path


def _demo(path: str, n_steps: int = 120) -> Path:
    """The block-001 scene (a dropped ball, balls thrown at both walls and upward, a spinning box),
    now with the agent's body standing in it (block 002), holding its neutral posture."""
    from jax2d.scene import add_circle_to_scene, add_rectangle_to_scene

    from .world import make_engine, reset, step

    config = ForagerWorldConfig(num_polygons=ForagerWorldConfig().num_polygons + 1)  # + the box
    static, engine = config.static_sim_params(), make_engine(config)
    state, _ = reset(jax.random.PRNGKey(0), config)
    sim = state.sim
    for pos, vel in [((8, 5), (0, 0)), ((20, 1), (12, 3)), ((6, 1), (-12, 3)), ((15, 1), (2, 13))]:
        sim, _ = add_circle_to_scene(sim, static, jnp.array(pos, float), 0.5, velocity=jnp.array(vel, float))
    sim, _ = add_rectangle_to_scene(sim, static, jnp.array([12.0, 6.0]), jnp.ones(2), angular_velocity=4.0)
    state = state.replace(sim=sim)
    action = jnp.zeros(NUM_ACTIONS)

    def body(st, _):
        st, _, _, _ = step(st, action, engine, config)
        return st, st

    _, trajectory = jax.jit(lambda st: jax.lax.scan(body, st, None, length=n_steps))(state)
    return save_gif([state] + unstack(trajectory), config, path)


if __name__ == "__main__":
    print(_demo(sys.argv[1] if len(sys.argv) > 1 else "videos/demo.gif"))
