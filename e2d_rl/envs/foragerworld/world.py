"""ForagerWorld scaffold: a side-on Jax2D world with gravity, flat ground and side walls.

This is the base every later ForagerWorld block builds on (block 001). Block 002 adds one
agent: a shorebird-like biped (`e2d_rl/bodies/biped.py`) placed at reset and driven by the
agent's action in `step`. No food, observations or reward yet.

Design rules this module keeps (see CLAUDE.md and docs/dev/blocks/001-world-scaffold.md):
- One call works on ONE world. A population is a `jax.vmap` over worlds, so nothing is
  shared between individuals by construction.
- `step` never returns a reward. In E2D the reward is grown from the genome and computed on
  the agent's side; events that a reward or a logger may need travel in `info`.
- Slot counts are config values, so the open world-layout decision (D-006: one agent per
  world vs small groups) can be made later without changing this code.

Coordinates: x runs from 0 (left wall) to `world_width` (right wall); the ground surface is
at y = 0 and the ground extends `ground_height` below it. One unit is meant to be about one
body length (A-009).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from jax2d.engine import PhysicsEngine, create_empty_sim
from jax2d.scene import add_rectangle_to_scene
from jax2d.sim_state import SimParams, SimState, StaticSimParams

from e2d_rl.bodies import biped
from e2d_rl.bodies.biped import NUM_ACTIONS, BodyParams

# Polygon slots taken by the world itself. `reset` fills them in this order, so later blocks
# (body, pebbles, diggable ground) know which slots are free: everything from
# NUM_WORLD_POLYGONS upwards.
GROUND_SLOT = 0
LEFT_WALL_SLOT = 1
RIGHT_WALL_SLOT = 2
NUM_WORLD_POLYGONS = 3

# Wall thickness only has to stop bodies tunnelling through; it has no biological meaning.
WALL_THICKNESS = 1.0

# The agent's body takes the polygon slots right after the world's, the first circle slot (its
# head) and the first joint slots. Computed once in Python, so it is static under `jit`.
BODY_LAYOUT = biped.make_layout(first_polygon=NUM_WORLD_POLYGONS, first_circle=0, first_joint=0)


@dataclass(frozen=True)
class ForagerWorldConfig:
    """Static settings of one world. Frozen and hashable, so it can be a static `jit` argument."""

    # Slot counts: fixed array sizes, because Jax2D (and JAX) need static shapes.
    # Defaults fit the world plus one body; the spare circles are for tests and demos.
    num_polygons: int = NUM_WORLD_POLYGONS + biped.NUM_POLYGONS
    num_circles: int = biped.NUM_CIRCLES + 4
    num_joints: int = biped.NUM_JOINTS
    num_thrusters: int = 1  # unused; Jax2D needs at least one slot

    world_width: float = 30.0  # A-009: wide enough that the agent must travel to forage (A-011)
    ground_height: float = 2.0  # depth of ground below the surface; block 003 digs into it
    gravity: float = -9.81  # A-009: Earth gravity, units of body lengths / s^2
    physics_substeps: int = 4  # A-010: 4 x (1/60 s) = 15 decisions per simulated second
    max_steps: int = 1000  # placeholder lifetime; block 007 sets the real one

    @property
    def clip_position(self) -> float:
        # Jax2D clips every position to [-clip_position, clip_position] (default 15). Our world
        # spans [0, world_width] plus the walls, so the clip must reach past the right wall.
        return self.world_width + 2 * WALL_THICKNESS

    def static_sim_params(self) -> StaticSimParams:
        return StaticSimParams(
            num_polygons=self.num_polygons,
            num_circles=self.num_circles,
            num_joints=self.num_joints,
            num_thrusters=self.num_thrusters,
            max_polygon_vertices=4,
            # Ground and walls never move, so Jax2D can skip collisions among them.
            num_static_fixated_polys=NUM_WORLD_POLYGONS,
        )

    def sim_params(self) -> SimParams:
        return SimParams(clip_position=self.clip_position)


@struct.dataclass
class ForagerWorldState:
    sim: SimState  # the Jax2D physics state
    t: jnp.ndarray  # int32 scalar: env steps taken this lifetime
    key: jnp.ndarray  # PRNG key, kept for later blocks that randomise the world
    body: BodyParams  # this individual's body dimensions and motor settings (a future heritable trait)


def make_engine(config: ForagerWorldConfig) -> PhysicsEngine:
    """Build the Jax2D engine once, outside `jit` (it precomputes collision-pair tables)."""
    assert config.num_polygons >= NUM_WORLD_POLYGONS + biped.NUM_POLYGONS, "need slots for world + body"
    assert config.num_circles >= biped.NUM_CIRCLES and config.num_joints >= biped.NUM_JOINTS
    return PhysicsEngine(config.static_sim_params())


def observe(state: ForagerWorldState, config: ForagerWorldConfig) -> jnp.ndarray:
    """What the agent senses. Placeholder until block 005, which chooses the senses."""
    return jnp.zeros((0,), dtype=jnp.float32)


def reset(
    key: jnp.ndarray, config: ForagerWorldConfig, params: BodyParams = BodyParams()
) -> tuple[ForagerWorldState, jnp.ndarray]:
    """Ground, two walls and one agent body standing at a random place; other slots inactive."""
    static = config.static_sim_params()
    # Start from Jax2D's empty scene for correctly sized slots, but build our own floor and
    # walls: Jax2D's are tied to a fixed scene size and include a ceiling, which we don't want.
    sim = create_empty_sim(static, add_floor=False, add_walls_and_ceiling=False)
    sim = sim.replace(gravity=jnp.array([0.0, config.gravity]))

    w, g, wt = config.world_width, config.ground_height, WALL_THICKNESS
    # Walls rise to the top of the clipped region, so nothing can get over them.
    wall_h = g + config.clip_position
    wall_y = -g + wall_h / 2
    # (centre, size) of each world polygon, in slot order.
    pieces = [
        ((w / 2, -g / 2), (w + 2 * wt, g)),  # GROUND_SLOT: spans under both walls
        ((-wt / 2, wall_y), (wt, wall_h)),  # LEFT_WALL_SLOT: inner face at x = 0
        ((w + wt / 2, wall_y), (wt, wall_h)),  # RIGHT_WALL_SLOT: inner face at x = world_width
    ]
    for centre, size in pieces:
        sim, _ = add_rectangle_to_scene(sim, static, jnp.array(centre), jnp.array(size), fixated=True)

    # A-014: each lifetime starts at a random place, with no natal site. The torso centre is kept
    # 1 body length plus a torso length from each wall, so the whole body (head included) is at
    # least 1 body length clear. A split key keeps fresh randomness for later blocks.
    params = jax.tree.map(lambda v: jnp.asarray(v, jnp.float32), params)  # same leaf types every call
    key, spawn_key = jax.random.split(key)
    margin = 1.0 + params.torso_length
    x = jax.random.uniform(spawn_key, minval=margin, maxval=w - margin)
    sim = biped.add_body(sim, static, BODY_LAYOUT, params, x)

    state = ForagerWorldState(sim=sim, t=jnp.int32(0), key=key, body=params)
    return state, observe(state, config)


def step(
    state: ForagerWorldState, action: jnp.ndarray, engine: PhysicsEngine, config: ForagerWorldConfig
) -> tuple[ForagerWorldState, jnp.ndarray, jnp.ndarray, dict]:
    """Advance one env step. Returns (state, obs, done, info) and deliberately no reward.

    `action` is the agent's (NUM_ACTIONS,) vector in [-1, 1], one target angle per body joint
    (A-013). It is held for `physics_substeps` physics steps (action repeat, A-010).
    """
    params = config.sim_params()
    num_controls = config.num_joints + config.num_thrusters

    def physics_step(sim, _):
        # The posture controller is recomputed at every physics step, so the motors react to the
        # joint angles as they change; only the agent's choice of targets is held (A-010).
        controls = biped.to_controls(action, sim, BODY_LAYOUT, state.body, num_controls)
        sim, _ = engine.step(sim, params, controls)
        return sim, None

    sim, _ = jax.lax.scan(physics_step, state.sim, None, length=config.physics_substeps)
    state = state.replace(sim=sim, t=state.t + 1)
    done = state.t >= config.max_steps
    info = {}  # per-step events (e.g. food_eaten, block 007); never a reward or fitness
    return state, observe(state, config), done, info
