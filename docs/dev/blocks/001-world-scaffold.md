# Block 001: World scaffold

> **Renamed in block 011:** NestWorld is now ForagerWorld (`e2d_rl/envs/foragerworld`).


**Status:** accepted (2026-12-07; brief approved 2026-12-07)
**Files:** `e2d_rl/envs/nestworld/__init__.py`, `e2d_rl/envs/nestworld/world.py`, `tests/test_nestworld_world.py`
**Decisions:** D-002, D-006 (open; this block must stay layout-agnostic) · **Assumptions:** A-008, A-009, A-010, A-011 (A-009 to A-011 new, approved 2026-12-07)

---

## Brief

**Goal.** A minimal NestWorld: a Jax2D scene with gravity, a flat static ground and two side walls, plus pure-function `reset` and `step` that advance the physics. The world is wide enough that an agent will later have to leave its nest area to find food. No agent, food, real observations or reward yet. Later M1 blocks add those on top of this.

**Why.** Every later M1 block (body, digging, pebbles, senses, nest summary, egg laying) needs one agreed world state and one way to advance it. Getting the API shape right now, while it is small, keeps later blocks from each inventing their own. E2D rules it touches:
- *Each agent learns independently / ecological plausibility:* the API works on **one world**, with no population inside it. The population is a `vmap` over worlds, so nothing is shared across individuals by construction.
- *Inherited reward function:* `step` returns **no reward**, now or later. The reward is always computed on the agent's side from its observations and actions: by its own grown reward function (M3), or, during M1 testing, by the clearly marked hand-coded food reward (block 008, A-008). Events such as "food eaten" travel in `info`, so the test reward and logging can read them without a reward slot in the environment.
- *D-006 (open):* slot counts are config values, not constants, so one world can later hold one agent or a small group without changing this code.

**Inputs → outputs.**
- `NestWorldConfig` — a frozen, hashable dataclass, passed as a static argument under `jit`. Fields:
  - slot counts: `num_polygons`, `num_circles`, `num_joints`, `num_thrusters` (fixed array sizes; Jax2D needs static shapes)
  - `world_width` (default 30 units), `ground_height` (world units, see A-009). Jax2D clips positions to ±`clip_position` (default 15), so the config raises `clip_position` to cover the whole width and passes its own `SimParams` to the engine.
  - `gravity` (default `-9.81`, A-009)
  - `physics_substeps` (Jax2D steps per env step; default 4, giving 15 env steps per simulated second at Jax2D's `dt = 1/60`, A-010)
  - `max_steps` (a placeholder lifetime length; the real lifetime is set in block 007)
  - and two index constants, `GROUND_SLOT` and the wall slots, so later blocks know which polygon slots are taken.
- `NestWorldState` — a `flax.struct` dataclass holding `sim: SimState` (Jax2D), `t: int32` (env step count) and `key: PRNGKey` (kept for later blocks that randomise the world, e.g. substrate or pebble placement).
- `make_engine(config) -> PhysicsEngine` — built once, outside `jit`.
- `reset(key, config) -> (NestWorldState, obs)` — empty scene: ground and walls active and static (infinite mass), every other slot inactive.
- `step(state, action, engine, config) -> (NestWorldState, obs, done, info)`
  - `action`: the raw Jax2D control vector, shape `(num_joints + num_thrusters,)`. Block 002 will map the agent's actions onto it; here it is passed straight through.
  - runs `physics_substeps` Jax2D steps in a `lax.scan`, increments `t`, and returns `done = t >= max_steps` (a bool scalar).
  - `obs` comes from `observe(state, config)`. In this block it is a placeholder: an empty float array of shape `(0,)`. Block 005 fills it in.
  - `info` is a dict of per-step events and diagnostics. Empty in this block; block 007 adds e.g. `food_eaten`. It is never read by evolution as a fitness signal, and never holds a reward.
- All of it is `jit`- and `vmap`-able over a batch of keys/states.

**Design choices.**
- **Pure functions over an explicit state, gymnax style.** Rejected: a stateful Python env class (`env.step(a)` mutating `self`). It can't be `vmap`ped and hides state from `jit`.
- **`step` returns `(state, obs, done, info)`: the Gym tuple without `reward`.** The return shape is fixed now, so later blocks don't change it. `observe` is a separate function, so the senses (block 005) can be reviewed as a biological choice on their own. Rejected: (a) including `reward`, because in E2D the reward belongs to the agent, not the world; a reward slot invites hand-coded rewards inside the env. (b) Returning only `(state, done)` (the first draft), which would have meant changing the signature in blocks 005 and 007.
- **One flat static ground polygon** now; block 003 replaces it with diggable blocks. Rejected: building diggable blocks here, because that is block 003's one concept.
- **Side walls, no ceiling** (approved by the lead). Walls stop bodies leaving the world. Rejected: open edges with episode termination when leaving (punishes exploring the edge in a way that has no biological meaning), and wrap-around (Jax2D doesn't support it).
- **A wide world (default 30 body lengths).** It has to be wide enough that food near the nest runs out and the agent must travel to find more (A-011). The width is a config value, so block 007 can tune it once food depletion exists. Cost note: width is cheap only if the ground stays a few large polygons. Step cost grows with the square of the slot count, so block 003 should use fine diggable blocks only where digging can happen, not along the whole width (added to the roadmap).
- **Our own scene builder** (`add_rectangle_to_scene` with `fixated=True` for ground and walls) instead of Jax2D's `create_empty_sim` floor and walls. `create_empty_sim` puts its walls at a fixed `scene_size` with a ceiling; we want the width to come from config and no ceiling. We still start from `create_empty_sim(add_floor=False, add_walls_and_ceiling=False)` to get correctly sized empty slots.
- **Action repeat (`physics_substeps`) inside `step`.** Rejected: one physics step per env step. At 60 Hz, a lifetime would need many more agent decisions, which costs learning time and is a faster decision rate than the animal needs (A-010).

**Biological assumptions.**
- **A-009** (approved): the world is a flat, bounded strip of ground under Earth gravity, about 30 body lengths wide, so the agent must leave the nest area to forage.
- **A-010** (approved): the agent makes decisions at a fixed rate of 15 per simulated second.
- **A-011** (approved; built in block 007): food is relatively easy to find, but feeding depletes it around the nest, so getting more food means travelling away from the nest. This block only sets the world width to allow for it.

**Out of scope.**
- Agent body and action mapping (002), diggable ground (003), pebbles and grasping (004), observations (005), nest summary (006), lifetime, foraging and egg laying (007), any reward (008).
- Choosing the world layout (D-006) and real slot counts; the defaults here are small and will be revised by later blocks.
- Rendering or visualisation (add to the roadmap if wanted).

**Test plan** (`tests/test_nestworld_world.py`):

| Test | Behaviour it shows |
|---|---|
| `test_reset_has_static_ground_and_walls_only` | After `reset`, only the ground and wall slots are active, and they have zero inverse mass (immovable) |
| `test_dropped_object_falls_and_rests_on_ground` | A circle added above the ground falls (y decreases, gravity works) and comes to rest on top of the ground rather than passing through it |
| `test_walls_keep_objects_inside` | A circle thrown sideways at a wall stays within `[0, world_width]` |
| `test_step_counts_time_and_signals_done_at_max_steps` | `t` increments by one per `step`, and `done` becomes true exactly at `max_steps` |
| `test_step_returns_no_reward` | `step` returns exactly `(state, obs, done, info)`, with no reward anywhere (including in `info`), guarding the inherited-reward rule |
| `test_world_is_wider_than_jax2d_default_clip` | An object placed near the far wall (x ≈ 29) keeps its position, showing `clip_position` was raised to cover the whole width |
| `test_reset_and_step_work_under_jit_and_vmap` | A batch of worlds from different keys steps under `jit(vmap(...))`, and array shapes stay fixed across steps (population-ready, layout-agnostic) |
| `test_step_is_deterministic` | Same state and action give the same next state |

**Questions for the lead.**
All resolved (2026-12-07): walls are fine; the world must be wide enough to force travel for food; 15 decisions per second is reasonable; `step` returns `(state, obs, done, info)` with no reward; `reset` returns `(NestWorldState, obs)`; the default width of 30 body lengths is approved (still a config value, tunable in block 007); A-009, A-010 and A-011 are approved.

---

## Walkthrough

**Reading order** in `e2d_rl/envs/nestworld/world.py` (137 lines, 97 of them code):
1. **Module docstring.** The three rules the module keeps (one world per call, no reward, layout-agnostic slot counts) and the coordinate frame: x from 0 (left wall) to `world_width` (right wall), ground surface at y = 0.
2. **Slot constants.** `GROUND_SLOT = 0`, `LEFT_WALL_SLOT = 1`, `RIGHT_WALL_SLOT = 2`, `NUM_WORLD_POLYGONS = 3`. Later blocks add their shapes from slot 3 upwards. `WALL_THICKNESS` only stops bodies passing through a wall.
3. **`NestWorldConfig`.** A frozen dataclass of static settings. `clip_position` is a derived property. `static_sim_params()` and `sim_params()` turn the config into the two Jax2D parameter objects.
4. **`NestWorldState`.** The Jax2D `SimState`, the step count `t` and a PRNG key.
5. **`make_engine`.** Builds the Jax2D engine once, outside `jit`, because it precomputes the collision-pair tables in Python.
6. **`observe`.** A placeholder that returns an empty array; block 005 fills it in.
7. **`reset`.** Starts from an empty Jax2D scene and adds the ground and two walls as fixed (infinite-mass) rectangles, in slot order.
8. **`step`.** Holds the action for `physics_substeps` Jax2D steps in a `lax.scan`, adds one to `t`, and returns `(state, obs, done, info)`.

**Key lines.**
- `return self.world_width + 2 * WALL_THICKNESS` (`clip_position`). Jax2D silently clips every position to ±`clip_position`, which is 15 by default. Without this, anything past x = 15 would be snapped back to 15, and nothing would report an error.
- `num_static_fixated_polys=NUM_WORLD_POLYGONS`. Jax2D skips collision checks among the first N polygons. That is right only while those slots really are fixed. If block 003 replaces the ground with diggable blocks, it must keep this number in step with the slots that never move.
- `wall_h = g + config.clip_position`. The walls reach the top of the clipped region, so with no ceiling nothing can go over them.
- `jax.lax.scan(physics_step, ..., length=config.physics_substeps)`. `physics_substeps` sets the scan length, so `config` must be static under `jit`: use `partial(step, engine=engine, config=config)`, never pass it as a traced argument. The same goes for `engine`, which is a Python object.
- `done = state.t >= config.max_steps`. `t` is incremented first, so `done` is true on the step that reaches `max_steps`.
- The key is stored but not split or used yet. Later blocks that randomise the world should split it with `jax.random.split` and store the new key back in the state.

**See it run.** Drop a ball of radius 0.5 from y = 3 and watch it land:

```python
from functools import partial
import jax, jax.numpy as jnp
from jax2d.scene import add_circle_to_scene
from e2d_rl.envs.nestworld import NestWorldConfig, make_engine, reset, step

config = NestWorldConfig()
engine = make_engine(config)
jstep = jax.jit(partial(step, engine=engine, config=config))

state, obs = reset(jax.random.PRNGKey(0), config)
sim, _ = add_circle_to_scene(state.sim, config.static_sim_params(), jnp.array([10.0, 3.0]), 0.5)
state = state.replace(sim=sim)
action = jnp.zeros(config.num_joints + config.num_thrusters)
for i in range(46):
    state, obs, done, info = jstep(state, action)
    if i % 9 == 0 or i == 45:
        print(f"t={int(state.t):2d}  ball y={float(state.sim.circle.position[0, 1]):.3f}  done={bool(done)}")
```
```
t= 1  ball y=2.973  done=False
t=10  ball y=0.765  done=False
t=19  ball y=0.490  done=False
t=28  ball y=0.490  done=False
t=37  ball y=0.490  done=False
t=46  ball y=0.490  done=False
```
The ball lands in about 1.2 simulated seconds and rests at y = 0.49. The missing 0.01 is Jax2D's contact tolerance (`SimParams.slop = 0.01`), not the ball sinking.

**How the tests show it works** (`tests/test_nestworld_world.py`, 10 tests; the full suite of 18 passes in about 70 s on CPU):

| Test | Behaviour checked |
|---|---|
| `test_reset_has_static_ground_and_walls_only` | Only the ground and wall slots are active after `reset`; they have zero inverse mass and inertia; `t = 0`; `obs` has shape `(0,)` |
| `test_dropped_object_falls_and_rests_on_ground` | A circle falls after one step, then rests on the surface (y ≈ radius, vertical speed ≈ 0) rather than passing through it |
| `test_walls_keep_objects_inside` (run for both walls) | A circle thrown at 15 units/s toward a wall stays within `[0, world_width]` at every step |
| `test_step_counts_time_and_signals_done_at_max_steps` | `t` goes up by one per step; `done` is false until exactly `max_steps` |
| `test_step_returns_no_reward` | `step` returns exactly 4 things, `done` is a bool scalar, and no `info` key mentions a reward |
| `test_world_is_wider_than_jax2d_default_clip` | A circle at x = 29 stays at x = 29 (the default clip would have moved it to 15) |
| `test_reset_and_step_work_under_jit_and_vmap` | 8 worlds `reset` and `step` under `jit(vmap(...))`; shapes don't change; each world keeps its own key |
| `test_step_is_deterministic` | The same state and action give the same next state, leaf for leaf |

**E2D rules check.**
- **Independent learning / ecological plausibility** ✔. Each call works on one world, and a population is a `vmap` over worlds, so nothing is shared between individuals. The world is a flat, bounded strip under Earth gravity (A-009, approved).
- **Inherited reward function** ✔. `step` has no reward output, and a test guards this. `info` is reserved for events such as `food_eaten`.
- **Environment-driven selection** — not touched yet. Egg survival is wired in at block 007.
- **Darwinian inheritance, indirect encoding, grown networks** — not touched. The world holds no learned or inherited parameters.
- **D-006 (layout open)** ✔. Slot counts are config values; nothing assumes one agent per world.

**Differences from the brief.** None to signatures or design choices. Points the brief left open:
1. `ground_height` is the depth of the ground below the surface at y = 0 (default 2), which gives block 003 something to dig into.
2. `clip_position` is derived from the width rather than set on its own, so changing the width can never leave part of the world outside the clip.
3. Wall height is derived too: the walls reach the top of the clipped region. No `wall_height` setting was added.
4. Added `NUM_WORLD_POLYGONS` (where free slots start) and `WALL_THICKNESS = 1.0` (no biological meaning, so no assumption entry).
5. The ground and walls are registered with Jax2D as fixed shapes, which skips collision checks among them (see Key lines).
6. Default slot counts are small placeholders: 4 polygons, 4 circles, 1 joint, 1 thruster.

**Open questions.**
1. ~~Are walls as tall as the clipped region fine?~~ Resolved (2026-12-07): the lead accepts an effective ceiling of about 32 units.
2. Block 003 must keep `num_static_fixated_polys` in step with the slots that never move. Should that become a config value now, or wait for block 003?
