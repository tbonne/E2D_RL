# Block 002: Agent body and action space

**Status:** accepted (2026-12-08)
**Files:** `e2d_rl/bodies/__init__.py`, `e2d_rl/bodies/biped.py`, `e2d_rl/envs/foragerworld/world.py` (reset places a body, step maps actions, default slot counts), `tests/test_biped.py`, `tests/test_foragerworld_world.py` (action shape)
**Decisions:** D-002 (Jax2D), D-006 (open: body slots are placed from a given first free slot, so a world could later hold several) · **Assumptions:** A-009 (scale, see question 1), A-012, A-013, A-014 (new, approved 2026-12-07), A-015 (proposed 2026-12-08, added during the build)

---

## Brief

**Goal.** Give ForagerWorld one agent: a small side-on biped loosely shaped like a shorebird (torso, head on a neck, two two-segment legs with flat feet), built from Jax2D shapes and motorised joints, and an action space that maps the agent's actions onto those joints.

**Why.** Every later M1 block needs a body: digging (003) will be done by the feet, pebble grasping (004) by the beak, the senses (005) need a head to sense from, and foraging (007) needs locomotion. E2D rules it touches:
- *Ecological plausibility:* the body is the agent's only way to act on the world. It has no abstract "move to x" or "dig here" actions; it has to coordinate joints, as an animal does. The shape is a coarse stand-in for a plover (A-012).
- *Body dimensions as a future heritable trait:* in the manuscript's ant experiment, body dimensions are inherited with noise and their noise level is the main independent variable. So body dimensions live in a `BodyParams` pytree of **array** values (not Python constants), which can later be vmapped and mutated. Evolution itself is out of scope.
- *Each agent learns independently:* one body per agent, built into that agent's world slots. Nothing is shared.

**Inputs → outputs.**
- `BodyParams` — a `flax.struct` dataclass of float arrays, in body lengths: `torso_length` (1.0), `torso_height` (0.4), `head_radius` (0.15), `neck_length` (0.2), `thigh_length` (0.3), `shank_length` (0.3), `leg_width` (0.08), `foot_length` (0.3), `leg_density` (10, relative to the torso and head; A-015, added during the build), plus `motor_power` (1) and `stiffness` (20; gain of the posture controller below). Defaults are plover-inspired, not measured (A-012).
- `BodyLayout` — a frozen, static dataclass of slot indices: which polygon slots hold the torso, leg segments and feet, which circle slot holds the head, which joint slots hold the neck, hips and knees (motorised) and the ankles (fixed). `make_layout(first_polygon, first_circle, first_joint)` computes it in Python, so it is static under `jit`. Starting from a given first free slot keeps D-006 open (a second body would just start further on).
- `add_body(sim, static_params, layout, params, x) -> SimState` — builds the body standing on the ground at horizontal position `x`: torso, head, four leg segments and two flat feet. Five revolute motor joints with joint limits (neck, two hips, two knees) are the agent's actuators; each foot is attached to its shank by a **fixed** joint (no motor, no action). Recomputes `collision_matrix` so the body's own parts don't collide with each other but do collide with the ground, walls and other objects.
- `joint_angles(sim, layout) -> (5,)` — current relative angle of each body joint (proprioception for block 005; used here for the controller and tests).
- `to_controls(action, sim, layout, params, config) -> (num_joints + num_thrusters,)` — the action mapping (see design choices). `action` has shape `(5,)`, one value per joint in `[-1, 1]`, and is clipped.
- **Changes to `world.py`:**
  - `reset(key, config, params=BodyParams())` places one body at a random `x` drawn with the state's key (A-014), splitting the key so later blocks get fresh randomness.
  - `step(state, action, engine, config)` now takes the agent's `(5,)` action, maps it with `to_controls`, and recomputes the controls at every physics substep (the action itself is held for the whole env step, as before, A-010).
  - Default slot counts grow to fit one body: 3 world + 7 body polygons, 1 head circle (plus spare circles for tests), 7 joints (5 motorised, 2 fixed ankles).
  - `NUM_ACTIONS = 5` is exported.

**Design choices.**
- **Action = target joint angle (posture control), not raw motor speed.** Each action value sets a target angle within that joint's range (−1 = one limit, +1 = the other, 0 = a neutral standing posture). A simple proportional controller drives each Jax2D motor toward its target: `motor_action = clip(stiffness × (target − angle), −1, 1)`. Rejected: passing the action straight to the Jax2D motor. In Jax2D a motor action of 0 switches the motor **off**, so the joint goes limp and the bird collapses unless it learns to stand from scratch at every step. Posture control matches the idea that animals set muscle tone toward a posture (equilibrium-point control) and makes the M1 learnability check (008) feasible. This is a biological assumption (A-013).
- **A two-segment leg (thigh + shank) with hip and knee, plus a flat foot fixed to the shank.** The feet give a support base, so the body can stand without active balance: falls are rarer and early exploration starts from a stable stance, which matters because a fall doesn't end a lifetime and the learning budget is one lifetime. The feet are attached by fixed joints, so the action space stays at 5. Rejected: one-segment legs (cannot crouch or kick backwards, which scraping (003) and grasping (004) need); point feet (must balance actively, falls more); motorised ankles (7 actions, harder to learn, more than M1 needs). Cost: 2 more polygon slots.
- **Legs denser than the torso (added during the build, 2026-12-08; A-015).** With uniform density no motor setting kept the body standing: Jax2D limits a motor's strength by the rotational inertia of the lighter part it joins, and the thin thigh is ~200× lighter in rotation than the torso. The lead chose 10× leg density over a 4× smaller physics step (fragile, 4× the cost) and over letting the body fall. `leg_density` lives in `BodyParams`, so evolution could vary it later.
- **Head as a circle on a neck joint.** The head is where the beak grasps (004) and where the senses sit (005). A circle is one cheap slot. Rejected: a separate beak polygon (one more slot, not needed until 004 shows it is).
- **Body built from a slot offset (`BodyLayout`), not hard-coded slots.** Keeps D-006 open and lets tests find each part. Rejected: hard-coding body parts at slots 3–7.
- **`BodyParams` as traced arrays.** Rejected: Python floats in the config. Floats would make every body size a separate compile and could not be vmapped across a population with different bodies, which the manuscript's design needs.
- **The world module calls the body module, not the other way round.** The body knows nothing about ForagerWorld beyond its ground at y = 0, so a different world could reuse it.

**Biological assumptions.** (added to `ASSUMPTIONS.md` as `proposed`)
- **A-012:** the agent is a side-on biped loosely shaped like a shorebird: torso about 1 body length long, a head on a short neck, legs of two segments about 0.6 body lengths in total ending in flat feet fixed to the shank, five motorised joints with joint limits, uniform density. Proportions are plover-inspired, not measured; no wings.
- **A-013:** the agent controls its body by setting target joint angles (posture), which a proportional controller holds with limited motor power. A zero action means "hold the neutral posture", not "go limp".
- **A-014:** each agent starts its life at a random position along the ground, not at a natal site.

**Out of scope.**
- Digging (003), grasping with the beak (004), senses and proprioceptive observations (005; `joint_angles` exists but `observe` stays a placeholder), energy cost of movement (would need an assumption; for 007 or later), evolving body dimensions (later).
- The lead's two optional future directions (ROADMAP note): (1) prepared learning through how the body evolves, and (2) fixed networks between the body's raw signals and the RL algorithm. This block keeps both possible: `BodyParams` are arrays that evolution could vary, and the posture controller (A-013) is already a small fixed layer between the policy and the motors, which could later be inherited or evolved instead of hand-set.
- Tuning gait or checking that the body can walk well. This block checks that each joint does what its action asks and that the body stands; walking is for learning to find (008).

**Test plan** (`tests/test_biped.py`; existing world tests updated to the `(5,)` action):

| Test | Behaviour it shows |
|---|---|
| `test_body_spawns_standing_on_ground` | After `reset`, the seven body polygons and the head are active, the feet rest on the ground surface (y ≈ 0), and nothing starts inside the ground |
| `test_feet_are_fixed_to_shanks` | The ankle joints are active fixed joints, and the angle between each foot and its shank doesn't change under random actions |
| `test_body_parts_do_not_collide_with_each_other` | The collision matrix is false for every pair of body parts and true between each body part and the ground |
| `test_zero_action_holds_a_standing_posture` | With all-zero actions for 3 simulated seconds, the torso stays above a set height and roughly upright (posture control works; the body doesn't collapse) |
| `test_each_action_moves_its_own_joint` | Setting one action to +1 (others 0) moves that joint's angle toward its +1 limit, and setting it to −1 moves it the other way |
| `test_actions_are_clipped_and_joint_limits_hold` | An action of 10 behaves like 1, and joint angles stay within their limits under random actions |
| `test_random_actions_stay_physical` | 300 steps of random actions keep every position finite and the body inside the world |
| `test_spawn_position_depends_on_key_and_avoids_walls` | Different keys give different start positions, all at least a body length from each wall; the same key gives the same position |
| `test_body_params_vmap_over_different_bodies` | A batch of worlds with different `torso_length` and `thigh_length` resets and steps under `jit(vmap(...))` with identical array shapes, and the bodies really differ in size |

The walkthrough will include a video of the body standing, then moving under random actions.

**Questions for the lead.**
Resolved (2026-12-07): question 1 — option (a), keep gravity at 9.81 and note the slower time scale on A-009; question 4 — random start approved (A-014). Questions 2 and 3 — after comparing how each choice affects learning to walk, the lead chose two-segment legs **plus flat feet fixed to the shanks** (A-012, revised) and target-angle control (A-013). A locomotion learnability check is added as block 010, right after this block. Rhythm generators (CPGs) are a later objective, tied to prepared learning and fixed networks.

1. **Scale of gravity versus body size (affects approved A-009).** A-009 says one unit is about one body length, with gravity 9.81 units/s². For a plover-sized bird (body about 0.18 m), real gravity would be about 54 body lengths/s². With 9.81, the bird moves like a 1 m animal: falls and steps look about 2.4× slower than a real plover's. Options:
   - (a) keep 9.81 and accept a "large, slow" bird (the time scale is off, the shape of the problem is not);
   - (b) raise gravity to about 54 units/s² for true plover dynamics, which may need more physics substeps for stable contacts (slower simulation; I would check this in the build and report);
   - (c) keep 9.81 and say one unit is about 1 m, which makes the world 30 m wide and the bird large.

   I lean to (a) for M1, recorded as a note on A-009, and revisit if timing matters (e.g. predation tied to speed).
2. **Body plan (A-012).** Is a torso + head + two two-segment legs the right level of detail, or would you prefer something simpler (e.g. one-segment legs) or closer to a plover (e.g. feet)?
3. **Posture control (A-013).** Are you comfortable with actions as target angles? The alternative, raw motor commands, is closer to "learning from scratch" but likely too hard for the M1 learnability check.
4. **Random start position (A-014).** Is a random start fine, or should individuals start near a fixed or inherited place?

---

## Walkthrough

**Reading order.**
1. **`e2d_rl/bodies/biped.py`, module docstring and constants.** The body plan (A-012), posture control (A-013) and leg density (A-015) in a few lines. `NUM_POLYGONS, NUM_CIRCLES, NUM_JOINTS = 7, 1, 7` are the slots a world must reserve. `JOINT_NAMES` sets the action order (neck, back hip, back knee, front hip, front knee), and `JOINT_MIN`/`JOINT_MAX` set each joint's range.
2. **`BodyParams`.** Every body dimension, plus `leg_density` (10), `motor_power` (1) and `stiffness` (20). These are traced values, not Python constants, so a population of different bodies runs in one compiled function.
3. **`BodyLayout` and `make_layout`.** Which Jax2D slot holds which part, worked out in Python from the first free slot of each kind, so it is static under `jit`. It relies on Jax2D always filling the lowest free slot, and on `add_body` adding parts in the same order.
4. **`add_body`.** Builds the torso, then each leg (thigh, shank, foot, with the legs `leg_density` times denser), then the head. It then adds the joints: per leg a hip and knee (revolute, motorised, limited) and a fixed ankle, and finally the neck. All parts start at rotation 0, so every joint angle starts at 0, which is the neutral posture.
5. **`joint_angles`, `target_angles`, `to_controls`.** The posture controller: action → target angle (0 is neutral, ±1 are the joint's limits) → `clip(stiffness × (target − angle), −1, 1)` as the Jax2D motor command.
6. **`e2d_rl/envs/foragerworld/world.py`.**
   - `BODY_LAYOUT` puts the body right after the world's three polygons.
   - `reset` splits the key, draws a random `x` (A-014) and calls `add_body`. It stores the individual's `BodyParams` in `ForagerWorldState.body`.
   - `step` calls `to_controls` inside every physics substep.
7. **`tests/test_biped.py`,** then the updated world and renderer tests.

**Key lines.**
- `controls = biped.to_controls(action, sim, BODY_LAYOUT, state.body, num_controls)` is **inside** `physics_step`. The agent's action is held for the whole env step (A-010), but the controller reacts to the joint angles at every 1/60 s. If it were computed once per env step, the motors would push on stale errors and overshoot.
- `return jnp.where(a >= 0, a * JOINT_MAX, -a * JOINT_MIN)`: the knee's range is lopsided (−1.5 to +0.3), so +1 and −1 map to each limit separately rather than to `±max`.
- `params = jax.tree.map(lambda v: jnp.asarray(v, jnp.float32), params)` in `reset`. `BodyParams()` defaults are Python floats. Turning them into float32 arrays makes every state have the same leaf types, which `lax.scan` and `vmap` need.
- `key, spawn_key = jax.random.split(key)`: the spawn uses its own key, and the state keeps a fresh one for later blocks.
- `head_global = n_poly + layout.head`: Jax2D joints use a single global index with polygons first, so the head circle's index is offset by `num_polygons`.
- **Collision groups:** each `add_*_joint_to_scene` merges the collision groups of the two shapes it joins. After the last joint the whole body is one group, so the overlapping legs pass through each other but still hit the ground.

**See it run.**
```python
import jax, jax.numpy as jnp
from e2d_rl.envs.foragerworld import BODY_LAYOUT, NUM_ACTIONS, BodyParams, ForagerWorldConfig, make_engine, reset, step
from e2d_rl.bodies.biped import joint_angles

config = ForagerWorldConfig(); engine = make_engine(config)
state, obs = reset(jax.random.PRNGKey(1), config)              # bird near x = 12.5
for _ in range(45):                                            # 3 s holding the neutral posture
    state, obs, done, info = step(state, jnp.zeros(NUM_ACTIONS), engine, config)
print(state.sim.polygon.position[BODY_LAYOUT.torso], state.sim.polygon.rotation[BODY_LAYOUT.torso])
# torso still at y ≈ 0.87, rotation ≈ 0.07 rad: standing
print(joint_angles(state.sim, BODY_LAYOUT))                    # all close to 0

big_legs, _ = reset(jax.random.PRNGKey(1), config, BodyParams(thigh_length=0.4))   # a different body, same code
```

**Video.** `/data/tyler/data/E2D_RL/videos/002-biped.gif` (240 steps, 16 s; made by a scratch script, not saved in the repo). What to look for:
- **0–3 s:** zero action. The bird stands upright on its flat feet, with only a small forward lean as it settles.
- **3–11 s:** each joint in turn, +1 then −1 for 0.6 s each: neck, back hip, back knee, front hip, front knee. The neck nods both ways. A hip at +1 makes the bird crouch and tip. A hip or knee at −1 barely moves, because the other leg holds the body still and friction pins the foot (see open question 2).
- **11–12 s:** back to neutral.
- **12–16 s:** random actions. The bird lurches and ends up on its front: random flailing doesn't walk, which is expected.
- On the first frame the joint dots are drawn at the world origin rather than on the body, because Jax2D only computes joint positions once it steps. This is a quirk of the block 009 renderer, not of the body.

**How the tests show it works** (`tests/test_biped.py`; the full suite of 34 passes in about 7.5 min on CPU, up from 1.5 min because these tests compile several 300-step rollouts):

| Test | Behaviour checked |
|---|---|
| `test_body_spawns_standing_on_ground` | The seven body polygons and the head are active, the lowest vertex and both foot soles are at y = 0 (within 1e-4), so nothing starts inside the ground |
| `test_feet_are_fixed_to_shanks` | The ankles are active fixed joints, and after 60 steps of random actions each foot's rotation still matches its shank's (within 0.05 rad) |
| `test_body_parts_do_not_collide_with_each_other` | The collision matrix is false for every pair of body parts (head included) and true between each part and the ground |
| `test_zero_action_holds_a_standing_posture` | After 3 s at zero action the torso has dropped less than 0.1 and is tilted less than 0.15 rad |
| `test_each_action_moves_its_own_joint` | With gravity off, holding one action at +1 (or −1) for 1 s brings that joint within 0.1 rad of its upper (or lower) limit, for all five joints |
| `test_actions_are_clipped_and_joint_limits_hold` | An action of 10 gives exactly the same trajectory as 1. Under 300 steps of strong random actions, joints overshoot their limits by under 0.25 rad, and by more than 0.05 rad in under 5% of steps |
| `test_random_actions_stay_physical` | After 300 random steps every position is finite, the body is between the walls, and nothing is below the ground |
| `test_spawn_position_depends_on_key_and_avoids_walls` | 20 keys give 20 different starting positions, all at least `1 + torso_length` from each wall; the same key gives the same position |
| `test_body_params_vmap_over_different_bodies` | Four different bodies (torso and thigh lengths) reset and step under `jit(vmap(...))` with identical array shapes, and the torso widths match their `torso_length` |

Updated older tests: the world tests use the 5-value action, the "reset" test now expects exactly the world plus the body, and test balls use circle slot 1 and are placed clear of the bird. In the renderer tests, the test circle is checked in slot 1, and the inactive-slot test now plants a stale position in an inactive slot (the body uses every palette colour, so the old colour check no longer works).

**E2D rules check.**
- **Ecological plausibility / independent agents:** one body per world, built from its own slots. A population is a `vmap` over worlds, so no body, state or controller is shared ✔. The body only acts through its joints; there are no abstract "move" actions ✔. The heavy legs (A-015) are a known departure from a real plover, recorded as proposed.
- **Darwinian inheritance and indirect encoding:** not touched yet. `BodyParams` are traced arrays carried per individual in the state, so evolution can later vary them without learned weights coming into it ✔.
- **Inherited reward:** `step` still returns no reward ✔.
- **Grown networks, selection:** not touched.

**Differences from the brief.**
1. **Legs 10× denser than the torso (A-015, proposed), motor power 1, stiffness 20.** With uniform density no motor setting kept the body up: Jax2D limits a motor's strength by the rotational inertia of the lighter part it joins, and the thin thigh is ~200× lighter in rotation than the torso. The lead chose this option over a 4× smaller physics step and over letting the body fall. The brief's Inputs and Design choices sections are updated to match.
2. **`BodyParams` is stored in `ForagerWorldState.body`,** since the brief's `step(state, action, engine, config)` had no other way to reach `stiffness`. It also makes each individual carry its own body traits.
3. **`to_controls(action, sim, layout, params, num_controls)`** takes a control count, not the world config, so the body module stays independent of the world (as the brief's last design choice asks).
4. **Spawn margin:** the torso centre stays `1 + torso_length` from each wall, so the whole body, head included, is at least one body length clear (A-014).
5. **`test_each_action_moves_its_own_joint` runs with gravity off.** With the feet planted, a hip or knee at −1 barely moves (−0.04 rad) because the other leg and friction hold it, which mixes contact into a test meant to check the controller.
6. **The joint-limit test allows small, brief overshoot.** When the bird falls and its head hits the ground, the neck can pass its limit by ~0.19 rad for a step, because Jax2D's limits are soft.
7. **Outside the brief's file list:** the renderer demo (`render.py`) now uses the 5-value action and adds one polygon slot so its spinning box still fits, and `tests/test_foragerworld_render.py` is updated as described above. Both were needed because `reset` now always places a body.

**Open questions.**
Resolved by the lead (2026-12-08):
1. A-015 (legs 10× denser) is approved.
2. Wait and see whether block 010 struggles before bringing in rhythm generators.
3. Slow tests get a marker so they can be skipped locally. This is outside this block, so it is roadmap block 013.
