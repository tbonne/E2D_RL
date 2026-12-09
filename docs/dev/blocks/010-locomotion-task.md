# Block 010: Locomotion learnability task (temporary reward, senses and episodes)

**Status:** accepted (2026-12-08; brief approved 2026-12-08)
**Files:** `e2d_rl/learnability/__init__.py`, `e2d_rl/learnability/locomotion.py`, `tests/test_learnability_locomotion.py`
**Decisions:** D-006 (open: the task wraps one world), D-008 (the env's `step` still returns no reward; the reward lives in the removable task) · **Assumptions:** A-008 (approved: temporary hand-coded reward), A-010, A-012–A-015, A-016 and A-017 (new; approved by the lead 2026-12-08)

**Split.** The roadmap's block 010 ("a simple learner makes the 002 body move forward within one lifetime") is about 350 lines of code, so this brief proposes three blocks (added to `ROADMAP.md`):
- **010 (this brief):** the *task*: a temporary forward-distance reward, temporary senses, episodes within a lifetime, and baseline numbers for a do-nothing and a random agent.
- **014:** the *learner*: a minimal single-agent actor-critic (PPO) that learns from one stream of experience. Tested on a toy task, not on the bird.
- **015:** the *check*: run 014 on the 010 task on the GPU workstation, plot forward speed over the lifetime against the 010 baselines, make a video, and report whether the body is learnable.

---

## Brief

**Goal.** Wrap ForagerWorld in a temporary "learn to walk forward" task that a learner can call step by step: it adds a forward-distance reward, a proprioceptive observation and episode resets, and it measures how far a do-nothing agent and a random agent travel, so block 015 has a bar to beat.

**Why.** M1 asks whether the 002 body can be learned within a lifetime before foraging, predation and evolution are built on top of it. A learner needs three things the world deliberately doesn't give: a reward (in E2D it comes from the inherited reward network, which doesn't exist until M3), observations (block 005 hasn't chosen the senses), and a way round the walls (a bird that learns to walk reaches a wall within a minute). This block supplies all three, *outside* the environment, in one package that can be deleted when the checks are done. E2D rules it touches:
- *Inherited reward function:* the hand-coded reward is allowed only for this check (A-008, approved). It lives in `e2d_rl/learnability/`, which nothing in `envs/`, `bodies/` or later evolution code may import; a test checks this. `ForagerWorld.step` stays reward-free.
- *Each agent learns independently:* the task wraps one world for one agent. Batching (for 015's repeated runs) is a `vmap` over independent tasks; no experience is pooled.
- *Ecological plausibility:* the temporary senses and the episode resets are not ForagerWorld's final design; each is recorded as a proposed assumption (A-016, A-017) so it doesn't quietly become one.

**Inputs → outputs.**
- `LocomotionConfig` — frozen dataclass (static under `jit`): `episode_steps` (1000, ≈ 67 s at 15 Hz, A-010), `wall_margin` (2.0 body lengths), `fall_height` (0.4: torso centre below this counts as fallen; logged only).
- `TaskState` — `flax.struct` dataclass: `world: ForagerWorldState`, `prev_action: (5,)`, `episode_t: int32`, `key`.
- `proprioception(world, prev_action) -> (20,)` float32. In order: the five joint angles (`biped.joint_angles`), the five joint angular velocities, torso tilt, torso angular velocity, torso velocity (x, y), torso height above the ground, and the previous action (5). No absolute x position, so the policy can't tell where it is in the world.
- `forward_reward(world_before, world_after) -> scalar` — the torso's change in x during one env step, in body lengths. Positive means the way the head faces.
- `task_reset(key, world_config, task_config) -> (TaskState, obs)` — calls `foragerworld.reset`, sets `prev_action` to zeros.
- `task_step(task_state, action, engine, world_config, task_config) -> (TaskState, obs, reward, episode_done, info)` — clips the action to [−1, 1], calls `foragerworld.step`, computes the reward and observation. If the episode ends (`episode_steps` reached, or the torso is within `wall_margin` of either wall), it resets the world in place (gymnax-style auto-reset) with a fresh key from `TaskState.key`, and `obs` is the first observation of the new episode. `info` holds `forward_distance` (= the reward, kept separately so 015's logs don't depend on the reward's name), `torso_x`, `torso_height`, `fallen` (bool) and `hit_wall` (bool).
- `run_lifetime(policy_fn, key, n_steps, engine, world_config, task_config) -> dict of (n_steps,) arrays` — runs any `policy_fn(key, obs) -> action` for `n_steps` with `lax.scan` and returns the per-step `info` plus the reward and `episode_done`. Used here for baselines and in 015 for evaluation.
- `zero_policy`, `random_policy` — the two baselines (all-zero action; uniform in [−1, 1]⁵ each step).

**Design choices.**
- **A separate, deletable `e2d_rl/learnability/` package, not a reward option inside `world.py`.** A-008 asks for a "separate, clearly marked module". Rejected: a `reward_fn` argument on `ForagerWorld.step`, which would put a reward path into the environment that D-008 says must not exist. The package docstring opens with a warning that it is temporary and must never be used in evolution runs.
- **Reward = forward displacement of the torso per step, nothing else.** It is the plainest reading of "move forward" and the hardest to game. Rejected for now: adding an upright bonus, an energy cost or a fall penalty. Each helps learning in standard locomotion benchmarks but makes "learnable" mean "learnable with shaping we chose". If 015 shows plain distance is too hard, shaping (or rhythm generators, see Later) can be added then, as its own decision.
- **Temporary senses inside the task, not a first version of block 005.** The check needs observations now, but which senses the bird has is 005's biological choice. Rejected: building `observe` in `world.py` early, which would pre-empt 005. The senses chosen here are generous (proprioception, a sense of tilt, a sense of its own velocity, and the previous action, which the manuscript also feeds the policy), so the check tests the body and the learner rather than a sensory bottleneck (A-016).
- **Episodes inside the lifetime, reset at the walls and every `episode_steps`.** A walking bird reaches a wall in about a minute. Rejected: a much wider world (a bird walking at 1 body length/s for 200,000 steps covers ~13,000 body lengths, where float32 contact maths gets coarse, and it changes the approved world size A-009); and teleporting the bird back while it moves (breaks its physics state). Periodic resets also stop one early fall from wasting the rest of the run. **A fall does not end an episode**: the real lifetime will have no resets, so the bird must learn to stand back up or lose the rest of the episode (A-017). Whether to also reset on falls is question 3.
- **Auto-reset inside `task_step`, not left to the learner.** Keeps 014's learner generic (it only sees `episode_done`), and `run_lifetime` stays one `lax.scan`.
- **No x position in the observation.** With x, a policy could learn a position-specific trick rather than a gait. Rejected: giving it x for symmetry with later foraging, which is 005's call.

**Biological assumptions.** (added to `ASSUMPTIONS.md` as `proposed`)
- **A-016 (temporary, for learnability checks only):** the bird senses its joint angles and joint angular velocities (proprioception), the tilt and turning rate of its torso (vestibular sense), its own velocity (stands in for vestibular and optic-flow self-motion cues), the height of its torso above the ground, and its own previous action (efference copy). It has no vision and doesn't know its position in the world. Block 005 replaces this.
- **A-017 (temporary, for learnability checks only):** within the check's lifetime, the bird is put back at a random place every 1000 steps (≈ 67 s) and whenever it comes within 2 body lengths of a wall. It is not put back when it falls. Real ForagerWorld lifetimes will have no such resets.

**Out of scope.**
- The learner (014) and running the check, curves and video (015).
- The real senses (005), the real lifetime length (007) and any energy cost of movement.
- Any reward shaping, rhythm generators (CPGs), or changes to the body or the physics.
- Changes to `world.py`: this block only calls the existing `reset` and `step`.

**Test plan** (`tests/test_learnability_locomotion.py`; rollouts kept short, ≤ 300 steps, because of the slow-test issue in block 013):

| Test | Behaviour it shows |
|---|---|
| `test_forward_reward_is_torso_displacement` | Moving the torso by +0.3 in x between two states gives a reward of +0.3; moving it backwards gives a negative reward; moving it only in y gives 0 |
| `test_proprioception_shape_and_contents` | The observation has shape (20,), is finite, its first five values equal `biped.joint_angles`, its last five equal the previous action, and it doesn't change when the whole world is shifted in x (no position leak) |
| `test_standing_bird_observation_is_near_rest` | After 45 steps of zero action, joint and torso velocities are close to 0 and torso height is close to the standing height |
| `test_env_step_stays_reward_free` | `foragerworld.step` still returns exactly `(state, obs, done, info)` with no reward key in `info` (A-008, D-008) |
| `test_episode_resets_after_episode_steps` | With `episode_steps=20`, `episode_done` is true at steps 20, 40, 60; after each, `episode_t` is 0, the body is standing again, and the new start position differs from the old one |
| `test_episode_resets_near_a_wall` | A task state whose body is shifted (by editing the state) to within `wall_margin` of the right wall sets `hit_wall` and `episode_done` on the next step, and the bird starts the next episode away from the wall |
| `test_fall_is_logged_but_does_not_reset` | A bird knocked over (strong random actions, or a tilted start) sets `fallen` but `episode_done` stays false until `episode_steps` |
| `test_baselines_run_and_do_not_walk` | `run_lifetime` with `zero_policy` and `random_policy` for 300 steps returns (300,) arrays; the zero policy moves the torso less than 0.5 body lengths in total, and the random policy's mean forward speed is near 0 (these numbers are printed for the walkthrough) |
| `test_task_works_under_jit_and_vmap` | Four independent tasks with different keys step under `jit(vmap(task_step))` with identical shapes and different trajectories |
| `test_nothing_outside_learnability_imports_it` | No module under `e2d_rl/` other than `e2d_rl/learnability/` imports `e2d_rl.learnability` (so the temporary reward can't leak into env or evolution code) |

The walkthrough will include a short video of one random-policy episode, showing the episode reset at a wall or at the episode end.

**Questions for the lead.**
1. **The split (010 task → 014 learner → 015 check).** Is this split right? 014 and 015 could be merged if you'd rather have one block that ends with the answer, at about 200 lines. Lead: Yes, the split is right.
2. **Lifetime budget for the check.** The manuscript leaves the lifetime as "X steps". The check needs a number. I propose to have 015 train for up to **200,000 steps (≈ 3.7 simulated hours at 15 Hz)** and report the learning curve, so we see *when* walking appears, not only whether. Real plover chicks walk within hours of hatching, so a few hours is not unreasonable, but this number will later have to fit the evolution budget (100 agents × 100 generations × 1000 runs). Is 200k the right order, or should the check use a shorter budget closer to what evolution can afford? Lead: Yes, 200k is a good choice.
3. **Reset on falls (A-017).** I propose *not* resetting when the bird falls, because the real lifetime won't, so getting up is part of what must be learned. The cost is that early learning may waste many episodes lying down. Do you agree, or should falls end an episode for this check? Lead: Yes, resets in the test are ok. Clarified by the lead (2026-12-08): a fall is logged but does not reset the episode.
4. **Senses (A-016).** Are you comfortable giving the bird a direct sense of its own velocity for this check? It makes learning easier; the alternative is to leave velocity out and let the learner infer it from joint velocities and tilt. Lead: Yes, let's assume the bird does have a sense of its own velocity.
5. **What counts as "learnable" (for 015, but worth fixing before we look at results).** My proposal: over the last 10% of the budget, the learned policy's mean forward speed is at least 0.2 body lengths/s (≈ 3.6 cm/s for a real plover, a slow walk) and at least 5× the random baseline, in at least 3 of 5 seeds. Would you set the bar differently? Lead: 3.6 cm/s is an ok benchmark.

---

## Walkthrough

**Reading order.**
1. **`e2d_rl/learnability/__init__.py`.** Only a docstring: this package is temporary, holds hand-coded rewards (A-008), must never be used in evolution runs, and is deleted after the M1 checks.
2. **`locomotion.py`, module docstring, `OBS_SIZE`, `LocomotionConfig`.** The three things the task adds (reward, senses, episodes) and where each assumption sits. `LocomotionConfig` holds `episode_steps` (1000), `wall_margin` (2.0) and `fall_height` (0.4); it is frozen, so it is a static `jit` argument.
3. **`TaskState`.** The world state plus what the task alone needs: the previous action (fed back as a sense), the step count since the last reset, and a key for new start positions.
4. **`_torso`, `joint_velocities`, `proprioception`.** The 20 senses (A-016) in a fixed order: joint angles (0–4), joint angular velocities (5–9), torso tilt (10), turn rate (11), torso velocity x, y (12–13), torso height (14), previous action (15–19). There is no x position.
5. **`forward_reward`.** The torso's change in x over one env step. That is the whole reward.
6. **`task_reset`, `task_step`.** `task_step` clips the action, steps the world, computes the reward, checks the wall and the episode clock, logs `fallen`, and resets the world if the episode is over. A fall alone never ends an episode (A-017, confirmed by the lead).
7. **`zero_policy`, `random_policy`, `run_lifetime`.** The two baselines, and a `lax.scan` that runs any `policy_fn(key, obs)` and returns every per-step log. Block 015 will use `run_lifetime` to evaluate the learned policy.
8. **`tests/test_learnability_locomotion.py`.**

**Key lines.**
- `state = jax.lax.cond(done, lambda: task_reset(state.key, ...)[0], lambda: continued)`: the auto-reset. For one agent the world is only rebuilt when an episode ends. Under `vmap`, JAX turns `cond` into "compute both, select", which is still correct but rebuilds a world every step. For 015's single-agent runs that cost doesn't arise.
- `return state, proprioception(state.world, state.prev_action), reward, done, info`: the observation comes from the state **after** a possible reset (the new episode's first view, with `prev_action` zeros), but `reward` and `info` describe the step that just happened. A learner must not credit that reward to the new episode; 014 will use `done` to cut the return there.
- `key=state.key` in `continued`, and `task_reset(state.key, ...)` splits it: the task key only advances at a reset, so each episode gets a fresh start position (A-014) while an unfinished episode never touches randomness.
- `ang_vel[sim.joint.b_index[j]] - ang_vel[sim.joint.a_index[j]]`: Jax2D joints index shapes globally (polygons, then circles), so the polygon and circle arrays are joined first, as `biped.joint_angles` does for angles.
- `"forward_distance": reward`: duplicated on purpose. If 015 ever tries a shaped reward, logs of distance stay comparable.
- `jnp.clip(action, -1.0, 1.0)` before storing `prev_action`: the sense of the previous action reports what the body was asked to do, not an out-of-range raw output from the learner.

**See it run.**
```python
import jax
from e2d_rl.envs.foragerworld import ForagerWorldConfig, make_engine
from e2d_rl.learnability import locomotion as loco

config = ForagerWorldConfig(); engine = make_engine(config)
logs = jax.jit(lambda k: loco.run_lifetime(loco.random_policy, k, 300, engine, config))(jax.random.PRNGKey(4))
print(logs["forward_distance"].sum(), logs["fallen"].mean(), logs["episode_done"].sum())
```
Baselines from `test_baselines_run_and_do_not_walk` (300 steps = 20 simulated seconds, run with `pytest -s`):
```
zero policy: +0.022 body lengths in 20 s (+0.0011 BL/s)
random policy: +0.337 body lengths in 20 s (+0.0168 BL/s)
```
The random agent is about 12× below the 0.2 body lengths/s bar the lead accepted for block 015. These are single 20 s runs; 015 should measure the baselines over the same budget and seeds as the learner.

**Video.** `/data/tyler/data/E2D_RL/videos/010-locomotion-task.gif` (225 steps, 15 s; random policy, with `episode_steps=75` so the resets are visible; made by a scratch script, not saved in the repo). What to look for:
- **0–5 s (episode 1, starts near x = 8):** random target angles. The bird lurches and pitches forward onto its head by about step 40 (`fallen` first true at step 41), then stays down, twitching. This is what the learner starts from.
- **At 5 s and 10 s:** the episode clock runs out, and the bird reappears standing at a new place (near x = 10, then elsewhere), with the step counter back at 0 (the counter in the corner is the world's own step count, which restarts at each reset).
- **Episodes 2 and 3:** again it falls within 1–3 s (steps 17 and 40). Net distance per episode: +0.25, +0.27, −0.80 body lengths.
- No wall reset happens: a random bird never gets near a wall. That path is checked by `test_episode_resets_near_a_wall` instead.

**How the tests show it works** (`tests/test_learnability_locomotion.py`; 10 tests, ~4 min on their own; the full suite of 44 passes in ~11 min):

| Test | Behaviour checked |
|---|---|
| `test_forward_reward_is_torso_displacement` | Shifting the body by +0.3 or −0.3 in x gives a reward of ±0.3; lifting the torso in y gives 0 |
| `test_proprioception_shape_and_contents` | Shape (20,), finite; the first five values are `biped.joint_angles`, the last five the previous action; shifting the body 5 units in x doesn't change the observation (no position leak) |
| `test_standing_bird_observation_is_near_rest` | After 3 s at zero action, joint and torso velocities are below 0.2 and torso height is within 0.1 of the standing height (0.88) |
| `test_env_step_stays_reward_free` | `foragerworld.step` still returns four values and no `reward` key in `info` |
| `test_episode_resets_after_episode_steps` | With `episode_steps=20`, `done` is true at exactly steps 20, 40, 60; after each, `episode_t` is 0, the first observation is a standing bird at rest, and each of the three episodes starts at a different x |
| `test_episode_resets_near_a_wall` | A bird shifted to 1.5 units from the right wall sets `hit_wall` and `done` on its next step and restarts more than 2 units from both walls with `episode_t = 0` |
| `test_fall_is_logged_but_does_not_reset` | 300 steps of random actions (key 3) knock the bird over (`fallen` true at some step), without a wall hit, and `done` stays false throughout |
| `test_baselines_run_and_do_not_walk` | `run_lifetime` gives (300,) logs for both baselines; the zero policy moves less than 0.5 body lengths, and the random policy's mean speed is below 0.2 body lengths/s |
| `test_task_works_under_jit_and_vmap` | Four tasks with different keys reset and step under `jit(vmap(...))` with batched shapes, and their worlds differ |
| `test_nothing_outside_learnability_imports_it` | No file under `e2d_rl/` outside `learnability/` mentions `learnability` |

**E2D rules check.**
- **Inherited reward function:** the hand-coded reward exists only in `e2d_rl/learnability/`, under A-008 (approved). `ForagerWorld.step` still returns no reward (tested), and a test fails if env, body or later evolution code imports the package ✔.
- **Independent learning / ecological plausibility:** the task wraps one world for one agent, and batching is a `vmap` over independent tasks with their own keys, so no state or experience is shared ✔. The generous senses (A-016) and the resets (A-017) are not ForagerWorld's design; both are recorded as proposed assumptions, limited to learnability checks.
- **Environment-driven selection, Darwinian inheritance, indirect encoding, grown networks:** not touched. Nothing here is read by selection or passed to offspring.

**Differences from the brief.**
1. **Auto-reset uses `lax.cond`** instead of computing a fresh world on every step and selecting one. It gives the same result, but a single agent's 200k-step run in 015 doesn't rebuild the world each step.
2. **The wall-reset test shifts the body by editing the state** (as the brief's test plan was revised to say before the build), rather than choosing a spawn key.
3. **The import test checks for the word `learnability` in source files**, not parsed imports. It is simpler and stricter: even a comment mentioning the package outside it would fail the test.

**Open questions.**
1. **A-016 and A-017:** resolved, approved by the lead (2026-12-08).
2. **Test time is growing.** The suite is now ~11 min on this machine. Block 013 (a `slow` marker) could come before 014, which will add training tests. **Lead (2026-12-08):** move 013 before 014.
3. **`test_fall_is_logged_but_does_not_reset` depends on one random seed** (key 3) knocking the bird over within 300 steps. If a later body change makes the bird steadier, the test will need a new key or a stronger push. **Lead (2026-12-08):** fine for now.
