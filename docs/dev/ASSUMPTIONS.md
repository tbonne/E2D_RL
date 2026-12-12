# Ecological and biological assumptions

Every assumption about the ecological or biological validity of the agents or their world is listed here. Claude may **propose** entries. Only the project lead can mark one `approved` or `rejected`, and only by saying so explicitly.

Status values: `proposed` · `approved` · `rejected` · `superseded`

---

### A-001: Nest-material lightness trade-off (piping plover)
- **Status:** proposed
- **Assumption:** lighter nest material keeps the egg cooler by reflecting sunlight. But material that contrasts with the substrate makes the nest easier for predators to find. So the best material is of intermediate lightness.
- **Source:** Mayer et al. 2009, *Oecologia* 159:893.
- **In code:** `e2d_rl/envs/egg_model.py`, in `predation_probability` and `egg_temperature_trajectory`. The test is `test_plover_tradeoff_gives_intermediate_best_lightness`.

### A-002: Survival factorises as predation × thermal × stability
- **Status:** proposed
- **Assumption:** `p_survive = (1 − p_pred)·p_thermal·p_stable`, with the three causes of failure treated as independent.
- **In code:** `egg_survival`.

### A-003: Predation parameters
- **Status:** proposed
- **Assumption:** the default values in `EggModelParams`:
  - `base_detection` 0.6
  - `baseline_visibility` 0.3, for cues other than colour
  - `egg_contrast_weight` 0.6
  - `nest_contrast_weight` 1.0
  - `egg_lightness` 0.8
  - `enclosure_protection` 0.7

  Enclosure reduces both how visible the egg is and the chance it is taken once the nest is found.
- **Source:** chosen to produce the A-001 trade-off. Not fitted to data.
- **In code:** `EggModelParams` and `predation_probability`.

### A-004: Thermal tolerance and damage
- **Status:** proposed
- **Assumption:** the egg is safe between 10 and 40 °C. Survival falls as `exp(−0.02 × degree-hours outside that range)`.
- **Source:** placeholder values. Not fitted to data.
- **In code:** `EggModelParams` and `thermal_survival`.

### A-005: Climate and the egg's thermal response
- **Status:** proposed
- **Assumption:**
  - Daily air temperature cycle with a mean of 28 °C and an amplitude of ±10 °C, coolest at dawn.
  - Weather noise of 2 °C that persists for about 6 hours.
  - Peak solar heating of 14 °C.
  - The egg temperature lags toward its target with a time constant of 1 hour, which insulation lengthens by up to 5×.
  - Enclosure works as shade.
  - Incubation lasts 72 hours.
- **Source:** set up as a hot climate so that A-001 matters. Not fitted to data.
- **In code:** `ambient_temperature`, `solar_intensity`, `egg_temperature_trajectory` and the defaults of `egg_survival`.

### A-006: Enclosure measured by raycasts
- **Status:** approved
- **Assumption:** the fraction of directions from the egg that are blocked by material within a set distance stands in for how hard it is for a predator to get in.
- **In code:** `enclosure_from_rays`.

### A-007: Stability is neutral at L0–L2
- **Status:** approved
- **Assumption:** scrapes and pebble rims have no structure that can collapse, so `p_stable = 1`.
- **In code:** `stability_survival`.

### A-008: Temporary hand-coded rewards are acceptable for learnability checks
- **Status:** approved (restated by the lead, 2026-12-08)
- **Assumption:** checking that a world is learnable with a hand-coded reward doesn't conflict with the "inherited reward function" design rule. Such rewards are used only to test a world before evolution, kept in a separate, clearly marked module, and never used in evolution runs. This covers the forward-distance reward for the locomotion check (block 010) and the food reward for the foraging check (block 008).
- **Restated 2026-12-08:** originally written for "NestWorld" and block 008 only. The lead restated it for any world (D-007) and confirmed it covers block 010.
- **In code:** blocks 010 and 008 (not yet built).

### A-009: The world is a flat, bounded strip of ground under Earth gravity
- **Status:** approved (2026-12-07)
- **Assumption:** the side-on world is a flat strip of ground of fixed width, bounded by side walls (walls accepted by the lead), with gravity of 9.81 units/s² downward. One world unit is meant to be about one agent body length (to be fixed in block 002). The world is wide enough (default 30 units) that food near the nest runs out and the agent must travel to forage (see A-011).
- **Source:** design choice for M1, following the lead's guidance that the agent must leave the nest area to find food. Not based on data about real foraging ranges.
- **Note (2026-12-07, lead's choice in block 002):** with one unit ≈ one plover body length (~0.18 m), real gravity would be ~54 units/s². Keeping 9.81 means the agent moves like a ~1 m animal, about 2.4× slower than a real plover. Accepted for M1; revisit if timing matters (e.g. predation tied to speed).
- **In code:** `ForagerWorldConfig` and `reset` in `e2d_rl/envs/foragerworld/world.py` (block 001, not yet built).

### A-010: Agents make decisions at a fixed rate of 15 per simulated second
- **Status:** approved (2026-12-07)
- **Assumption:** each env step runs 4 physics steps of 1/60 s, so the agent chooses a new action 15 times per simulated second and holds it in between.
- **Source:** a common control rate in RL physics tasks. Not based on data about animal motor control.
- **In code:** `ForagerWorldConfig.physics_substeps` and `step` (block 001, not yet built).

### A-011: Food is easy to find, but depletes around the nest
- **Status:** approved (2026-12-07)
- **Assumption:** For environments where a nest is built, food is relatively easy to find. Feeding depletes it locally, so once the food near the nest is gone, getting more means travelling away from the nest. Foraging and nest building therefore compete for the agent's time and position. During M1 testing, eating food is rewarded by the temporary hand-coded reward (A-008).
- **Source:** the lead's guidance (2026-12-07). The depletion rate and whether food regrows within a lifetime are still open, for block 007.
- **In code:** world width in block 001; food placement and depletion in block 007 (not yet built).

### A-012: The agent is a side-on, shorebird-like biped
- **Status:** approved (2026-12-07)
- **Assumption:** the agent's body is a torso about 1 body length long and 0.4 high, a head (circle) on a short neck, and two legs of two segments (thigh and shank, about 0.6 body lengths in total), each ending in a flat foot fixed to the shank (no ankle motor). It has five motorised joints with joint limits (neck, two hips, two knees) and uniform density. No wings. The feet give a support base, so the body can stand without active balance. Body dimensions are values that could later be inherited and mutated, as in the manuscript's ant experiment. This assumption can be relaxed if the physics of the environment requires modifications to function properly and meet other assumptions.
- **Source:** loosely inspired by plover proportions; not measured.
- **In code:** `BodyParams` and `add_body` in `e2d_rl/bodies/biped.py` (block 002).

### A-013: The agent controls its body by setting target joint angles
- **Status:** approved (2026-12-07)
- **Assumption:** each action value sets a target angle for one joint, within that joint's range, and a proportional controller with limited motor power drives the joint toward it. A zero action means "hold the neutral posture", not "go limp". This stands in for animals setting muscle tone toward a posture (equilibrium-point control).
- **Source:** design choice for learnability; Jax2D motors otherwise switch off at a zero action.
- **In code:** `to_controls` in `e2d_rl/bodies/biped.py` (block 002).

### A-014: Each agent starts life at a random place along the ground
- **Status:** approved (2026-12-07)
- **Assumption:** at the start of a lifetime the agent is placed standing at a random position, at least one body length from either wall. There is no natal site or inherited home range.
- **Source:** simplest choice for M1.
- **In code:** `reset` in `e2d_rl/envs/foragerworld/world.py` (block 002).

### A-015: The legs are denser than the torso and head (a physics workaround)
- **Status:** approved
- **Assumption:** the leg segments and feet have 10× the density of the torso and head, so the legs carry about 75% of the body's mass. This departs from A-012's uniform density, which A-012 allows when the physics requires it.
- **Why:** Jax2D limits a joint motor's strength by the combined rotational inertia of the two parts it joins, which the lighter part dominates. With uniform density the thin thigh is ~200× lighter in rotation than the torso, so no motor setting can hold the body up, and raising the motor power makes the light segments oscillate (tested in block 002's build: power 1–30, stiffness 2–50, all fall). With legs 5× denser the body stands at motor power 2; with 10× it stands robustly at motor power 1–2. A smaller physics step also worked but only in a narrow band and at 4× the cost (rejected).
- **Biological cost:** real shorebird legs are not most of the body's mass. Heavy legs lower the centre of mass, which makes standing and walking easier than for a real bird. Revisit if locomotion results depend on it.
- **Source:** simulation requirement, not biology. Lead chose this option on 2026-12-08.
- **In code:** `BodyParams.leg_density` and `add_body` in `e2d_rl/bodies/biped.py` (block 002).

### A-016: Temporary senses for learnability checks
- **Status:** approved (lead, 2026-12-08)
- **Assumption:** for learnability checks only, the bird senses its joint angles and joint angular velocities (proprioception), the tilt and turning rate of its torso (vestibular sense), its own velocity (stands in for vestibular and optic-flow self-motion cues), the height of its torso above the ground, and its own previous action (efference copy; the manuscript also feeds the previous action to the policy). It has no vision and doesn't know its position in the world. Block 005 chooses the real senses and replaces this.
- **Source:** design choice to make the check test the body and learner, not a sensory bottleneck. Not based on data about plover senses.
- **In code:** `proprioception` in `e2d_rl/learnability/locomotion.py` (block 010).

### A-017: Episodes inside a lifetime for learnability checks
- **Status:** approved (lead, 2026-12-08)
- **Assumption:** for learnability checks only, the lifetime is split into episodes: the bird is put back at a random place (A-014) every 1000 steps (≈ 67 s) and whenever it comes within 2 body lengths of a wall. It is not put back when it falls, so getting up is part of what it must learn. Real ForagerWorld lifetimes will have no resets.
- **Source:** harness choice, because a walking bird reaches a wall of the 30-unit world (A-009) within about a minute.
- **In code:** `task_step` in `e2d_rl/learnability/locomotion.py` (block 010).

### A-018: The agent learns in periodic batches from its own recent experience only
- **Status:** approved (lead, 2026-12-11)
- **Assumption:** the agent acts for a fixed stretch (default 2048 steps, ≈ 2.3 simulated minutes at 15 Hz, A-010), then updates its policy and value estimates from that batch several times, and then forgets the batch (on-policy PPO). Experience is never shared between agents and is not replayed later. This stands in for animals consolidating recent experience; the batch length is a learner setting, not a measured biological time scale.
- **Source:** the manuscript's choice of PPO as the learner. Not based on data about animal learning schedules.
- **In code:** `PPOConfig.rollout_steps` and `train` in `e2d_rl/learners/ppo.py` (block 014, not yet built).

### A-019: Senses adapt to their own running average and spread over the lifetime
- **Status:** approved (lead, 2026-12-11)
- **Assumption:** each agent rescales each sense by the running mean and standard deviation of what it has sensed so far in its own life (sensory adaptation). The statistics are not inherited or shared; a newborn starts with no adaptation.
- **Source:** observation normalisation, which locomotion RL rarely works without, read as sensory adaptation. Not fitted to data.
- **In code:** `normalise` and `update_stats` in `e2d_rl/learners/ppo.py` (block 014, not yet built).
