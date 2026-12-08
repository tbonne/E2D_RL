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
