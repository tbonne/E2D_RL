# Block 000: Egg-survival model

**Status:** accepted (written after the fact. The code came before the block process, so this file doubles as a worked example of the format.)
**Files:** `e2d_rl/envs/egg_model.py`, `tests/test_egg_model.py`
**Decisions:** D-003 · **Assumptions:** A-001 to A-007

---

## Brief

**Goal.** Turn a few summary numbers about a nest into the probability that its egg survives incubation.

**Why.** Egg survival is the selection signal for nest building: it decides who reproduces. It is never a reward during an agent's lifetime (E2D rule: selection driven by the environment, and an inherited reward function).

**Inputs → outputs.**
- Inputs: `enclosure`, `cover`, `material_lightness`, `substrate_lightness` and `insulation`, all in [0, 1]. Also a PRNG key for the weather, `EggModelParams`, and optionally `enclosure_after_shake`.
- Output: a dict holding `p_survive` and its parts (`p_predation`, `p_thermal`, `p_stable`, plus the maximum and minimum egg temperature). The parts are kept so analyses can tell *why* an egg failed.

**Design choices.**
- No physics inside the model (D-003). The environment computes the summary numbers.
- Pure JAX, so it can be `jit`ted and `vmap`ped across a population.
- The plover trade-off is the central biological content (A-001).

**Out of scope.** Computing the summary numbers from a Jax2D world (block 006) and structural collapse tests (L3 and above).

**Test plan.** One test for each biological relationship the model is meant to encode (see the walkthrough), plus a check that it works under jit and vmap.

---

## Walkthrough

**Reading order** in `egg_model.py`:
1. **Module docstring.** The formula `p_survive = (1 − p_pred)·p_thermal·p_stable` and what each input means.
2. **`EggModelParams`.** Every tunable number, grouped into predation, temperature and climate. The values are assumptions A-003 to A-005.
3. **`enclosure_from_rays`.** The environment casts rays outward from the egg. The fraction that hit material close by is the enclosure.
4. **`predation_probability`.** Visibility is a baseline, plus how much the egg contrasts with the substrate (only where it isn't enclosed), plus how much the nest material contrasts with it. Detection is visibility times `base_detection`. Once a predator finds the nest, enclosure makes the egg harder to take.
5. **Temperature chain.**
   - `ambient_temperature` gives a daily sine cycle plus slowly changing weather noise.
   - `solar_intensity` gives the sunlight.
   - `egg_temperature_trajectory` makes the egg lag toward air temperature plus solar heating. Heating is reduced by shade (enclosure) and by a lighter surface. Insulation slows the lag.
   - `thermal_survival` converts the degree-hours spent outside the safe range into a survival probability.
6. **`stability_survival`.** The share of enclosure that survives a shake test. It is 1 at L0–L2.
7. **`egg_survival`.** Runs everything above and returns the dict.

**Key lines.**
- `egg_contrast = (1.0 - enclosure) * |egg_lightness − substrate|`: enclosure hides the egg.
- `absorbed = 1 − surface_lightness(...)`: lighter material absorbs less heat. This and the line above are the two sides of the trade-off.
- `n_steps = int(incubation_hours / dt_hours)`: Python-level, so `incubation_hours` and `dt_hours` must stay static. Don't vmap over them.

**How the tests show it works** (`tests/test_egg_model.py`):

| Test | Relationship checked |
|---|---|
| `test_enclosure_from_rays_counts_blocked_directions` | Ray hits within the distance count as blocked, and `inf` counts as open |
| `test_more_enclosure_means_less_predation` | Enclosure protects the egg |
| `test_material_matching_substrate_is_most_cryptic` | Predation is lowest when the material matches the substrate |
| `test_lighter_material_keeps_egg_cooler` | Lighter material gives a lower maximum temperature and higher thermal survival |
| `test_insulation_narrows_egg_temperature_range` | Insulation dampens the swings |
| `test_plover_tradeoff_gives_intermediate_best_lightness` | On a dark substrate in a hot climate, the best lightness lies strictly between the substrate's lightness and 1 |
| `test_stability_is_neutral_without_collapse_and_penalises_collapse` | Stability behaves as described |
| `test_survival_is_a_probability_and_works_under_jit_and_vmap` | Output stays in [0, 1], and the model is population-ready |
| `test_same_key_gives_same_weather` | Results are reproducible |

**E2D rules check.**
- Selection only, never a reward ✔.
- No shared state across individuals: it is a pure function, and the population is a vmap axis ✔.
- Nothing here touches inheritance ✔.

**Open questions.**
- All parameter values are placeholders and need the lead's review (A-003 to A-005).
- Should the climate vary across generations? That would change how predictable the environment is, like body noise does in the ant experiment.
