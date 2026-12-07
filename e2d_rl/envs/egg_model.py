"""Egg-survival model for NestWorld.

Egg survival is the selection signal for nest building. It is NEVER used as a
shaped reward during an agent's lifetime: the agent only gets rewards from its
own inherited (grown) reward function. Survival feeds selection between
generations, as the E2D design constraints require.

    p_survive = (1 - p_pred) * p_thermal * p_stable

The model is built around the piping plover nest-material trade-off
(Mayer et al. 2009, Oecologia 159:893): light-coloured nest material reflects
sunlight and keeps the egg cooler, but if it contrasts with the substrate it
makes the nest easier for predators to find. So "more / lighter material" is
not always better, and the best nest depends on the local substrate and climate.

The physics environment summarises a nest into a few numbers (computed from
raycasts and material inventories around the egg), and this module turns those
numbers into a survival probability. Keeping it free of physics means it works
for any world layout, and can be unit-tested on its own.

Nest summary inputs (all in [0, 1] unless stated):
    enclosure           fraction of approach directions blocked by material
                        (see `enclosure_from_rays`)
    cover               fraction of the egg's surroundings covered by nest material
    material_lightness  mean lightness of that material (0 = dark, 1 = light)
    insulation          mean insulation value of that material
"""

import chex
import jax
import jax.numpy as jnp


@chex.dataclass(frozen=True)
class EggModelParams:
    # --- Predation -----------------------------------------------------------
    # Chance a predator passing by notices a fully conspicuous nest.
    base_detection: float = 0.6
    # Visibility of a nest with no colour contrast at all (shape, smell, parent activity).
    baseline_visibility: float = 0.3
    # How much a visible egg that contrasts with the substrate adds to visibility.
    egg_contrast_weight: float = 0.6
    # How much nest material that contrasts with the substrate adds to visibility.
    nest_contrast_weight: float = 1.0
    # Lightness of the egg shell itself.
    egg_lightness: float = 0.8
    # How much full enclosure stops a predator that found the nest from taking the egg.
    enclosure_protection: float = 0.7

    # --- Temperature -----------------------------------------------------------
    # Egg is safe between these temperatures (deg C); outside, damage accumulates.
    safe_temp_low: float = 10.0
    safe_temp_high: float = 40.0
    # Survival falls as exp(-hazard * accumulated degree-hours outside the safe range).
    thermal_hazard: float = 0.02
    # Peak solar heating (deg C added to an unshaded, fully dark-surfaced egg).
    solar_peak_heating: float = 14.0
    # Egg's thermal time constant (hours) with no insulation, and how insulation lengthens it.
    base_time_constant: float = 1.0
    insulation_time_scale: float = 4.0

    # --- Daily temperature cycle -----------------------------------------------------
    day_length_hours: float = 24.0
    mean_temp: float = 28.0
    daily_amplitude: float = 10.0
    # Standard deviation of random weather noise (deg C), smoothed over hours.
    weather_noise: float = 2.0


# ---------------------------------------------------------------------------
# Nest summary helpers
# ---------------------------------------------------------------------------

def enclosure_from_rays(hit_distances: jnp.ndarray, max_distance: float) -> jnp.ndarray:
    """Fraction of rays cast outward from the egg that hit nest material within `max_distance`.

    The environment casts rays at evenly spaced angles from the egg; a ray that
    hits material close to the egg means a predator approaching from that
    direction is blocked. Rays that hit nothing should report `inf`.
    """
    return jnp.mean(hit_distances <= max_distance)


def surface_lightness(cover, material_lightness, substrate_lightness):
    """Lightness of the surface around the egg: substrate where bare, material where covered."""
    return cover * material_lightness + (1.0 - cover) * substrate_lightness


# ---------------------------------------------------------------------------
# Predation
# ---------------------------------------------------------------------------

def predation_probability(enclosure, cover, material_lightness, substrate_lightness, params: EggModelParams):
    """Probability a predator finds the nest AND takes the egg.

    Detection rises with how much the egg (where not enclosed) and the nest
    material contrast with the substrate. Once found, enclosure makes the egg
    harder to take.
    """
    egg_contrast = (1.0 - enclosure) * jnp.abs(params.egg_lightness - substrate_lightness)
    nest_contrast = cover * jnp.abs(material_lightness - substrate_lightness)
    visibility = jnp.clip(
        params.baseline_visibility
        + params.egg_contrast_weight * egg_contrast
        + params.nest_contrast_weight * nest_contrast,
        0.0,
        1.0,
    )
    detection = params.base_detection * visibility
    take_given_found = 1.0 - params.enclosure_protection * enclosure
    return jnp.clip(detection * take_given_found, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Temperature
# ---------------------------------------------------------------------------

def ambient_temperature(key: chex.PRNGKey, n_steps: int, dt_hours: float, params: EggModelParams):
    """Air temperature over the incubation window: a daily sine cycle plus smoothed weather noise.

    The cycle is lowest at dawn (t = 0) and highest mid-afternoon. Weather noise
    is a random walk pulled back toward zero, so it varies over hours, not steps.
    """
    t = jnp.arange(n_steps) * dt_hours
    phase = 2.0 * jnp.pi * t / params.day_length_hours
    cycle = params.mean_temp - params.daily_amplitude * jnp.cos(phase)

    pull_back = jnp.exp(-dt_hours / 6.0)  # weather persists for roughly 6 hours
    shocks = jax.random.normal(key, (n_steps,)) * params.weather_noise * jnp.sqrt(1.0 - pull_back**2)

    def _weather_step(w, shock):
        w = pull_back * w + shock
        return w, w

    _, weather = jax.lax.scan(_weather_step, 0.0, shocks)
    return cycle + weather


def solar_intensity(n_steps: int, dt_hours: float, params: EggModelParams):
    """Sunlight in [0, 1]: zero at night, peaking at midday."""
    t = jnp.arange(n_steps) * dt_hours
    phase = 2.0 * jnp.pi * t / params.day_length_hours
    return jnp.maximum(0.0, -jnp.cos(phase))


def egg_temperature_trajectory(
    air_temp, sun, enclosure, cover, material_lightness, substrate_lightness, insulation, dt_hours, params
):
    """Egg temperature over time, as a first-order lag toward air temperature plus solar heating.

    - Shade: enclosing material blocks part of the sun.
    - Reflectance: a lighter surface around the egg absorbs less heat (the plover effect).
    - Insulation: slows how fast the egg follows the outside temperature,
      smoothing out both midday heat and night cold.
    """
    shade = enclosure
    absorbed = 1.0 - surface_lightness(cover, material_lightness, substrate_lightness)
    heating = params.solar_peak_heating * sun * (1.0 - shade) * absorbed
    target = air_temp + heating

    time_constant = params.base_time_constant * (1.0 + params.insulation_time_scale * insulation * cover)
    rate = 1.0 - jnp.exp(-dt_hours / time_constant)

    def _lag_step(egg_temp, target_now):
        egg_temp = egg_temp + rate * (target_now - egg_temp)
        return egg_temp, egg_temp

    _, egg_temp = jax.lax.scan(_lag_step, air_temp[0], target)
    return egg_temp


def thermal_survival(egg_temp, dt_hours, params: EggModelParams):
    """Probability the egg survives its temperature history.

    Damage is the accumulated degree-hours spent outside the safe range.
    """
    too_hot = jnp.maximum(0.0, egg_temp - params.safe_temp_high)
    too_cold = jnp.maximum(0.0, params.safe_temp_low - egg_temp)
    degree_hours = jnp.sum(too_hot + too_cold) * dt_hours
    return jnp.exp(-params.thermal_hazard * degree_hours)


# ---------------------------------------------------------------------------
# Structural stability (used from ladder level L3 upward)
# ---------------------------------------------------------------------------

def stability_survival(enclosure_before, enclosure_after):
    """Fraction of the nest's enclosure that survives a shake/wind test.

    The physics environment perturbs the nest and re-measures enclosure. Levels
    L0-L2 have no structure to collapse, so they pass identical values and get 1.
    """
    return jnp.where(enclosure_before > 0, jnp.clip(enclosure_after / jnp.maximum(enclosure_before, 1e-6), 0.0, 1.0), 1.0)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

def egg_survival(
    key: chex.PRNGKey,
    enclosure,
    cover,
    material_lightness,
    substrate_lightness,
    insulation,
    params: EggModelParams,
    incubation_hours: float = 72.0,
    dt_hours: float = 0.25,
    enclosure_after_shake=None,
):
    """Probability the egg survives incubation, plus each component for analysis.

    Returns a dict so experiments can log why an egg failed (predation vs heat
    vs collapse), not just whether it did.
    """
    n_steps = int(incubation_hours / dt_hours)
    air = ambient_temperature(key, n_steps, dt_hours, params)
    sun = solar_intensity(n_steps, dt_hours, params)
    egg_temp = egg_temperature_trajectory(
        air, sun, enclosure, cover, material_lightness, substrate_lightness, insulation, dt_hours, params
    )

    p_pred = predation_probability(enclosure, cover, material_lightness, substrate_lightness, params)
    p_thermal = thermal_survival(egg_temp, dt_hours, params)
    if enclosure_after_shake is None:
        enclosure_after_shake = enclosure
    p_stable = stability_survival(enclosure, enclosure_after_shake)

    return {
        "p_survive": (1.0 - p_pred) * p_thermal * p_stable,
        "p_predation": p_pred,
        "p_thermal": p_thermal,
        "p_stable": p_stable,
        "max_egg_temp": jnp.max(egg_temp),
        "min_egg_temp": jnp.min(egg_temp),
    }
