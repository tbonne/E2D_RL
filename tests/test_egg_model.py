"""Tests for the egg-survival model: the biological relationships it is meant to encode."""

import jax
import jax.numpy as jnp
import pytest

from e2d_rl.envs.egg_model import (
    EggModelParams,
    egg_survival,
    enclosure_from_rays,
    predation_probability,
    stability_survival,
)

KEY = jax.random.PRNGKey(0)
PARAMS = EggModelParams()
DARK_SUBSTRATE = 0.3


def survival(**overrides):
    nest = dict(enclosure=0.5, cover=0.8, material_lightness=0.5, substrate_lightness=DARK_SUBSTRATE, insulation=0.3)
    nest.update(overrides)
    return egg_survival(KEY, params=PARAMS, **nest)


def test_enclosure_from_rays_counts_blocked_directions():
    hits = jnp.array([0.5, 2.0, jnp.inf, 0.9])
    assert float(enclosure_from_rays(hits, max_distance=1.0)) == pytest.approx(0.5)


def test_more_enclosure_means_less_predation():
    p = [float(predation_probability(e, 0.8, DARK_SUBSTRATE, DARK_SUBSTRATE, PARAMS)) for e in (0.0, 0.5, 1.0)]
    assert p[0] > p[1] > p[2]


def test_material_matching_substrate_is_most_cryptic():
    lightness = jnp.linspace(0.0, 1.0, 21)
    p = jax.vmap(lambda m: predation_probability(0.5, 0.8, m, DARK_SUBSTRATE, PARAMS))(lightness)
    assert float(lightness[jnp.argmin(p)]) == pytest.approx(DARK_SUBSTRATE)


def test_lighter_material_keeps_egg_cooler():
    dark, light = survival(material_lightness=0.0), survival(material_lightness=1.0)
    assert float(light["max_egg_temp"]) < float(dark["max_egg_temp"])
    assert float(light["p_thermal"]) > float(dark["p_thermal"])


def test_insulation_narrows_egg_temperature_range():
    bare, insulated = survival(insulation=0.0), survival(insulation=1.0)
    bare_range = float(bare["max_egg_temp"] - bare["min_egg_temp"])
    insulated_range = float(insulated["max_egg_temp"] - insulated["min_egg_temp"])
    assert insulated_range < bare_range


def test_plover_tradeoff_gives_intermediate_best_lightness():
    """On a dark substrate in a hot climate, neither the most cryptic (dark)
    nor the coolest (lightest) material is best: survival peaks in between."""
    lightness = jnp.linspace(0.0, 1.0, 21)
    p = jax.vmap(lambda m: survival(material_lightness=m)["p_survive"])(lightness)
    best = float(lightness[jnp.argmax(p)])
    assert DARK_SUBSTRATE < best < 1.0


def test_stability_is_neutral_without_collapse_and_penalises_collapse():
    assert float(stability_survival(0.6, 0.6)) == pytest.approx(1.0)
    assert float(stability_survival(0.6, 0.3)) == pytest.approx(0.5)
    assert float(stability_survival(0.0, 0.0)) == pytest.approx(1.0)


def test_survival_is_a_probability_and_works_under_jit_and_vmap():
    batched = jax.jit(jax.vmap(lambda e, m: survival(enclosure=e, material_lightness=m)["p_survive"]))
    p = batched(jnp.linspace(0.0, 1.0, 8), jnp.linspace(0.0, 1.0, 8))
    assert bool(jnp.all((p >= 0.0) & (p <= 1.0)))


def test_same_key_gives_same_weather():
    assert float(survival()["p_survive"]) == float(survival()["p_survive"])
