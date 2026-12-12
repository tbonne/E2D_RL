"""Tests for the single-agent PPO learner (block 014).

Learning is tested on a toy task where the right answer is known, so that a failure on the
bird (block 015) can be blamed on the body or the task, not on an untested learner.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from e2d_rl.learners import ppo

# ---- Toy task: push a point on a line toward 0 --------------------------------------------
# x in [-1, 1] is observed directly; the action moves it by 0.1 * clip(a, -1, 1); the reward
# is -|x| after the move; episodes last 50 steps and restart at a random x. Best policy:
# a ≈ -sign(x). A random policy averages about -0.5 per step.
EPISODE = 50


@struct.dataclass
class Toy:
    x: jnp.ndarray
    t: jnp.ndarray
    key: jnp.ndarray


def toy_reset(key):
    key, k = jax.random.split(key)
    x = jax.random.uniform(k, minval=-1.0, maxval=1.0)
    return Toy(x, jnp.int32(0), key), x[None]


def toy_step(s, action):
    x = jnp.clip(s.x + 0.1 * jnp.clip(action[0], -1.0, 1.0), -1.0, 1.0)
    reward, t = -jnp.abs(x), s.t + 1
    done = t >= EPISODE
    restarted, _ = toy_reset(s.key)
    s = jax.tree.map(lambda new, old: jnp.where(done, new, old), restarted, Toy(x, t, s.key))
    return s, s.x[None], reward, done, {"x": x}


TOY_CONFIG = ppo.PPOConfig(rollout_steps=512, learning_rate=1e-3, hidden=(32, 32))


def train_toy(key, n_updates, config=TOY_CONFIG):
    learner = ppo.init_learner(key, toy_reset, 1, 1, config)
    return ppo.train(learner, toy_step, n_updates, config)


# ---- Tests ----------------------------------------------------------------------------------

def test_gae_matches_hand_computed_values():
    rewards = jnp.array([1.0, 0.0, 2.0, 1.0])
    values = jnp.array([0.5, 0.4, 0.3, 0.2])
    dones = jnp.array([False, False, True, False])
    adv, ret = ppo.gae(rewards, values, dones, last_value=1.0, gamma=0.9, lam=0.8)
    # Worked by hand, backwards. t3: 1 + 0.9*1.0 - 0.2 = 1.7. t2 ends an episode: 2 - 0.3 = 1.7.
    # t1: (0 + 0.9*0.3 - 0.4) + 0.72*1.7 = 1.094. t0: (1 + 0.9*0.4 - 0.5) + 0.72*1.094 = 1.64768.
    np.testing.assert_allclose(adv, [1.64768, 1.094, 1.7, 1.7], atol=1e-5)
    np.testing.assert_allclose(ret, adv + values, atol=1e-6)


def test_gae_does_not_bootstrap_across_an_episode_end():
    dones = jnp.array([False, True, False, False])
    a, _ = ppo.gae(jnp.array([1.0, 1.0, 1.0, 1.0]), jnp.array([0.1, 0.2, 0.3, 0.4]), dones, 0.5, 0.99, 0.95)
    b, _ = ppo.gae(jnp.array([1.0, 1.0, -9.0, 7.0]), jnp.array([0.1, 0.2, 5.0, -3.0]), dones, 99.0, 0.99, 0.95)
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-6)  # steps up to the end don't see the next episode


def test_policy_log_prob_matches_a_gaussian():
    params = ppo.init_params(jax.random.PRNGKey(0), 4, 3, ppo.PPOConfig())
    obs = jax.random.normal(jax.random.PRNGKey(1), (4,))
    mean, log_std = ppo.policy(params, obs)
    assert mean.shape == (3,) and log_std.shape == (3,)
    action = jnp.array([0.3, -0.7, 1.2])
    expected = jax.scipy.stats.norm.logpdf(action, mean, jnp.exp(log_std)).sum()
    assert float(ppo.log_prob(mean, log_std, action)) == pytest.approx(float(expected), abs=1e-5)
    assert ppo.value(params, obs).shape == ()


def test_obs_normaliser_tracks_mean_and_spread():
    data = 3.0 + 2.5 * jax.random.normal(jax.random.PRNGKey(2), (3000, 5))
    stats = ppo.init_stats(5)
    for piece in jnp.split(data, 6):  # six learning bouts of 500 steps each
        stats = ppo.update_stats(stats, piece)
    np.testing.assert_allclose(stats["mean"], data.mean(0), atol=1e-4)
    np.testing.assert_allclose(stats["var"], data.var(0), rtol=1e-4)
    normed = ppo.normalise(stats, data)
    np.testing.assert_allclose(normed.mean(0), 0.0, atol=1e-4)
    np.testing.assert_allclose(normed.std(0), 1.0, atol=1e-3)


def test_first_update_starts_unclipped():
    # One epoch with one minibatch: the metrics are measured before the only gradient step,
    # so the policy that collected the batch is the one being scored.
    config = ppo.PPOConfig(rollout_steps=256, minibatch_size=256, epochs=1)
    _, logs = train_toy(jax.random.PRNGKey(3), 1, config)
    assert float(logs["clip_fraction"][0]) == 0.0
    assert float(logs["approx_kl"][0]) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.slow
def test_learner_solves_the_toy_task():
    learner, logs = jax.jit(lambda k: train_toy(k, 20))(jax.random.PRNGKey(4))
    reward_per_update = np.asarray(logs["reward"].mean(axis=1))
    print("mean reward per step, by update:", np.round(reward_per_update, 3))
    assert reward_per_update[0] < -0.3  # starts near random
    assert reward_per_update[-1] > -0.15
    push = lambda x: float(ppo.act(learner.params, learner.obs_stats, jnp.array([x]), None, deterministic=True)[0])
    assert push(0.8) < 0 < push(-0.8)  # pushes toward 0 from both sides


@pytest.mark.slow
def test_agents_learn_independently_under_vmap():
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    run = jax.jit(jax.vmap(lambda k: train_toy(k, 3)[0].params))
    with_b = run(jnp.stack([keys[0], keys[1]]))
    with_c = run(jnp.stack([keys[0], keys[2]]))
    first = lambda tree: jax.tree.map(lambda x: x[0], tree)
    second = lambda tree: jax.tree.map(lambda x: x[1], tree)
    # Agent A ends the same whichever agent trains beside it ...
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5), first(with_b), first(with_c))
    # ... and A and B really are different agents.
    diff = jax.tree.map(lambda a, b: float(jnp.abs(a - b).max()), first(with_b), second(with_b))
    assert max(jax.tree.leaves(diff)) > 1e-3


def test_train_is_reproducible_for_a_key():
    config = ppo.PPOConfig(rollout_steps=128, epochs=2)
    run = jax.jit(lambda k: train_toy(k, 2, config))
    (a, logs_a), (b, logs_b), (c, logs_c) = run(jax.random.PRNGKey(6)), run(jax.random.PRNGKey(6)), run(jax.random.PRNGKey(7))
    jax.tree.map(np.testing.assert_array_equal, a.params, b.params)
    np.testing.assert_array_equal(logs_a["reward"], logs_b["reward"])
    assert not np.array_equal(logs_a["reward"], logs_c["reward"])


def test_logs_keep_every_step():
    config = ppo.PPOConfig(rollout_steps=128, epochs=2)
    _, logs = train_toy(jax.random.PRNGKey(8), 3, config)
    for name in ("reward", "done"):
        assert logs[name].shape == (3, 128)
    assert logs["info"]["x"].shape == (3, 128)
    assert int(logs["done"].sum()) == (3 * 128) // EPISODE  # the env's episode ends all show up
    for name in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
        assert logs[name].shape == (3,) and bool(jnp.isfinite(logs[name]).all())
