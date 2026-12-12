"""PPO for one agent learning from its own single stream of experience (block 014).

Standard PPO steps many copies of an environment and pools their experience into one update.
That would be many animals sharing one brain, so here one learner runs exactly ONE
environment. A population is a `jax.vmap` over learners (M4).

The learner holds no reward of its own: `env_step` returns one. For the M1 checks that is a
temporary hand-coded reward (A-008); in M4 a wrapper will compute it with the inherited reward
network. Network parameters are plain pytrees with a fixed layout, so a developmental program
can later write them (D-001, D-008).

Lifetime structure (A-018): act for `rollout_steps`, learn from that batch for `epochs` passes,
then forget it. Senses are rescaled by this agent's own running statistics (A-019).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax
from flax import struct

LOG_2PI = jnp.log(2.0 * jnp.pi)


@dataclass(frozen=True)
class PPOConfig:
    """Learner settings (hashable, so a static `jit` argument). Common MuJoCo-scale PPO defaults."""

    rollout_steps: int = 2048  # A-018: ≈ 2.3 simulated minutes at 15 Hz between learning bouts
    epochs: int = 10
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    learning_rate: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: tuple = (64, 64)
    init_log_std: float = -0.5

    def optimiser(self):
        return optax.chain(optax.clip_by_global_norm(self.max_grad_norm), optax.adam(self.learning_rate, eps=1e-5))


# ---- Networks: {"actor": [(W, b), ...], "critic": [(W, b), ...], "log_std": (A,)} ----------

def _init_mlp(key, sizes, out_scale):
    """Orthogonal init (the usual PPO choice); a small last layer keeps early actions near 0."""
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = out_scale if i == len(sizes) - 2 else jnp.sqrt(2.0)
        layers.append((jax.nn.initializers.orthogonal(scale)(k, (n_in, n_out)), jnp.zeros(n_out)))
    return layers


def _mlp(layers, x):
    for W, b in layers[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def init_params(key, obs_size: int, action_size: int, config: PPOConfig) -> dict:
    k_actor, k_critic = jax.random.split(key)
    return {
        "actor": _init_mlp(k_actor, (obs_size, *config.hidden, action_size), out_scale=0.01),
        "critic": _init_mlp(k_critic, (obs_size, *config.hidden, 1), out_scale=1.0),
        "log_std": jnp.full(action_size, config.init_log_std),  # same exploration noise in every state
    }


def policy(params, obs):
    """Mean and log-std of the Gaussian over actions, for a NORMALISED observation."""
    return _mlp(params["actor"], obs), params["log_std"]


def value(params, obs):
    return _mlp(params["critic"], obs)[..., 0]


def log_prob(mean, log_std, action):
    return jnp.sum(-0.5 * ((action - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * LOG_2PI, axis=-1)


# ---- Sensory adaptation (A-019): running mean and variance of this agent's own senses ------

def init_stats(obs_size):
    return {"count": jnp.float32(0.0), "mean": jnp.zeros(obs_size), "var": jnp.ones(obs_size)}


def update_stats(stats, batch):
    """Merge a (T, obs_size) batch into the running statistics (parallel variance formula)."""
    n, m = stats["count"], batch.shape[0]
    b_mean, b_var = batch.mean(0), batch.var(0)
    total = n + m
    delta = b_mean - stats["mean"]
    mean = stats["mean"] + delta * m / total
    var = (stats["var"] * n + b_var * m + delta**2 * n * m / total) / total
    return {"count": total, "mean": mean, "var": var}


def normalise(stats, obs):
    return jnp.clip((obs - stats["mean"]) / jnp.sqrt(stats["var"] + 1e-8), -10.0, 10.0)


def act(params, obs_stats, obs, key, deterministic: bool = False):
    """One action for a raw observation (used for evaluation runs and videos)."""
    mean, log_std = policy(params, normalise(obs_stats, obs))
    return mean if deterministic else mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)


# ---- Learning signal --------------------------------------------------------------------

def gae(rewards, values, dones, last_value, gamma, lam):
    """Generalised advantage estimates and returns, all (T,).

    A `done` step ends its episode: nothing after it is looked at. With auto-reset the next
    observation already belongs to a new episode, so time-outs are treated as true ends too.
    """
    next_values = jnp.append(values[1:], last_value)

    def back(carry, x):
        reward, v, next_v, done = x
        keep = 1.0 - done
        delta = reward + gamma * next_v * keep - v
        adv = delta + gamma * lam * keep * carry
        return adv, adv

    _, adv = jax.lax.scan(back, 0.0, (rewards, values, next_values, dones.astype(jnp.float32)), reverse=True)
    return adv, adv + values


def ppo_loss(params, batch, config: PPOConfig):
    """Clipped PPO loss on a minibatch whose observations are already normalised."""
    mean, log_std = policy(params, batch["obs"])
    ratio = jnp.exp(log_prob(mean, log_std, batch["action"]) - batch["log_prob"])
    adv = (batch["advantage"] - batch["advantage"].mean()) / (batch["advantage"].std() + 1e-8)
    policy_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - config.clip, 1 + config.clip) * adv).mean()
    value_loss = 0.5 * ((value(params, batch["obs"]) - batch["return"]) ** 2).mean()
    entropy = jnp.sum(log_std + 0.5 * (LOG_2PI + 1.0))
    loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
    metrics = {
        "policy_loss": policy_loss, "value_loss": value_loss, "entropy": entropy,
        "approx_kl": ((ratio - 1.0) - jnp.log(ratio)).mean(),
        "clip_fraction": (jnp.abs(ratio - 1.0) > config.clip).mean(),
    }
    return loss, metrics


# ---- One agent's lifetime of learning ---------------------------------------------------

@struct.dataclass
class LearnerState:
    params: dict
    opt_state: tuple
    obs_stats: dict
    env_state: object
    obs: jnp.ndarray  # the current (raw) observation
    key: jnp.ndarray


def init_learner(key, env_reset, obs_size: int, action_size: int, config: PPOConfig) -> LearnerState:
    """`env_reset(key) -> (env_state, obs)`. A newborn: fresh weights, no sensory adaptation."""
    k_params, k_env, key = jax.random.split(key, 3)
    params = init_params(k_params, obs_size, action_size, config)
    env_state, obs = env_reset(k_env)
    return LearnerState(params, config.optimiser().init(params), init_stats(obs_size), env_state, obs, key)


def train(learner: LearnerState, env_step, n_updates: int, config: PPOConfig):
    """Run `n_updates` cycles of act-then-learn. `env_step(env_state, action) -> (s, obs, r, done, info)`.

    Returns the final learner and logs: every step's reward, done and info as
    (n_updates, rollout_steps), and per-update loss metrics as (n_updates,).
    """
    T, mb = config.rollout_steps, config.minibatch_size
    assert T % mb == 0, "rollout_steps must be a multiple of minibatch_size"
    optimiser = config.optimiser()

    def collect(carry, key):
        env_state, obs, params, stats = carry
        norm_obs = normalise(stats, obs)
        mean, log_std = policy(params, norm_obs)
        action = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
        env_state, next_obs, reward, done, info = env_step(env_state, action)
        step = {"raw_obs": obs, "obs": norm_obs, "action": action, "log_prob": log_prob(mean, log_std, action),
                "value": value(params, norm_obs), "reward": reward, "done": done, "info": info}
        return (env_state, next_obs, params, stats), step

    def learn_minibatch(carry, idx, batch):
        params, opt_state = carry
        (_, metrics), grads = jax.value_and_grad(ppo_loss, has_aux=True)(
            params, jax.tree.map(lambda x: x[idx], batch), config)
        updates, opt_state = optimiser.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state), metrics

    def one_update(learner, _):
        key, k_collect, k_shuffle = jax.random.split(learner.key, 3)
        carry = (learner.env_state, learner.obs, learner.params, learner.obs_stats)
        (env_state, obs, _, _), steps = jax.lax.scan(collect, carry, jax.random.split(k_collect, T))

        last_value = value(learner.params, normalise(learner.obs_stats, obs))
        adv, ret = gae(steps["reward"], steps["value"], steps["done"], last_value, config.gamma, config.gae_lambda)
        batch = {"obs": steps["obs"], "action": steps["action"], "log_prob": steps["log_prob"],
                 "advantage": adv, "return": ret}

        # `epochs` passes, each over the batch shuffled into T // mb minibatches.
        order = jax.vmap(lambda k: jax.random.permutation(k, T))(jax.random.split(k_shuffle, config.epochs))
        (params, opt_state), metrics = jax.lax.scan(
            lambda c, idx: learn_minibatch(c, idx, batch), (learner.params, learner.opt_state),
            order.reshape(-1, mb))

        # Adapt the senses only after learning, so the batch was collected and learned from
        # with the same scaling (the first probability ratio of each update is exactly 1).
        stats = update_stats(learner.obs_stats, steps["raw_obs"])
        learner = LearnerState(params, opt_state, stats, env_state, obs, key)
        logs = {"reward": steps["reward"], "done": steps["done"], "info": steps["info"],
                **jax.tree.map(jnp.mean, metrics)}
        return learner, logs

    return jax.lax.scan(one_update, learner, None, length=n_updates)
