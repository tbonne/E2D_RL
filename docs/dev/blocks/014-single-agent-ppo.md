# Block 014: Single-agent learner (PPO from one stream of experience)

**Status:** accepted (2026-12-11; brief approved 2026-12-11)
**Files:** `e2d_rl/learners/__init__.py`, `e2d_rl/learners/ppo.py`, `tests/test_ppo.py`
**Decisions:** D-008 (the learner sees only `reset`/`step` functions and a reward handed to it, never a specific environment) · **Assumptions:** A-018 and A-019 (new; approved by the lead 2026-12-11); A-008 is not needed here, because the learner contains no reward of its own

---

## Brief

**Goal.** A minimal PPO actor-critic that one agent uses to learn from its own single stream of experience over one lifetime. It is written as pure JAX functions, so block 015 can run it on the 010 locomotion task, and M4 can later `vmap` it over a population.

**Why.** Block 015 needs a learner to answer "can the 002 body learn to walk within a lifetime?". The manuscript's agents learn with PPO, and the roadmap plans `learners/pop_ppo.py` for M4. Building the single-agent core now, tested on a toy task where the right answer is known, means that if 015 fails we know to blame the body or the task, not an untested learner. E2D rules it touches:
- **Each agent learns independently:** the learner runs **one** environment, not the usual 8–2048 parallel copies that pool their experience into one update. One animal has one stream of experience. A population is a `vmap` over independent learners, each with its own parameters, optimiser state and experience; a test checks that an agent learns exactly the same whether or not another agent runs beside it.
- **Inherited reward function:** the learner has no reward of its own. It is given a `step_fn` that returns a reward. For 015 that is the 010 task's temporary reward. In M4 the same slot is filled by the inherited reward network.
- **Grown networks (D-001, D-008):** the actor and critic parameters are plain pytrees with a fixed, documented layout, so in M3 the developmental program's `express` can hand them to the learner instead of `init_params` creating them.
- **Darwinian inheritance:** the learner returns its trained parameters to whoever called it, but has no route for passing them to offspring. That rule is enforced by the evolution loop (M4); nothing here touches inheritance.

**Inputs → outputs.**
- `PPOConfig` — frozen dataclass (static under `jit`). Defaults are the common MuJoCo-scale PPO settings: `rollout_steps` 2048 (≈ 2.3 simulated minutes at 15 Hz), `epochs` 10, `minibatch_size` 64, `gamma` 0.99, `gae_lambda` 0.95, `clip` 0.2, `learning_rate` 3e-4, `value_coef` 0.5, `entropy_coef` 0.0, `max_grad_norm` 0.5, `hidden` (64, 64), `init_log_std` −0.5.
- **Network parameters**, a plain dict pytree: `{"actor": [(W, b), ...], "critic": [(W, b), ...], "log_std": (A,)}`. Both are tanh MLPs. The actor outputs the mean of a Gaussian over actions, with a learned log standard deviation that is the same in every state. The critic outputs one value.
  - `init_params(key, obs_size, action_size, config) -> params`.
  - `policy(params, obs) -> (mean (A,), log_std (A,))`, `value(params, obs) -> scalar`.
- **Observation normaliser:** running mean and variance of the observations seen so far in this lifetime (A-019). `normalise(stats, obs)` and `update_stats(stats, batch)`, where `stats` holds the count, mean and variance.
- `gae(rewards, values, dones, last_value, gamma, lam) -> (advantages, returns)`, all `(T,)`. A reverse `lax.scan`. A `done` step does not look past the end of its episode.
- `LearnerState` — `flax.struct` dataclass: `params`, `opt_state` (optax Adam with gradient clipping), `obs_stats`, `env_state`, `obs` (the current observation), `key`.
- `init_learner(key, env_reset, obs_size, action_size, config) -> LearnerState`.
- `train(learner, env_step, n_updates, config) -> (LearnerState, logs)`, where:
  - `env_step(env_state, action) -> (env_state, obs, reward, done, info)`; the caller fixes the engine and configs with `functools.partial`. This matches `task_step` from block 010.
  - Each update: collect `rollout_steps` transitions with a `lax.scan`, update the normaliser, compute GAE, then run `epochs` passes over shuffled minibatches of the clipped PPO loss. The experience is then thrown away (on-policy, A-018).
  - `logs`: per step, `reward` and `done` with shape `(n_updates, rollout_steps)`, and the env's `info` with the same leading shape (so 015 can plot `forward_distance` at every step of the lifetime, as the manuscript asks). Per update: `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `(n_updates,)` each.
- `act(params, obs_stats, obs, key) -> action` — sample an action (for evaluation runs and videos in 015). With `deterministic=True` it returns the mean.

**Design choices.**
- **One environment, not parallel copies.** Standard PPO steps many copies of the environment at once and pools their experience. That is many animals sharing one brain, which the E2D rules forbid. Rejected: parallel envs per agent. Cost: wall-clock speed per agent, which the population `vmap` in M4 recovers (100 agents in parallel, each with one stream).
- **The reward comes from `env_step`; the learner never computes one.** Rejected: a `reward_fn` argument inside the learner. Passing reward through the step function keeps one interface for 015 (temporary reward from the 010 task) and M4 (a wrapper that calls the inherited reward network on `obs` and `action`).
- **Plain pytrees and hand-written MLPs, not `flax.linen` modules.** About 15 lines either way. A developmental program (M3) must *write* the weights, which is simplest when the layout is a documented list of `(W, b)` arrays rather than a module's nested variable tree. Rejected: `flax.linen` / `nnx`.
- **A Gaussian policy whose samples are clipped by the environment, not squashed by `tanh`.** The 010 task already clips actions to [−1, 1]. It is the standard PPO choice for continuous control and keeps the log-probability exact for the sample. Rejected: a tanh-squashed Gaussian (needs a Jacobian correction, more code, no clear gain for PPO).
- **Observation normalisation inside the learner (A-019).** Locomotion PPO rarely works without it: the 010 senses mix angles (≈ 1), angular velocities (≈ 10) and a height (≈ 0.9). The statistics belong to the individual and are updated only from its own experience. Rejected: fixed hand-set scales per sense, which would need retuning whenever block 005 changes the senses.
- **An episode boundary is treated as the end of the future (no bootstrap), even when it is a time-out or a wall reset.** With auto-reset, the observation after a boundary belongs to the new episode, so there is nothing correct to bootstrap from (as noted in block 010's walkthrough). This slightly undervalues states near the end of an episode, a known and usually small bias, and the common choice in JAX PPO code. Rejected: returning the pre-reset observation from `task_step` as well, which would change block 010's accepted interface.
- **Learning in periodic batches (A-018).** PPO acts for `rollout_steps`, then learns from that batch and discards it. Rejected: an online actor-critic that updates after every step. It is closer to continuous animal learning but much less stable, and the manuscript uses PPO.
- **Where it lives: `e2d_rl/learners/ppo.py`, not `e2d_rl/learnability/`.** The learner holds no hand-coded reward, so it isn't temporary. It is the seed of M4's `pop_ppo` (which will add the population `vmap` and the reward-network wrapper). See question 1.

**Biological assumptions.** (added to `ASSUMPTIONS.md` as `proposed`)
- **A-018: the agent learns in periodic batches from its own recent experience only.** It acts for about 2.3 simulated minutes (2048 steps), then updates its policy and value estimates from that batch several times, and then forgets the batch. Experience is never shared between agents and is not replayed later. This stands in for animals consolidating recent experience; the batch length is a learner setting, not a measured biological time scale.
- **A-019: the senses adapt to their own running average and spread over the lifetime (sensory adaptation).** Each agent rescales each sense by the mean and standard deviation of what it has sensed so far in its own life. Nothing is inherited or shared; a newborn starts with no adaptation.

**Out of scope.**
- Running on the bird, the 200k-step check, curves and video (015).
- The population `vmap`, the reward-network wrapper and the genome-driven `express` (M3, M4). This block only checks that two agents can run side by side without affecting each other.
- Hyperparameter tuning for the bird. 015 starts from these defaults and records any change it needs as its own decision.
- Recurrent policies, image observations, learning-rate schedules, reward scaling.

**Test plan** (`tests/test_ppo.py`; tests that train are marked `slow` if they take more than 10 s, per block 013):

The toy task, defined in the test file: a point on a line, `x ∈ [−1, 1]`, observed directly. The action moves it by `0.1 × clip(a, −1, 1)`, the reward is `−|x|` after the move, episodes last 50 steps and restart at a random `x`. The best policy pushes toward 0 (`a ≈ −sign(x)`), and a random policy averages a reward of about −0.5. It is pure JAX, so it compiles in seconds.

| Test | Behaviour it shows |
|---|---|
| `test_gae_matches_hand_computed_values` | On a 4-step example with known rewards and values, advantages and returns match values worked out by hand (γ = 0.9, λ = 0.8) |
| `test_gae_does_not_bootstrap_across_an_episode_end` | Changing the values and rewards after a `done` step doesn't change the advantages up to and including that step |
| `test_policy_log_prob_matches_a_gaussian` | `policy` returns shape-(A,) mean and log-std, and the learner's log-probability equals `jax.scipy.stats.norm.logpdf` summed over action dimensions |
| `test_obs_normaliser_tracks_mean_and_spread` | Feeding batches drawn from a known distribution in pieces gives the same mean and variance as computing them on all the data at once (within 1e-4); normalised data has mean ≈ 0, std ≈ 1 |
| `test_first_update_starts_unclipped` | In the first minibatch of the first update the policy hasn't changed yet, so the probability ratio is 1 and `clip_fraction` is 0 |
| `test_learner_solves_the_toy_task` (slow if > 10 s) | After 20 updates of 512 steps, the mean reward per step rises from about −0.5 to above −0.15, and the deterministic policy pushes toward 0 from both sides (`act(x=+0.8) < 0 < act(x=−0.8)`) |
| `test_agents_learn_independently_under_vmap` (slow if > 10 s) | Training agents A and B together under `vmap` gives agent A the same parameters (to float tolerance) as training A alone, and A and B end up different: no experience or parameters pass between agents |
| `test_train_is_reproducible_for_a_key` | The same key gives identical logs and parameters; a different key gives different ones |
| `test_logs_keep_every_step` | `logs["reward"]` and every `info` entry have shape `(n_updates, rollout_steps)`, and the per-update losses `(n_updates,)` are all finite |

**Questions for the lead.**
1. **Permanent or temporary?** I propose `e2d_rl/learners/ppo.py` as permanent code, the seed of M4's population learner, because it contains no hand-coded reward. The alternative is to put it in the temporary `learnability/` package and write M4's learner fresh. Which do you prefer? **Lead (2026-12-11):** Permanent is fine.
2. **Learning in batches (A-018).** Is it acceptable that the agent acts for about 2.3 simulated minutes, then learns from that batch and forgets it? Over a 200k-step lifetime, that is about 98 learning updates. **Lead (2026-12-11):** A-018 approved.
3. **Sensory adaptation (A-019).** Are you comfortable with observation normalisation being described as sensory adaptation within one lifetime, starting from nothing at birth? An alternative for later is to make the initial adaptation an inherited trait, which would be one more channel for prepared learning. **Lead (2026-12-11):** A-019 approved.
4. **Size.** I expect about 150–170 lines of code, at the top of the usual range. If you'd rather keep it smaller, the networks and normaliser could be a block of their own (about 50 lines), with the PPO update and training loop (about 110) after it. I lean towards keeping it as one block, because the parts only make sense together. **Lead (2026-12-11):** One block.

---

## Walkthrough

**Reading order** in `e2d_rl/learners/ppo.py`:
1. **Module docstring and `PPOConfig`.** Why there is one environment per learner, where the reward comes from, and the act-then-learn cycle (A-018). `PPOConfig` holds the brief's defaults and builds the optimiser (gradient clipping, then Adam).
2. **Networks: `_init_mlp`, `_mlp`, `init_params`, `policy`, `value`, `log_prob`.** Parameters are `{"actor": [(W, b), ...], "critic": [(W, b), ...], "log_std": (A,)}`. Both networks are tanh MLPs. The actor's last layer starts 100× smaller than usual, so a newborn's mean action is close to 0, which in the 010 task means "hold the neutral posture" (A-013).
3. **Sensory adaptation: `init_stats`, `update_stats`, `normalise`, `act`** (A-019). A newborn starts at mean 0, variance 1 and count 0. Each learning bout merges its batch into the running statistics. `act` is the entry point for evaluation and videos in 015.
4. **`gae`.** A backward scan that turns rewards and value estimates into advantages and returns, stopping at every `done`.
5. **`ppo_loss`.** The clipped policy loss, value loss and entropy, plus the diagnostics `approx_kl` and `clip_fraction`.
6. **`LearnerState`, `init_learner`, `train`.** `train` is a `lax.scan` over updates. Each update collects `rollout_steps` transitions (`collect`), computes GAE, runs `epochs` shuffled passes of minibatch steps (`learn_minibatch`), then adapts the senses and returns per-step and per-update logs.
7. **`tests/test_ppo.py`.** Starts with the toy task (`Toy`, `toy_reset`, `toy_step`), then the tests.

**Key lines.**
- `keep = 1.0 - done` in `gae`: both the bootstrap (`gamma * next_v * keep`) and the carried advantage (`gamma * lam * keep * carry`) are cut at an episode end. Forgetting the second is a common bug: the next episode's advantage would leak backwards.
- `stats = update_stats(learner.obs_stats, steps["raw_obs"])` comes **after** the learning passes (line 217). The batch was collected with the old scaling, and its stored `log_prob` and `obs` use that scaling, so learning must use it too. Adapting first would make the first probability ratio ≠ 1. `test_first_update_starts_unclipped` would catch that.
- `"raw_obs": obs` is stored alongside the normalised `obs`, because the raw values can't be rebuilt from normalised ones that were clipped at ±10.
- `last_value = value(learner.params, normalise(learner.obs_stats, obs))`: the bootstrap for the step after the rollout uses the same parameters and scaling as the rollout itself.
- `key, k_collect, k_shuffle = jax.random.split(learner.key, 3)`: each update draws fresh keys for actions and for minibatch order from the learner's own key. Under `vmap` each agent has its own key, so no randomness is shared between agents either.
- `order.reshape(-1, mb)`: `epochs` independent permutations of the batch, cut into `epochs × T / mb` minibatch steps (10 × 32 = 320 Adam steps per update with the defaults).
- `assert T % mb == 0` is a Python check on static config values, so it runs once at trace time, never inside `jit`.

**See it run** (the toy task from the tests; about 10 s on the workstation):
```python
import jax, jax.numpy as jnp
from e2d_rl.learners import ppo
from tests.test_ppo import TOY_CONFIG, toy_reset, toy_step

learner = ppo.init_learner(jax.random.PRNGKey(4), toy_reset, 1, 1, TOY_CONFIG)
learner, logs = jax.jit(lambda l: ppo.train(l, toy_step, 20, TOY_CONFIG))(learner)
print(logs["reward"].mean(axis=1))                 # mean reward per step, update by update
print(ppo.act(learner.params, learner.obs_stats, jnp.array([0.8]), None, deterministic=True))  # < 0: pushes toward 0
```
Output of `test_learner_solves_the_toy_task` (random policy ≈ −0.5; best possible ≈ −0.03):
```
mean reward per step, by update: [-0.608 -0.236 -0.212 -0.139 -0.135 -0.111 -0.112 -0.085 -0.11  -0.083
 -0.087 -0.086 -0.08  -0.076 -0.084 -0.069 -0.086 -0.073 -0.067 -0.061]
```
Most of the gain comes in the second update (512 steps in), and it keeps improving slowly after that. This kind of per-step curve is what 015 will plot for the bird.

For block 015, the learner will be connected like this (not run in this block):
```python
from functools import partial
from e2d_rl.learnability import locomotion as loco
env_reset = lambda k: loco.task_reset(k, world_config)
env_step = partial(loco.task_step, engine=engine, world_config=world_config)
learner = ppo.init_learner(key, env_reset, loco.OBS_SIZE, NUM_ACTIONS, ppo.PPOConfig())
```

**Video.** None: this block doesn't change what happens in the world. Block 015 will make the video of the bird learning.

**How the tests show it works** (`tests/test_ppo.py`; 9 tests, ~1 min on their own; the full suite of 56 passes in 11 min 54 s):

| Test | Behaviour checked |
|---|---|
| `test_gae_matches_hand_computed_values` | On 4 steps with an episode end at step 3 (γ = 0.9, λ = 0.8), advantages equal the hand-worked values `[1.64768, 1.094, 1.7, 1.7]`, and returns equal advantages plus values |
| `test_gae_does_not_bootstrap_across_an_episode_end` | Changing every reward and value after an episode end, and the last value, leaves the advantages up to that end unchanged |
| `test_policy_log_prob_matches_a_gaussian` | Shapes of mean, log-std and value; `log_prob` equals `jax.scipy.stats.norm.logpdf` summed over action dimensions |
| `test_obs_normaliser_tracks_mean_and_spread` | Merging six batches gives the same mean and variance as all the data at once; the normalised data has mean 0 and std 1 |
| `test_first_update_starts_unclipped` | With one minibatch per update, the learner scores the same policy that collected the batch: `clip_fraction` is 0 and `approx_kl` is 0. This also checks that sensory adaptation doesn't shift scaling mid-update |
| `test_learner_solves_the_toy_task` (slow) | Mean reward per step goes from below −0.3 at the first update to above −0.15 at the 20th (measured: −0.61 → −0.06), and the learned policy pushes toward 0 from both sides |
| `test_agents_learn_independently_under_vmap` (slow) | Agent A trained beside B ends with the same parameters (to 1e-5) as A trained beside C, while A and B differ by more than 1e-3 |
| `test_train_is_reproducible_for_a_key` | The same key gives identical parameters and rewards; a different key gives different rewards |
| `test_logs_keep_every_step` | `reward`, `done` and the env's `info` are `(n_updates, rollout_steps)`; every episode end shows up in `done`; the five per-update metrics are `(n_updates,)` and finite |

**E2D rules check.**
- **Each agent learns independently:** one learner runs one environment, and nothing in `train` pools experience. Under `vmap`, each agent has its own parameters, optimiser state, sense statistics, environment and key, and a test shows an agent's learning doesn't depend on its neighbour ✔.
- **Inherited reward function:** `ppo.py` contains no reward; it only reads the reward `env_step` returns. So the hand-coded reward stays in the temporary `learnability/` package, and M4 can swap in the inherited reward network without touching the learner ✔.
- **Grown networks / indirect encoding:** parameters are a documented plain pytree, so M3's `express` can write them instead of `init_params`. Growth during early life with learning feedback is not built yet (M3) ✔ (prepared, not done).
- **Darwinian inheritance:** `train` returns learned parameters to its caller but offers no route to offspring. A newborn learner starts from `init_params` and `init_stats`, with no sensory adaptation (A-019). The evolution loop (M4) must keep it that way ✔.
- **Environment-driven selection:** not touched.

**Differences from the brief.**
1. **Senses adapt after the learning passes, not before GAE.** The brief listed "update the normaliser" before GAE. Doing it first would score the batch under a different scaling from the one that collected it, so the first probability ratio would not be 1. Effect on A-019: a bout's adaptation applies from the next batch on.
2. **Raw observations are stored in the rollout** (`raw_obs`), alongside the normalised ones, for the reason above. The first build rebuilt them from the normalised values, which is wrong where they were clipped.
3. **The independence test compares A beside B with A beside C**, not A alone with A beside B. A batch of one and a batch of two can round differently on the GPU, so keeping the batch size fixed makes the test about independence, not rounding.
4. **The toy tests use their own settings** (learning rate 1e-3, layers of 32, batches of 512) to stay fast. The `PPOConfig` defaults are unchanged from the brief and are what 015 starts from.

**Open questions.** None for this block. Block 015 will measure how long a 200k-step lifetime of the bird takes on the workstation, and whether the default settings need changing.

