"""TEMPORARY locomotion learnability check (block 015). Not for evolution.

Question: can the block 002 body learn to walk forward within one lifetime? Five independent
birds (a `vmap` over seeds) each learn with the block 014 PPO learner on the block 010 task
(temporary forward-distance reward, A-008) for a 200k-step lifetime.

The bar was fixed by the lead BEFORE the run (block 010 brief): over the last 10% of the
lifetime, a bird's mean forward speed must be >= 0.2 body lengths/s and >= 5x the random
baseline's; the body is learnable if >= 3 of 5 seeds pass. A fail is reported as the result,
not tuned away (block 015 brief, question 1).

Run:  python -m e2d_rl.learnability.locomotion_check --seeds 5 --steps 200000 --out runs/015
"""
import argparse
import json
import math
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from e2d_rl.envs.foragerworld import NUM_ACTIONS, ForagerWorldConfig, make_engine
from e2d_rl.envs.foragerworld.render import save_gif, steps_per_second
from e2d_rl.learnability import locomotion as loco
from e2d_rl.learners import ppo


def _task_fns(world_config, task_config):
    engine = make_engine(world_config)
    env_reset = lambda key: loco.task_reset(key, world_config, task_config)
    env_step = partial(loco.task_step, engine=engine, world_config=world_config, task_config=task_config)
    return engine, env_reset, env_step


def run_learning(seeds: int, n_updates: int, ppo_config, world_config, task_config):
    """Train `seeds` independent birds. Logs are (seeds, n_updates, rollout_steps) per step."""
    _, env_reset, env_step = _task_fns(world_config, task_config)

    def lifetime(key):
        learner = ppo.init_learner(key, env_reset, loco.OBS_SIZE, NUM_ACTIONS, ppo_config)
        return ppo.train(learner, env_step, n_updates, ppo_config)

    return jax.jit(jax.vmap(lifetime))(jax.random.split(jax.random.PRNGKey(0), seeds))


def run_baseline(seeds: int, n_steps: int, world_config, task_config):
    """Random-policy logs, (seeds, n_steps). A random policy doesn't change, so a short run will do."""
    engine, _, _ = _task_fns(world_config, task_config)
    one = lambda key: loco.run_lifetime(loco.random_policy, key, n_steps, engine, world_config, task_config)
    return jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(1), seeds))


def forward_speed(forward_distance, steps_per_second: float) -> float:
    """Mean forward speed in body lengths per simulated second over the given steps."""
    return float(np.mean(forward_distance) * steps_per_second)


def verdict(learned_speeds, random_speed, bar=0.2, ratio=5.0, needed=3) -> dict:
    """Apply the lead's bar. |random_speed| is used, so a random bird drifting backwards can't
    make the ratio test easier to pass."""
    passed = [bool(s >= bar and s >= ratio * abs(random_speed)) for s in learned_speeds]
    return {"speeds": [float(s) for s in learned_speeds], "random_speed": float(random_speed),
            "passed": passed, "n_passed": sum(passed), "learnable": sum(passed) >= needed,
            "bar": bar, "ratio": ratio, "needed": needed}


def plot_curves(logs, baseline_speed: float, sps: float, path, bar=0.2):
    """Forward speed and time spent fallen per update (one point per learning bout), per seed."""
    import matplotlib
    matplotlib.use("Agg")  # files only, no display
    import matplotlib.pyplot as plt

    speed = np.asarray(logs["info"]["forward_distance"]).mean(axis=2) * sps  # (seeds, n_updates)
    fallen = np.asarray(logs["info"]["fallen"]).mean(axis=2)
    steps = (np.arange(speed.shape[1]) + 1) * np.asarray(logs["reward"]).shape[2]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for i in range(speed.shape[0]):
        top.plot(steps, speed[i], label=f"seed {i}")
        bottom.plot(steps, fallen[i])
    top.axhline(bar, color="k", ls="--", label=f"bar ({bar} BL/s)")
    top.axhline(baseline_speed, color="grey", ls=":", label="random policy")
    top.set_ylabel("forward speed (body lengths/s)")
    top.legend(fontsize=8)
    bottom.set_ylabel("fraction of time fallen")
    bottom.set_xlabel("lifetime step")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_video(learner, world_config, task_config, path, n_steps=300):
    """20 s of one trained bird, acting as it does in its lifetime (stochastic policy)."""
    engine, env_reset, env_step = _task_fns(world_config, task_config)

    def one(state_obs, key):
        state, obs = state_obs
        action = ppo.act(learner.params, learner.obs_stats, obs, key)
        state, obs, _, _, _ = env_step(state, action)
        return (state, obs), state.world

    start, obs = env_reset(jax.random.PRNGKey(2))
    _, worlds = jax.jit(lambda s, o: jax.lax.scan(one, (s, o), jax.random.split(jax.random.PRNGKey(3), n_steps)))(start, obs)
    return save_gif(worlds, world_config, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=200_000, help="lifetime length in env steps")
    p.add_argument("--baseline-steps", type=int, default=20_000)
    p.add_argument("--rollout-steps", type=int, default=ppo.PPOConfig.rollout_steps)
    p.add_argument("--out", default="runs/015")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    world_config, task_config = ForagerWorldConfig(), loco.LocomotionConfig()
    ppo_config = ppo.PPOConfig(rollout_steps=args.rollout_steps)
    sps = steps_per_second(world_config)
    n_updates = math.ceil(args.steps / ppo_config.rollout_steps)  # a whole number of learning bouts

    learners, logs = run_learning(args.seeds, n_updates, ppo_config, world_config, task_config)
    baseline = run_baseline(args.seeds, args.baseline_steps, world_config, task_config)

    distance = np.asarray(logs["info"]["forward_distance"]).reshape(args.seeds, -1)  # (seeds, lifetime)
    window = max(1, distance.shape[1] // 10)  # the last 10% of each lifetime
    speeds = [forward_speed(d[-window:], sps) for d in distance]
    random_speed = forward_speed(np.asarray(baseline["forward_distance"]), sps)
    result = verdict(speeds, random_speed)
    result["lifetime_steps"], result["window_steps"] = int(distance.shape[1]), int(window)

    np.savez_compressed(out / "logs.npz", forward_distance=distance,
                        fallen=np.asarray(logs["info"]["fallen"]).reshape(args.seeds, -1),
                        baseline_forward_distance=np.asarray(baseline["forward_distance"]))
    plot_curves(logs, random_speed, sps, out / "curves.png")
    median_seed = int(np.argsort(speeds)[len(speeds) // 2])  # a typical bird, not the best
    result["video_seed"] = median_seed
    save_video(jax.tree.map(lambda x: x[median_seed], learners), world_config, task_config, out / "video.gif")
    (out / "verdict.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
