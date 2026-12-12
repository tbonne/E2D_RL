# Block 015: Locomotion learnability check

**Status:** accepted (2026-12-12)
**Files:** `e2d_rl/learnability/locomotion_check.py`, `tests/test_locomotion_check.py`, `pyproject.toml` (matplotlib in the `viz` and `dev` extras), `.gitignore` (`runs/`)
**Decisions:** none new; D-008 (learner and task meet only through `reset`/`step`) · **Assumptions:** A-008, A-016, A-017 (task), A-018, A-019 (learner); no new ones

---

## Brief

**Goal.** Run the block 014 PPO learner on the block 010 walking task for a 200,000-step lifetime with 5 seeds on the GPU workstation, and decide, against a bar set before looking, whether the block 002 body can learn to walk forward within one lifetime.

**Why.** This is the question the roadmap's original block 010 asked: catch a body that is hard to learn *before* foraging (007), predation (012) and evolution are built on it. If it passes, M1 continues with senses (005) and food (007). If it fails, the lead decides between shaping, rhythm generators (CPGs, see Later), tuning or body changes, as new blocks. E2D rules it touches:
- **Inherited reward function:** the run uses the temporary forward-distance reward (A-008). The script lives in the temporary `learnability/` package, so the existing test that nothing outside it imports it covers this script too.
- **Each agent learns independently:** the 5 seeds are 5 independent birds under `vmap`, each with its own parameters, senses statistics and world; block 014 tests this independence.
- **Per-step logs:** the manuscript measures prepared learning as how fast performance improves early in life, so the check keeps forward distance at **every step** of every lifetime, not just totals.

**The bar** (set by the lead in the block 010 brief, questions 2 and 5): over the **last 10% of the lifetime** (the final 20,000 steps), a bird's mean forward speed is **at least 0.2 body lengths/s** (≈ 3.6 cm/s for a real plover) **and at least 5× the random baseline's** speed. The body counts as learnable if **at least 3 of 5 seeds** pass. Speed is measured on the bird's own training stream: its exploring, still-learning behaviour, which is what its real lifetime will be.

**Measured cost** (scratch benchmark, 2026-12-11, RTX 4090): one bird learns at about 69 steps/s, so 200k steps take ~48 min. Five birds under `vmap` run at ~53 steps/s each (~264 in total), so **all five seeds take ~1 hour**, plus ~2 min to compile. Each env step runs 4 Jax2D physics steps, which dominate.

**Inputs → outputs.**
- `run_learning(seeds, n_updates, ppo_config, world_config, task_config) -> (learners, logs)`. Builds `env_reset` and `env_step` from the 010 task with `functools.partial`, then `jit(vmap(...))` of `ppo.init_learner` + `ppo.train` over one key per seed. `logs` has a leading seed axis; per step it holds `reward`, `done` and the task `info` (`forward_distance`, `torso_x`, `torso_height`, `fallen`, `hit_wall`), shaped `(seeds, n_updates, rollout_steps)`.
- `run_baseline(seeds, n_steps, world_config, task_config) -> logs`. `loco.run_lifetime(random_policy, ...)` under `vmap` over seeds, shaped `(seeds, n_steps)`.
- `forward_speed(forward_distance, steps_per_second) -> float`. Mean body lengths per second over the steps given.
- `verdict(learned_speeds, random_speed, bar=0.2, ratio=5.0, needed=3) -> dict`. Which seeds pass, how many, and whether the body is learnable.
- `plot_curves(logs, baseline_speed, path)`. A PNG: forward speed per update (one point every 2048 steps ≈ 2.3 simulated minutes) against lifetime step, one line per seed, with the random baseline and the 0.2 bar drawn in, and a second panel with the fraction of time fallen.
- `save_video(learner, path, n_steps=300)`. Runs the trained policy of one bird (the median-speed seed, so the video is typical rather than the best case) for 20 s with the block 009 renderer.
- `main()`. Command line: `python -m e2d_rl.learnability.locomotion_check --seeds 5 --steps 200000 --out runs/015`. It writes `logs.npz` (per-step forward distance and fallen for each seed, plus the baseline), `curves.png`, `video.gif` and `verdict.json`, and prints the verdict.

**Design choices.**
- **The bar is fixed before the run, and the brief states what happens on a fail.** If the default PPO settings fail, the build reports the failure as the result. It does not try more settings until the bar is passed, because that would turn "learnable" into "learnable after tuning we didn't record". Any follow-up (tuning, shaping, CPGs) becomes its own block with its own decision. See question 1.
- **Measure speed on the training stream, not with a separate test of the frozen policy.** The bird's real lifetime has no separate test phase, and the manuscript's prepared-learning measure is in-lifetime performance. Rejected: evaluating the deterministic mean policy afterwards. That number could look better than the bird ever behaved. It is still shown in the video, which uses the stochastic policy too.
- **The random baseline runs for 20,000 steps per seed, not 200,000.** A random policy doesn't change over time, so 20k steps (the same length as the "last 10%" window) estimate its speed well and save about 50 minutes. Rejected: running the full 200k.
- **Five seeds in one `vmap`.** It is about 4× faster in total than five separate runs (264 vs 69 steps/s). Rejected: separate runs, which would take ~4 hours.
- **matplotlib for the plot,** added to the `viz` and `dev` extras, not to the core dependencies (training never plots). Rejected: drawing the curves by hand with Pillow, which is about 30 lines to maintain for one figure.
- **Outputs go to `runs/` (git-ignored).** Run results are data, not code. The walkthrough reports the numbers and embeds nothing large. Rejected: committing `logs.npz` (~8 MB).
- **Inside the temporary `learnability/` package.** The script only makes sense with the temporary reward. Rejected: `e2d_rl/experiments/`, which the roadmap reserves for evolution experiments.

**Biological assumptions.** None new. The run uses the approved A-008, A-016 and A-017 (task) and A-018 and A-019 (learner). The verdict's bar is the lead's (0.2 body lengths/s).

**Out of scope.**
- Tuning PPO, reward shaping, rhythm generators or body changes. If the check fails, these are proposed as new blocks, not tried here.
- Probing what the gait looks like in detail (stride length, duty factor), or running more than 5 seeds.
- Speeding up Jax2D or the learner.

**Test plan** (`tests/test_locomotion_check.py`; the real 1-hour run happens in the build and is reported in the walkthrough, not in pytest):

| Test | Behaviour it shows |
|---|---|
| `test_forward_speed_converts_distance_to_body_lengths_per_second` | 150 steps of 0.02 body lengths each at 15 steps/s is 0.3 body lengths/s |
| `test_verdict_applies_the_bar` | Made-up speeds: 3 seeds at 0.25 and 2 at 0.1, random at 0.02, gives "learnable" with 3 passing; raising the random speed to 0.06 (so 5× is 0.3) makes every seed fail the ratio and the verdict "not learnable" |
| `test_short_run_has_the_right_shapes` (slow) | `run_learning` with 2 seeds, 2 updates of 64 steps, and `run_baseline` with 2 seeds × 50 steps give logs of shape `(2, 2, 64)` and `(2, 50)`, all finite, and the two seeds differ |
| `test_main_writes_every_output` (slow) | `main` with a tiny budget writes `logs.npz`, `curves.png`, `video.gif` and `verdict.json` to a temporary folder; the JSON holds one speed per seed and a boolean verdict |

**Questions for the lead.**
1. **If the defaults fail.** I propose to report a fail as the result and stop, rather than tune until it passes. Would you like a small, pre-declared fallback instead? For example: if the defaults fail, one more run with a higher starting exploration (`init_log_std` 0.0 instead of −0.5) and `entropy_coef` 0.01, both recorded in the walkthrough as a second, separately reported attempt. **Lead (2026-12-11):** Report the fail; no fallback run.
2. **Which bird goes in the video.** I propose the median-speed seed, so the video shows a typical outcome. Would you rather see the best one, or both? **Lead (2026-12-11):** Median seed.
3. **matplotlib.** OK to add it to the `viz` and `dev` extras? **Lead (2026-12-11):** matplotlib is fine.

---

## Walkthrough

**Result in one line.** The bar is passed by all 5 seeds (speed 0.29–0.32 body lengths/s, against 0.026 for the random baseline), **but the birds crawl instead of walking.** The torso tips up onto the head, and the legs push the body along. The birds spend about 87% of the scoring window fallen. The lead decided on 2026-12-12 to keep 015's verdict as it stands and to fix the body in a new block, 016, which also adds an "upright" criterion to this check.

**Reading order** in `e2d_rl/learnability/locomotion_check.py`:
1. **Module docstring.** The question, the bar fixed before the run, and the rule that a fail is reported rather than tuned away.
2. **`_task_fns`.** Builds the 010 task's `env_reset` and `env_step` for a given world and task config. This is the only point where the learner and the task meet (D-008).
3. **`run_learning`.** One `lifetime(key)` is `ppo.init_learner` followed by `ppo.train`. It runs under `jit(vmap(...))` over 5 keys, so the 5 birds learn in parallel, but each has its own parameters, sense statistics and world.
4. **`run_baseline`.** The random policy over 20,000 steps per seed, with its own key (`PRNGKey(1)`), so it doesn't share random draws with the learners.
5. **`forward_speed` and `verdict`.** These turn distance per step into body lengths per second, then apply the lead's bar.
6. **`plot_curves` and `save_video`.** The review outputs: speed and time fallen per update, and 20 s of the median bird.
7. **`main`.** Runs everything above, takes the last 10% of each lifetime as the scoring window, and writes `logs.npz`, `curves.png`, `video.gif` and `verdict.json` to `--out`.
8. **`tests/test_locomotion_check.py`.**

**Key lines.**
- `jax.jit(jax.vmap(lifetime))(jax.random.split(jax.random.PRNGKey(0), seeds))`: the seed axis is the only thing shared, and it is a batch axis. Nothing in `lifetime` reduces across it, so no bird sees another's experience. Block 014's `test_agents_learn_independently_under_vmap` checks this property of `ppo.train`.
- `n_updates = math.ceil(args.steps / ppo_config.rollout_steps)`: a lifetime is a whole number of learning bouts, so 200,000 becomes 98 × 2048 = 200,704 steps.
- `distance = ...reshape(args.seeds, -1)` then `d[-window:]`: the scoring window is the last 10% of each bird's own **training stream**, measured while it is still exploring, as the brief chose. There is no separate test of a frozen policy.
- `abs(random_speed)` in `verdict`: a random bird drifting backwards can't make the ratio test easier.
- `np.argsort(speeds)[len(speeds) // 2]`: the video shows the median bird (seed 1), not the best.
- `matplotlib.use("Agg")` is set inside `plot_curves`, so importing the module never opens a display and training code never needs matplotlib.

**See it run.** The real check took 77 min 50 s on the RTX 4090. The log is in `runs/015/run.log`.
```bash
.venv/bin/python -m e2d_rl.learnability.locomotion_check --seeds 5 --steps 200000 --out runs/015
```
`runs/015/verdict.json`:

| Seed | Speed, last 10% (BL/s) | Passes | Fallen, first 10% | Fallen, last 10% | First update at ≥ 0.2 BL/s |
|---|---|---|---|---|---|
| 0 | 0.297 | ✓ | 0.23 | 0.87 | step 108,544 |
| 1 (video) | 0.303 | ✓ | 0.20 | 0.88 | step 104,448 |
| 2 | 0.312 | ✓ | 0.23 | 0.89 | step 96,256 |
| 3 | 0.287 | ✓ | 0.20 | 0.85 | step 102,400 |
| 4 | 0.323 | ✓ | 0.18 | 0.89 | step 96,256 |
| random | 0.026 | — | | | |

The verdict is 5 of 5 passing, so the body counts as learnable by the brief's bar. All 5 curves rise smoothly from about 0.05 to about 0.3 BL/s. The 5 seeds are close together (`runs/015/curves.png`, copied to `videos/015-curves.png`). The fallen fraction rises in step with speed, which points to the faster gait being a fallen one.

A quick look at the logs:
```python
import numpy as np
d = np.load("runs/015/logs.npz")           # forward_distance, fallen: (5, 200704); baseline: (5, 20000)
print(d["fallen"][:, -20070:].mean(1))     # time fallen in the scoring window, per seed
```

**Video.** `/data/tyler/data/E2D_RL/videos/015-median-bird-after-learning.gif`: seed 1 after its lifetime, 20 s, stochastic policy. **Look for:**
- Within the first 5 s the bird pitches forward. The torso ends up nearly vertical with the head on the ground.
- From then on the legs push it forward in short shoves. It covers about 6 body lengths in 20 s and never stands up again.

The video confirms what the fallen curve suggests: the bird learned to crawl, not to walk.

**Why it crawls** (as discussed with the lead on 2026-12-12):
- Both legs hang from one hip point at the middle of the torso, while the head and neck sit at its front end. The centre of mass is therefore ahead of the hip, and the body is always rotating forward.
- The ankles are fixed, so nothing can shift weight within the foot.
- The hip motors are the weakest (A-015), and they are what has to hold the torso's pitch.
- Lying on the head is stable, and it still lets the legs push. With a reward that only counts forward movement of the torso, nothing makes standing worth the effort.

**How the tests show it works** (`tests/test_locomotion_check.py`: 4 tests. The full suite, 60 tests, passes in 16 min 22 s):

| Test | Behaviour checked |
|---|---|
| `test_forward_speed_converts_distance_to_body_lengths_per_second` | 150 steps of 0.02 body lengths at 15 steps/s give 0.3 BL/s |
| `test_verdict_applies_the_bar` | 3 seeds at 0.25 and 2 at 0.1, with random at 0.02, give 3 passing and learnable. With random at 0.06, the ratio test needs 0.3, so none pass. With random at −0.06, still none pass, because the absolute value is used |
| `test_short_run_has_the_right_shapes` (slow) | 2 seeds × 2 updates × 64 steps give logs of shape `(2, 2, 64)`, all finite, and the two birds differ. The baseline has shape `(2, 50)` |
| `test_main_writes_every_output` (slow) | A tiny `main` run writes all 4 files. The JSON matches what `main` returns and has one speed per seed, and `logs.npz` holds `(2, 128)` per-step distances |

**E2D rules check.**
- **Independent learning:** each of the 5 birds has its own parameters, optimiser, sense statistics, world and random key. `vmap` only batches them together. No reduction across birds is made during learning; the averages across seeds are taken afterwards, for the verdict and the plot.
- **Inherited reward:** not yet. The run uses the temporary forward-distance reward (A-008) from the `learnability/` package. The existing test that nothing outside that package imports it also covers this script. The crawl shows why the lead wants food, not distance, to decide what is worth doing (blocks 007 and 008, reworked).
- **Selection driven by the environment, Darwinian inheritance, indirect encoding, grown networks:** not touched. There is no evolution or development here.
- **Per-step logs** (the manuscript's measure of prepared learning): forward distance and fallen are saved for every step of every lifetime in `logs.npz`.

**Differences from the brief.**
- `main` has two extra options, `--baseline-steps` and `--rollout-steps`, so the tests can run the whole pipeline in seconds. Their defaults are the brief's values.
- `verdict` uses `|random_speed|`, which the brief didn't specify.
- A lifetime is 200,704 steps (98 whole updates), not exactly 200,000. The scoring window is 20,070 steps.
- `plot_curves` and `save_video` take the configs and `sps` as arguments, which the brief's shorter signatures left implicit.
- `verdict.json` also records `lifetime_steps`, `window_steps` and `video_seed`.
- The run took 78 min, not about 60. Part of that time the GPU was shared with the slow tests.
- The run log was moved to `runs/015/run.log`.

**Open questions.**
1. **Accept 015 as it stands?** The check did what it was built to do: it passed by its bar and it exposed the crawl. I propose accepting it unchanged and adding the upright criterion in block 016 (already on the roadmap), not reopening 015. **Lead (2026-12-12):** agreed in discussion that the body is fixed in 016, which adds the upright criterion and re-runs this check; 015 accepted unchanged with `/block-commit 015`.
2. **Upright criterion threshold for 016.** I suggested "fallen less than 20% of the scoring window". The current birds fall about 20% of the time *before* they learn, so 20% is roughly the level of an untrained bird. Is that strict enough, or should it be lower, for example 10%? This can be settled in the 016 brief. **Moved to the 016 brief (2026-12-12):** it sets 016's bar and does not change 015.
