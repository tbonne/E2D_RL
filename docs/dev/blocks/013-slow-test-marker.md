# Block 013: Slow-test marker for quick local checks

**Status:** accepted (2026-12-11; brief approved 2026-12-11)
**Files:** `pyproject.toml` (marker registration), `tests/test_biped.py`, `tests/test_foragerworld_world.py`, `tests/test_foragerworld_render.py`, `tests/test_learnability_locomotion.py` (markers only), `tests/test_suite_markers.py` (new), `CLAUDE.md` (Commands), `docs/dev/README.md` (rule for new tests)
**Decisions:** none new · **Assumptions:** none

---

## Brief

**Goal.** Tag the tests that take many seconds with a `slow` pytest marker, so a quick check (`pytest -m "not slow"`) runs in about a minute, while plain `pytest` still runs everything.

**Why.** The lead asked for this at the block 002 review, and moved it ahead of block 014 because 014 adds training tests. The full suite now takes **11 min on the GPU workstation** (measured 2026-12-11 with `--durations=0`), up from 1.5 min before block 002. Almost all of that time is JAX compiling Jax2D rollouts, not running them. A quick check makes it cheap to run tests while building a block, without weakening the gate: `/block-build` and `/block-commit` still run the full suite. No E2D design rule is touched: this block changes how tests are selected, not what any code does.

**What the timings show** (the full list is in the walkthrough when built). The tests fall into two clear groups with nothing in between:
- **≥ 15 s each (16 tests, about 10 of the 11 minutes):** every test that compiles a multi-step Jax2D rollout. Biped: `test_each_action_moves_its_own_joint` (185 s), `test_actions_are_clipped_and_joint_limits_hold` (65 s), `test_random_actions_stay_physical`, `test_body_params_vmap_over_different_bodies`, `test_feet_are_fixed_to_shanks`, `test_zero_action_holds_a_standing_posture`. World: `test_reset_and_step_work_under_jit_and_vmap`, `test_dropped_object_falls_and_rests_on_ground`. Renderer: `test_unstack_splits_a_scan_rollout` (its own call is 0.1 s, but its fixture compiles a 20 s rollout that no other test uses). Learnability: everything except the reward and senses tests (`test_baselines_run_and_do_not_walk`, `test_task_works_under_jit_and_vmap`, `test_fall_is_logged_but_does_not_reset`, `test_standing_bird_observation_is_near_rest`, `test_episode_resets_after_episode_steps`, `test_episode_resets_near_a_wall`, `test_env_step_stays_reward_free`).
- **≤ 4.5 s each (28 tests):** all egg-model tests, the reset and slot tests, single-step world tests, renderer drawing tests, the body-spawn, collision and spawn-position tests, and the learnability reward and senses tests.

**Inputs → outputs.**
- `pyproject.toml`, `[tool.pytest.ini_options]`: `markers = ["slow: compiles a multi-step Jax2D rollout (>10 s); skip with -m \"not slow\""]` and `addopts = "--strict-markers"`, so a misspelt marker is an error rather than a silently unmarked test.
- `@pytest.mark.slow` on the 16 tests above. No test body changes.
- `CLAUDE.md`, Commands: one new line, `.venv/bin/python -m pytest -m "not slow"   # quick check (~1 min); the full suite is still the gate`.
- `docs/dev/README.md`, Rules: one new line: a test that takes more than 10 s on the workstation gets `@pytest.mark.slow`; `/block-build` and `/block-commit` always run the full suite.
- `tests/test_suite_markers.py`: three small tests (see the test plan).

**Design choices.**
- **Slow tests run by default; the quick check opts out with `-m "not slow"`.** Rejected: skipping slow tests by default with a `--runslow` flag in a `conftest.py`. That makes the short command the default and the gate the exception, so a forgotten flag in `/block-commit` would let rollout tests silently stop running. The roadmap row also asks for `-m "not slow"`.
- **Threshold of 10 s, counting fixture setup a test triggers on its own.** The gap in the timings is between 4.5 s and 15 s, so any threshold in that range gives the same split. The fixture rule is why `test_unstack_splits_a_scan_rollout` is slow. Rejected: marking whole files slow (`pytestmark`), which would also drop quick, useful tests such as the spawn and collision checks in `test_biped.py`.
- **`--strict-markers`.** A typo like `@pytest.mark.slwo` would otherwise only warn, and the test would quietly stay in the quick run. Rejected: no strictness (the default).
- **Mark tests; don't speed them up.** Shortening rollouts or caching compiled code would change what the tests do or how they run, which is beyond this block's brief (see Out of scope and question 2).

**Biological assumptions.** None. This block doesn't touch the agents or the world.

**Out of scope.**
- Making the slow tests faster (shorter rollouts, sharing compiled functions between tests).
- JAX's persistent compilation cache, which could make repeat runs of the *full* suite much faster (see question 2).
- CI configuration (the repo has none).
- Changing the `/block-build` or `/block-commit` steps: they keep running the full suite.

**Test plan** (`tests/test_suite_markers.py`; each runs pytest's collection only, which takes seconds and compiles nothing):

| Test | Behaviour it shows |
|---|---|
| `test_slow_marker_is_registered_and_strict` | `pyproject.toml` registers a `slow` marker and turns on `--strict-markers` |
| `test_quick_run_keeps_tests_from_every_file` | `pytest --collect-only -m "not slow"` still collects at least one test from every `tests/test_*.py` file, so no part of the code goes untested in a quick check |
| `test_default_run_still_includes_slow_tests` | Plain collection finds more tests than `-m "not slow"`, and includes `test_each_action_moves_its_own_joint`: slow tests aren't skipped by default |

The build will also report the measured time of `pytest -m "not slow"` (expected about 1 min) and confirm that the full suite still passes with the same 44 tests plus the 3 new ones.

**Questions for the lead.**
1. **The 10 s threshold.** Is 10 s on the workstation the right line for "slow"? With today's timings any value between 5 s and 15 s gives the same split. **Lead (2026-12-11):** 10 s is fine.
2. **Compilation cache, as a later block?** JAX can save compiled functions to disk and reuse them across runs. Since the time goes on compiling, this could also cut the *full* suite from 11 min to perhaps a few minutes on repeat runs. I'd add it to the roadmap as its own small block rather than fold it in here. Do you want that? **Lead (2026-12-11):** no; not added to the roadmap.

---

## Walkthrough

**Reading order.**
1. **`pyproject.toml`, `[tool.pytest.ini_options]`.** Registers the `slow` marker with a one-line description, and turns on `--strict-markers`. The comment above says why the marker exists and that plain `pytest` is still the gate.
2. **The four test files.** Each slow test now has `@pytest.mark.slow` directly above its `def` (below any `@pytest.mark.parametrize`, though none of the 16 has one). No test body changed. The split, from the 2026-12-11 timings on the workstation:

   | File | Slow (marked) | Quick |
   |---|---|---|
   | `test_biped.py` | 6: each-action (185 s), clipping and limits (65 s), random actions, vmap bodies, fixed feet, zero-action posture | 3: spawn standing, no self-collision, spawn position |
   | `test_foragerworld_world.py` | 2: jit and vmap, dropped object rests | 7 |
   | `test_foragerworld_render.py` | 1: unstack (its fixture compiles a 20 s rollout no other test uses) | 6 |
   | `test_learnability_locomotion.py` | 7: all that step the task | 3: reward, senses, nothing imports learnability |
   | `test_egg_model.py` | 0 | 9 |

3. **`tests/test_suite_markers.py`.** Three tests that ask pytest which tests it *would* run (`--collect-only`), in a subprocess, without running or compiling anything.
4. **`CLAUDE.md` (Commands) and `docs/dev/README.md` (Rules).** The quick-check command, and the 10 s rule for marking future tests.

**Key lines.**
- `addopts = "--strict-markers"`: without it, a typo such as `@pytest.mark.slwo` only gives a warning, and that test silently stays in the quick run. With it, collection fails.
- `markers = ["slow: ... skip with -m \"not slow\""]`: the description shows in `pytest --markers`, so the command to skip them is discoverable from pytest itself.
- In `collect`, `cwd=ROOT` and `sys.executable`: the subprocess runs the same Python (the venv) from the repo root, so it reads the same `pyproject.toml` whether the tests are started from the root or from elsewhere.
- `quick_files == all_files` in `test_quick_run_keeps_tests_from_every_file`: this is what stops a future block from marking a whole file slow by accident. Every test file must keep at least one quick test. A new test file whose tests are all slow will fail it, which is deliberate: add one quick check (e.g. shapes, a single step) to the file.

**See it run.**
```bash
.venv/bin/python -m pytest -m "not slow"     # 31 passed, 16 deselected in 1 min 40 s
.venv/bin/python -m pytest                   # 47 passed in 10 min 55 s (the gate)
.venv/bin/python -m pytest -m slow --collect-only -q   # lists the 16 slow tests
.venv/bin/python -m pytest --markers | head -3         # shows the slow marker's description
```

**Video.** None: this block doesn't change what happens in the world.

**How the tests show it works** (`tests/test_suite_markers.py`; all quick, each a few seconds):

| Test | Behaviour checked |
|---|---|
| `test_slow_marker_is_registered_and_strict` | `pyproject.toml` registers a marker starting `slow:` and `addopts` contains `--strict-markers` |
| `test_quick_run_keeps_tests_from_every_file` | The set of files with at least one test in the quick run equals the set of all `tests/test_*.py` files |
| `test_default_run_still_includes_slow_tests` | Plain collection finds more tests than the quick run, and `test_each_action_moves_its_own_joint` is in the first and not the second |

Full suite: 47 passed (44 existing + 3 new) in 10 min 55 s. Quick check: 31 passed, 16 deselected, in 1 min 40 s.

**E2D rules check.** No E2D rule is touched: only how tests are selected changes. No production code, agent, world, reward or selection code was edited. The full suite is still run by `/block-build` and `/block-commit`, so no test stops guarding the rules it checks (for example `test_env_step_stays_reward_free` and `test_nothing_outside_learnability_imports_it` still run there; the second is also in the quick check).

**Differences from the brief.**
1. **The quick check takes 1 min 40 s, not about 1 min.** Most of it is the first tests in each file compiling `reset` and a single step, which the quick tests need too. It is still about 6.5× faster than the full suite.

**Open questions.** None.

