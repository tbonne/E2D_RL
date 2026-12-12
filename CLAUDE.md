# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

E2D_RL: tools to better understand the ecology, evolution, and development of behaviour in reinforcement learning agents.

The main project is a code base that allows users to add an RL algorithm (e.g., PPO, TD-MPC2) and select from E2D-RL environments to then run simulated evolution to shape the development new generations of RL agents. 

## Documentation

A manuscript describing the E2D_RL approach is available in documents/RL_eco_evo_devo_Nov20_2026.docx (relative to the repo root). This manuscript can be used to get the requirements of an E2D_RL approach. Read it as text with `textutil -convert txt -stdout <file>` on macOS or `pandoc -t plain <file>` on Linux. The `documents/` folder is gitignored, so it may be missing on a fresh clone or another machine; if so, ask for it rather than guessing its contents.

A more general document of the main interests that this project serves is available in the book: documents/The_animal_in_AI_Nov11_2026.docx

Documents should not be added to git.

## Guard rails

Any assumptions that touch on the ecological or biological validity of an animal learning in an environment should be checked with me.
Record each one in `docs/dev/ASSUMPTIONS.md` as `proposed`; only I mark them approved.

## How we work: small blocks

Code is built in blocks of one concept each (about 50–150 lines plus tests), following the loop in `docs/dev/README.md`: brief → my approval → build → walkthrough → my acceptance → one commit. The slash commands `/block-plan`, `/block-build`, `/block-review` and `/decision` carry out the steps. Do not write code for a block whose brief I haven't approved. Do not grow a block beyond its brief; add extra work to `docs/dev/ROADMAP.md` instead. Do not commit until I accept. Design decisions go in `docs/dev/DECISIONS.md`.

## Design constraints for any E2D environment

The manuscript defines what counts as an Eco-Evo-Devo RL environment. The framework and every environment should respect these rules:

- **Ecological plausibility:** the environment mimics a known animal's ecology. Avoid shared/centralized policies, rewards, or experience across individuals. Each agent learns independently.
- **Environment-driven selection:** reproduction probability comes from in-lifetime behaviour and outcomes.
- **Darwinian, not Lamarckian, inheritance:** learned weights and experience must never pass to offspring. Only the inherited encoding (genome) is passed on, plus explicitly modelled extra-genetic channels if added (epigenetics, social learning, niche construction).
- **Indirect encoding:** parents pass a compact genome that a developmental program uses to *grow* the network. This creates the genome bottleneck. Do not copy network parameters directly.
- **Inherited reward function:** no hand-coded rewards. The reward function is itself grown from the genome and takes observations and actions as inputs.
- **Grown networks with environmental feedback:** the neural substrate grows during early life, and agent–environment interaction (e.g. learning gradients) can influence growth.

## Two E2D-RL environments (D-007)

Each environment is a model system for its own question in the manuscript, rather than one world that tries to answer them all. Both are used to study prepared learning, and the same learner, developmental program and evolution loop run in both, so results can be compared across them.

- **ForagerWorld** (`e2d_rl/envs/foragerworld`, Jax2D, side-on physics), **built first (M1)**. A shorebird-like biped (A-012) learns to move in order to forage. It adapts the manuscript's "running insects" experiment (below): body-dimension noise is the predictability axis, and selection uses food eaten plus predation risk tied to top speed.
- **NestWorld** (grid world, pure JAX, M5): nest building and niche construction. Its predictability axis is variation in the environment between lifetimes (climate or predators) with an early cue. A lifetime ends with an egg whose survival (`e2d_rl/envs/egg_model.py`) is a selection signal only, never a reward. Nests that stay in the world could give ecological inheritance.

**Swappable parts (D-008).** The learner and evolution loop see only interfaces:
- Environment: functional `reset`/`step` with observation and action specs. `step` returns **no reward** (rewards come from the inherited reward network). Per-step logs go in `info`, and `lifetime_outcome` gives what selection reads.
- Selection: each environment maps lifetime outcomes to reproduction probability.
- Heritable body traits: an environment-specific pytree that evolution crosses over and mutates.
- Developmental program: `init` / `grow` / `express`. The GRN is one implementation, and a direct-encoding control lets development be switched off.

**Development (D-001):** a GRN-style recurrent network, not a tNDP. Each neuron cell has a gene-expression vector updated by one shared inherited regulatory matrix. Weights are `g_iᵀ B g_j`. A survival gene masks neurons. Morphogens split cells into actor, critic and reward-function tissues.

**Stack:** JAX throughout. Each agent learns with its own parameters, and the population is a `vmap` axis. Network size varies through masks over a fixed maximum cell count, because JAX needs static shapes.

### ForagerWorld: Jax2D facts (checked)
- Shapes and joints are preallocated slots with `active` flags.
- Grasping: add a fixed joint at runtime.
- Release: set the joint's `active` to false, then recompute `collision_matrix` with `calculate_collision_matrix`.
- Digging: deactivate static ground blocks.
- Step cost grows roughly with the square of the number of shape slots, so 100 agents cannot share one world.
- **Open decision (D-006):** one world per agent versus small groups per world. Decide from `benchmarks/jax2d_scaling.py` run on the GPU workstation. Until then, keep env code agnostic to layout.

### NestWorld: egg model and nest ladder
- **Egg model / env boundary (D-003):** the egg model contains no physics. The environment reduces a nest to a few summary numbers (`enclosure` via `enclosure_from_rays`, `cover`, `material_lightness`, `insulation`, plus enclosure before/after for stability), and `egg_survival` maps them to a probability. Parameters live in the `EggModelParams` chex dataclass. Keep it pure JAX so it stays `jit`/`vmap`-able across the population (a test checks this). `incubation_hours` and `dt_hours` set the scan length via Python `int()`, so they must stay static Python floats (never traced or vmapped); likewise `enclosure_after_shake=None` is a Python-level branch.
- **Egg model:** `p_survive = (1 − p_pred)·p_thermal·p_stable`, anchored in the piping plover trade-off. Lighter material keeps the egg cooler but is less cryptic, so the best material is of intermediate lightness. `tests/test_egg_model.py` checks this.
- **Nest ladder:** L0 site choice → L1 scrape (dig) → L2 pebble rim (push/carry) → L3 sticks → L4 mud → L5 composite. The paper's scope is L0–L2, built on the grid.

## Original manuscript experiment ("running insects")

- MuJoCo Ant with food pellets placed randomly on a 30×30 landscape. Each individual's body dimensions are the parent's plus noise. The **body-noise magnitude is the main independent variable**: it sets how predictable the environment is.
- Selection: reproduction probability scales with food collected over the lifetime. At three random times per generation, relative predation risk is tied to the max speed reached so far.
- Development: a transformer-based neural developmental program (tNDP; alternatives considered are L-NCA and L-GRN) grows the PPO actor/critic and the reward function over the first part of life, using gradient feedback. Inputs are a 64×64 visual observation, proprioception (relative body positions, angular momenta), and the previous action.
- Evolution: 100 ants per generation for 100 generations. Survivors are paired. Genome: per-gene crossover, mutation probability 0.1 plus noise. Body dimensions: per-dimension crossover, mutation probability 0.5 plus noise.
- Sweep: 1000 runs across body-mutation magnitudes. Log food and distance per step within each lifetime, not just totals, because prepared learning is measured as how quickly early-life performance improves.
- Keep the best ant from each run. Then probe the value and reward functions with fixed visual and proprioceptive inputs to test whether they converge across runs.

## Observability

Code additions and changes should be done in way that explains what is being added and why. Writing code should prioritize readability, unless it severely affects runtime speed.

## Testing

Test cases should be added to ensure that the code functions as intended


## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # setup (Python 3.11)
.venv/bin/python -m pytest                                    # all tests
.venv/bin/python -m pytest -m "not slow"                      # quick check (~1 min); the full suite is still the gate
.venv/bin/python -m pytest tests/test_egg_model.py::test_plover_tradeoff_gives_intermediate_best_lightness  # one test
.venv/bin/python benchmarks/jax2d_scaling.py                  # physics speed vs scene size
```

Jax2D imports `chex` without declaring it as a dependency, so `pyproject.toml` lists it explicitly. JAX is pinned `<0.12` because 0.12 removed 2D `jnp.cross`, which Jax2D uses; don't lift the pin without checking Jax2D. On Apple Silicon, JAX runs on the CPU, so benchmark speeds there are not representative of the GPU workstation. The plain `jax` dependency is CPU-only; on an NVIDIA machine install the CUDA build too (e.g. `.venv/bin/pip install -U "jax[cuda12]"`) and confirm with `python -c "import jax; print(jax.default_backend())"`. The benchmark prints the backend it ran on.

## Current state

Project status and the next blocks live in `docs/dev/ROADMAP.md`; keep that file, not this one, up to date. Planned layout: `e2d_rl/{envs/foragerworld, envs/nestworld, bodies, development/grn.py, learners/pop_ppo.py, evolution, analysis, experiments}`.
