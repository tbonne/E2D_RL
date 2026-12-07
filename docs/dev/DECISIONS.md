# Decisions

Each entry has: date, decision, alternatives considered, reason, related block. Entries are not edited after the fact. To change a decision, add a new entry that supersedes the old one.

Entries D-001 to D-005 record decisions made before this log existed. Their dates are the date of the first commit that reflects them.

---

### D-001: Development uses a GRN-style network, not a tNDP
- **Date:** before 2026-12-07
- **Decision:** each neuron cell has a gene-expression vector, updated by one shared inherited regulatory matrix. Weights are `g_iᵀ B g_j`. A survival gene masks neurons. Morphogens split cells into actor, critic and reward-function tissues.
- **Alternatives:** the transformer-based NDP (tNDP) from the manuscript's ant experiment, and L-NCA or L-NDP.
- **Why:** The simplicity of the inherited regulatory matrix appraoch, and it's similarity to RNNs that are used with real biological gene regulatory networks are both good reasons to go this route.
- **Block:** M3

### D-002: Physics uses Jax2D, side-on 2D with gravity
- **Date:** before 2026-12-07
- **Decision:** NestWorld is built on Jax2D.
- **Alternatives:** MuJoCo (used in the manuscript's ant experiment).
- **Why:** pure JAX, so the population can be `vmap`ped on the GPU. It supports runtime joints (grasping) and deactivating shapes (digging).
- **Block:** M1

### D-003: The egg model contains no physics
- **Date:** 2026-12-07 (commit f8c9904)
- **Decision:** the environment reduces a nest to a few summary numbers, and `egg_survival` maps them to a probability.
- **Alternatives:** simulating predators and heat directly in the physics world.
- **Why:** it works with any world layout, can be unit-tested on its own, and stays `jit`/`vmap`-able.
- **Block:** 000

### D-004: JAX is pinned `<0.12`
- **Date:** 2026-12-07
- **Decision:** `jax>=0.10,<0.12` in `pyproject.toml`.
- **Why:** JAX 0.12 removed 2D `jnp.cross`, which Jax2D uses.
- **Revisit when:** Jax2D releases a fix.

### D-005: The paper's scope is nest levels L0–L2
- **Date:** before 2026-12-07
- **Decision:** site choice, scrape and pebble rim. L3–L5 (sticks, mud, composite) come later.
- **Block:** M1

### D-006: World layout, one world per agent versus small groups per world — OPEN
- **Status:** open. Decide from `benchmarks/jax2d_scaling.py` and the M2 benchmark, run on the GPU workstation.
- **Known:** Jax2D step cost grows roughly with the square of the number of shape slots, so 100 agents cannot share one world.
- **Until decided:** env code stays agnostic to layout.
