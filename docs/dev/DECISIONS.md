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

### D-007: Two E2D-RL environments, each a model system for its own question
- **Date:** 2026-12-08
- **Decision:** E2D_RL has two environments rather than one that tries to answer every question in the manuscript.
  - **ForagerWorld** (Jax2D, side-on physics): an embodied agent learns to move and forage. It is the manuscript's "running insects" experiment, with body-dimension noise as the predictability axis. It keeps the shorebird biped (A-012); plovers forage by run-stop-peck, so learning to move in order to forage fits the animal.
  - **NestWorld** (a grid world in pure JAX): nest building and niche construction. Its predictability axis is variation in the environment between lifetimes (for example climate or predators), with an early cue. It inherits the egg model (block 000), which contains no physics (D-003).
  - Both are used to study prepared learning: motor learning in ForagerWorld, decisions and associations in NestWorld. The same learner, developmental program and evolution loop run in both (D-008), so their results can be compared.
- **Alternatives:** one Jax2D world with both locomotion and nest building (rejected: digging and pebbles add many shape slots, and step cost grows with the square of the slot count, so the manuscript's 1000-run sweep is out of reach); one grid world for everything (rejected: movement is trivial in a grid, so the body-noise experiment loses its independent variable).
- **Why:** biology works the same way: model organisms are chosen because each makes one question tractable. Running the same developmental program in a motor setting and a decision setting also lets us ask whether prepared learning falls off with unpredictability in the same way in both.
- **Effect on earlier decisions:**
  - D-002 (Jax2D) now applies to ForagerWorld only.
  - D-005 (nest levels L0–L2) now applies to NestWorld, on a grid.
  - D-006 (world layout) concerns ForagerWorld only.
  - The existing Jax2D world (blocks 001, 009, the `e2d_rl/envs/nestworld` package) is renamed ForagerWorld. The name NestWorld goes to the new grid environment.
- **Order:** ForagerWorld first, then NestWorld.
- **Block:** roadmap restructure; rename in block 011

### D-008: Environments and developmental programs are swappable behind small interfaces
- **Date:** 2026-12-08
- **Decision:** the learner and the evolution loop see only interfaces, never a specific environment or developmental program.
  - **Environment:** functional (gymnax-style) `reset` and `step`, static observation and action specs (continuous for ForagerWorld, discrete for NestWorld). `step` returns **no reward**, because rewards come from the inherited reward network; it returns per-step logs in `info`. A `lifetime_outcome` function gives the numbers selection reads.
  - **Selection:** each environment maps its lifetime outcomes to a reproduction probability (food and speed-based predation in ForagerWorld; egg survival in NestWorld).
  - **Heritable body traits:** an environment-specific pytree. The evolution loop only crosses it over and mutates it.
  - **Developmental program:** `init(genome)`, `grow(dev_state, feedback)` for growth in early life with learning feedback, and `express(dev_state, obs_spec, action_spec)`, which returns actor, critic and reward-network parameters. The GRN (D-001) is one implementation. A direct-encoding control (genome = weights, no development) is another, so development can be switched off, as the manuscript's section on developmental bias asks.
- **Alternatives:** write the learner and evolution loop for ForagerWorld and generalise later (rejected: comparing the two environments only means something if all other code is identical, and a refactor done later is where differences slip in).
- **Why:** comparing across environments and switching development off and on are both part of the science.
- **Block:** M2 (environment interface), M3 (developmental program interface)
