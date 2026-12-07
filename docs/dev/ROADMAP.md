# Roadmap

Status values: `todo` → `planned` (brief approved) → `built` (code + walkthrough done) → `accepted` (reviewed and committed).

Blocks under a milestone are **drafts** until planned: reorder, split, merge or delete them freely.

## M0: Foundations (done before the block process)

| # | Block | Status | Notes |
|---|---|---|---|
| 000 | Egg-survival model | accepted | Walkthrough written after the fact: `blocks/000-egg-model.md` |
| — | Jax2D scaling benchmark | accepted | `benchmarks/jax2d_scaling.py`; feeds decision D-006 |

## M1: NestWorld L0–L2 with a learnability check

Goal: a single-agent side-on world where an agent can choose a site (L0), dig a scrape (L1) and move pebbles into a rim (L2). The milestone ends with a check that the world is learnable, using a **temporary** hand-coded reward that is removed afterwards (see A-008).

| # | Block (draft) | Status | Notes |
|---|---|---|---|
| 001 | World scaffold: Jax2D scene with gravity, ground and env `reset`/`step` | accepted | Must not assume a world layout (D-006 is open) |
| 009 | Renderer: draw a NestWorld state, and save a run of states as a video (GIF) | accepted | Build next, before 002 (numbered 009 so references to later blocks stay valid). A review tool, not part of the env: reads `NestWorldState`, never changes it, and isn't used in training. Pure JAX isn't needed. Adds a plotting dependency (Pillow or matplotlib) to the `dev` extras only. From then on, each block's walkthrough includes a short video (see `README.md`). Prototype: the one-off GIF for block 001 |
| 002 | Agent body and action space | todo | Body shape is a biological choice, so it needs an assumption entry |
| 003 | Diggable ground (L1): ground made of static blocks that digging deactivates | todo | Jax2D fact: deactivating static blocks. The world is ~30 body lengths wide (A-009), so use fine blocks only where digging can happen; keep the rest a few large polygons (cost grows with the square of the slot count) |
| 004 | Pebbles, push and carry (L2): grasp by adding a fixed joint, release by deactivating it | todo | Recompute `collision_matrix` on release |
| 005 | Observations: what the agent senses | todo | Sensory channels are a biological choice |
| 006 | Nest summary: enclosure rays, cover, material lightness, insulation from world state | todo | Feeds `egg_survival` (block 000) |
| 007 | Foraging and egg laying: lifetime episode ends with an egg, which is scored by `egg_survival` | todo | Egg survival is selection only, never a reward. Food depletes near the nest, forcing travel (A-011); `food_eaten` goes in `info`. Food may be cheaper as non-physics items (positions plus an eaten mask) than as Jax2D slots. Likely needs splitting into foraging and egg laying |
| 008 | Temporary reward and learnability check: a simple learner improves within a lifetime | todo | Hand-coded reward lives in a clearly marked, removable module |

## M2: Throughput benchmark

Coarse for now. Measure full NestWorld steps per second with a population, on the GPU workstation, for one world per agent versus small groups per world. This resolves D-006.

## M3: GRN development

Coarse for now. GRN-style growth of the actor, critic and reward networks from a genome (see D-001). It gets broken into blocks once M1 is done.

## Later

Population PPO (`learners/pop_ppo.py`), evolution loop, analysis, experiments.
