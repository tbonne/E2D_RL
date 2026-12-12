# Roadmap

Status values: `todo` → `planned` (brief approved) → `built` (code + walkthrough done) → `accepted` (reviewed and committed).

Blocks under a milestone are **drafts** until planned: reorder, split, merge or delete them freely. Block numbers are kept when a block moves, so references stay valid.

E2D_RL has two environments, each a model system for its own question (D-007), behind shared interfaces (D-008):
- **ForagerWorld** (Jax2D, side-on physics): learning to move in order to forage, with body-dimension noise as the predictability axis. This is the manuscript's "running insects" experiment. **Built first.**
- **NestWorld** (grid world, pure JAX): nest building and niche construction, with variation in the environment between lifetimes as the predictability axis. Built after the evolution loop runs on ForagerWorld.

## M0: Foundations (done before the block process)

| # | Block | Status | Notes |
|---|---|---|---|
| 000 | Egg-survival model | accepted | Walkthrough written after the fact: `blocks/000-egg-model.md`. Used by NestWorld (M5) |
| — | Jax2D scaling benchmark | accepted | `benchmarks/jax2d_scaling.py`; feeds decision D-006 |

## M1: ForagerWorld with a learnability check

Goal: a single-agent side-on world where a shorebird-like biped learns to move and forage within one lifetime. The milestone ends with a check that the world is learnable, using **temporary** hand-coded rewards that are removed afterwards (A-008).

| # | Block (draft) | Status | Notes |
|---|---|---|---|
| 001 | World scaffold: Jax2D scene with gravity, ground and env `reset`/`step` | accepted | Built as `NestWorld`; renamed in 011. Must not assume a world layout (D-006 is open) |
| 009 | Renderer: draw a world state, and save a run of states as a video (GIF) | accepted | A review tool, not part of the env: reads the state, never changes it, and isn't used in training. Each block's walkthrough includes a short video (see `README.md`) |
| 011 | Rename `NestWorld` → `ForagerWorld` (package `e2d_rl/envs/foragerworld`, classes, tests, docs) | accepted (2026-12-08) | Mechanical rename, no behaviour change (D-007). Its own commit, before 002 is committed, so 002's commit holds only the body. Approved assumptions that name `nestworld` paths get their "In code" line updated |
| 002 | Agent body and action space | accepted (2026-12-08) | Body shape is a biological choice, so it needs an assumption entry. Future considerations should think about 1) how prepared learning can be how the body evolves, and 2) how neural networks are connecting inputs to rl algorithms. I.e., there can be fixed networks that process raw signals from the body. Both 1 and 2 are optional and are likely only going to be include much later in the project, if at all. |
| 010 | Locomotion learnability task: temporary forward-distance reward, temporary senses and episode resets in a removable `e2d_rl/learnability/` package, plus do-nothing and random baselines | accepted (2026-12-08) | Split proposed 2026-12-08 (brief `blocks/010-locomotion-task.md`): the original 010 was ~350 lines, so it becomes 010 → 014 → 015. Reward under A-008. New proposed assumptions A-016 (temporary senses), A-017 (episodes inside the lifetime). If learning is too hard, consider rhythm generators (see Later) |
| 013 | Mark slow tests so they can be skipped for quick local checks (e.g. a `slow` pytest marker, skipped with `-m "not slow"`) | accepted (2026-12-11) | Lead's request at the block 002 review (2026-12-08): the suite grew from ~1.5 to ~7.5 min on CPU. Mostly `tests/test_biped.py`'s rollouts. Add the quick-check command to CLAUDE.md. Moved before 014 by the lead (2026-12-08), since 014 adds training tests |
| 014 | Single-agent learner: a minimal actor-critic (PPO) that learns from one stream of experience, tested on a toy task | accepted (2026-12-11) | Part 2 of the old 010. One agent, one stream, no parallel copies pooling experience. May become the seed of M4's `pop_ppo` |
| 015 | Locomotion learnability check: run 014 on the 010 task on the GPU, learning curves against the 010 baselines, video, verdict | accepted (2026-12-12) | Part 3 of the old 010. Needs the lead's lifetime budget and "learnable" bar (010 brief, questions 2 and 5) |
| 016 | Walking body: revise the 002 biped with a motorised ankle (intertarsal joint, 7 actions), a rear toe and longer front toes, and the hip moved forward under the centre of mass. Add an "upright" criterion to the 015 check (e.g. fallen < 20% of the scoring window) and re-run it | todo | Lead's decision (2026-12-12) after 015: the 002 body learned to crawl on its head (fallen ~90% of the time) rather than walk. Causes: centre of mass ahead of the single hip point, fixed ankles, weak hip motors. Agreed departures from the plover (A-012): ankle, rear toe, forward hip; stronger motors or stiffer control if needed. Start with a static one-foot balance test. Passing means the bird walks upright, not just moves forward
| 005 | Observations: what the agent senses | todo | Sensory channels are a biological choice. The manuscript uses vision, proprioception and the previous action; `joint_angles` from 002 is a start |
| 007 | Foraging: food items at different heights, eaten when the head touches them; a hunger state the bird senses; local depletion; `food_eaten` per step in `info` | todo | Reworked by the lead (2026-12-12): food at heights within the standing reach (~0–1.3 body lengths) makes upright locomotion pay off through the environment, not through a reward. The mix of heights is a parameter (if most food is low, crawling still wins). Head contact as a distance test, food as non-physics items (positions plus an eaten mask), not Jax2D slots. New assumptions: hunger dynamics (rise rate, satiation per item), food above the ground (A-012/A-011 to restate: gleaning from vegetation, not only pecking the ground). Needs 016 first
| 012 | Speed-based predation: at random times in a lifetime, predation risk depends on the top speed reached so far | todo | From the manuscript's ant experiment. A selection signal only, never a reward. New assumption needed (risk relative to the rest of the generation needs the population, so this block may only log top speed and leave the risk to M4) |
| 008 | Temporary reward and foraging learnability check: reward = drop in hunger; a simple learner improves its food intake within a lifetime, including high food | todo | Reworked by the lead (2026-12-12). Hand-coded reward lives in a clearly marked, removable module (A-008). Hunger is a sense, so the reward is a function of observations, as the inherited reward network will be later. Sparse reward: may need senses that point to food (005) or dense food at first

## M2: Shared environment interface and throughput

- **Environment interface (D-008):** functional `reset`/`step`, observation and action specs, no reward from `step`, per-step logs in `info`, and `lifetime_outcome` for selection. Fitted to ForagerWorld, written so a grid environment can implement it.
- **Throughput benchmark:** full ForagerWorld steps per second with a population, on the GPU workstation, for one world per agent versus small groups per world. This resolves D-006.

## M3: Development

Coarse for now; broken into blocks once M2 is done.
- **Developmental program interface (D-008):** `init`, `grow` (early-life growth with learning feedback) and `express`, which returns actor, critic and reward-network parameters for any observation and action spec.
- **Direct-encoding control:** genome = network weights, no development. Lets development be switched off.
- **GRN development (D-001):** gene-expression vectors, a shared inherited regulatory matrix, weights `g_iᵀ B g_j`, a survival gene, and morphogens for actor, critic and reward tissues.

## M4: Learner, evolution loop and the running-insects experiment

Coarse for now.
- Population PPO (`learners/pop_ppo.py`): each agent learns with its own parameters; the population is a `vmap` axis.
- Evolution loop: selection from lifetime outcomes, per-gene crossover and mutation of the genome, crossover and noise for body traits. Darwinian only.
- The manuscript's sweep over body-noise magnitude, with per-step logging of food and distance in each lifetime, and probes of value and reward functions on the best agents.

## M5: NestWorld (grid world, pure JAX)

Coarse for now; planned after M4 runs on ForagerWorld. Implements the M2 interface and reuses M3 and M4 unchanged.
- Grid world scaffold and an agent with heritable continuous body traits (for example speed, motor slip, sight range, carrying capacity); small trait changes must give small changes in behaviour. Each trait is a biological assumption.
- 003: diggable ground (L1, scrape) as grid cells.
- 004: pebbles, pushing and carrying (L2, rim).
- 006: nest summary: enclosure rays, cover, material lightness, insulation, read from the grid. Feeds `egg_survival` (block 000).
- Egg laying: the lifetime ends with an egg scored by `egg_survival`, a selection signal only, never a reward.
- Variation in the environment between lifetimes (climate or predator regime) with an early cue, for the plasticity and canalization questions. Needs assumptions.
- Optional: nests that stay in the world for the next generation (ecological inheritance, niche construction).

## Later

- **Rhythm generators (CPGs):** a fixed oscillator network whose frequency and amplitude the agent adjusts, making walking easier to learn. A later objective, tied to prepared learning and fixed networks between the body and the learner (see the block 002 roadmap note). Pull forward if block 010 shows walking is too hard to learn.
- **Body traits grown by the developmental program** rather than inherited directly, so body and behaviour can change together (the manuscript's plasticity-led evolution question).
- Analysis tools, experiment configs.
