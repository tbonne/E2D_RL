# How E2D_RL is built

The code is built in small **blocks**. A block is one concept, about 50–150 lines plus tests. Each block goes through a fixed loop, so every piece of code has a written reason for being there, a human who reviewed it, and a walkthrough explaining it.

## The block loop

| Step | Who | Command | Result |
|---|---|---|---|
| 1. Plan | Claude | `/block-plan <name or roadmap item>` | `blocks/NNN-name.md` with a brief and **no code**. New biological assumptions are added to `ASSUMPTIONS.md` as `proposed`. |
| 2. Approve the brief | You | (edit the file or reply) | Status in `ROADMAP.md` becomes `planned` |
| 3. Build | Claude | `/block-build NNN` | Code and tests for what the brief describes, and nothing more. `pytest` passes. |
| 4. Walk through | Claude | `/block-review NNN` | Walkthrough section filled in, with a short video of the block in action when it changes what happens in the world. Status becomes `built`. |
| 5. Accept | You | (say so) | One commit for the block. Status becomes `accepted`. |

At any point: `/decision <what was decided>` records a decision in `DECISIONS.md`, or your ruling on an assumption in `ASSUMPTIONS.md`.

## The files

- `ROADMAP.md`: what comes next. Milestones, ordered blocks, and their status. The single source of project status.
- `blocks/`: one file per block. Brief first, walkthrough after. `000-egg-model.md` is the worked example.
- `DECISIONS.md`: technical and design decisions, with alternatives and reasons.
- `ASSUMPTIONS.md`: ecological and biological assumptions in the code. Only the project lead can mark them `approved`.

## Rules

- No code is written for a block until its brief is approved.
- A block never grows beyond its brief. Extra work found along the way goes into `ROADMAP.md` as a new block.
- Nothing is committed without the project lead's say-so. Each milestone gets its own branch, and each block gets one commit.
