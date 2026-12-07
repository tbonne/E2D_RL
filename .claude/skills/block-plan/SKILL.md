---
name: block-plan
description: Write the brief for the next E2D_RL build block (no code). Step 1 of the block loop in docs/dev/README.md.
disable-model-invocation: true
argument-hint: "[block name or roadmap number]"
---

Plan one build block. **Do not write or change any code in this step.**

Block requested: $ARGUMENTS (if empty, use the first `todo` block in `docs/dev/ROADMAP.md`).

1. Read `docs/dev/README.md`, `docs/dev/ROADMAP.md`, `docs/dev/DECISIONS.md`, `docs/dev/ASSUMPTIONS.md`, and the code the block will build on. Use `docs/dev/blocks/000-egg-model.md` as the format example.
2. Check the block fits: **one concept, about 50–150 lines of code plus tests**. If it is bigger, propose a split in ROADMAP.md and plan only the first part.
3. Create `docs/dev/blocks/NNN-short-name.md` (NNN = roadmap number), with a header (status: `brief — awaiting approval`, files, related decisions and assumptions) and a **Brief** section containing:
   - **Goal:** one or two sentences.
   - **Why:** how it serves the milestone and which E2D design rules it touches.
   - **Inputs → outputs:** function signatures and shapes, in plain words.
   - **Design choices:** each with the alternative you rejected, and why.
   - **Biological assumptions:** every new one. Add each to `ASSUMPTIONS.md` as `proposed`, with the next A-number.
   - **Out of scope:** what this block deliberately leaves for later.
   - **Test plan:** each test named, with the behaviour it shows.
   - **Questions for the lead:** anything you are unsure about.
4. Leave the **Walkthrough** heading empty.
5. Do not change the block's status in ROADMAP.md. It becomes `planned` only after the lead approves.
6. Reply with a short summary of the brief, and list the assumptions and questions needing the lead's input. Then stop.
