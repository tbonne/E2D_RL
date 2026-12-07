---
name: block-build
description: Implement an approved E2D_RL block brief, with tests. Step 3 of the block loop in docs/dev/README.md.
disable-model-invocation: true
argument-hint: "<block number>"
---

Build block $ARGUMENTS.

1. Open `docs/dev/blocks/$ARGUMENTS-*.md`. Its status must be `planned` in `docs/dev/ROADMAP.md`, or the lead must have approved the brief in this conversation. If neither is true, stop and say so.
2. Implement **only** what the brief describes:
   - Keep it to about 150 lines of code (tests don't count). If it is going to be bigger, stop and propose a split.
   - Follow the brief's signatures and design choices. If one turns out to be wrong or impossible, stop and explain before changing course.
   - Don't add work the brief doesn't ask for. Note extra ideas as new `todo` blocks in ROADMAP.md.
   - Follow CLAUDE.md: readable code, comments that explain *why*, pure JAX where the population is vmapped, and the E2D design rules.
   - Never put in a biological assumption that isn't in ASSUMPTIONS.md. If a new one comes up, add it as `proposed` and flag it.
3. Write the tests from the brief's test plan in `tests/`, then run `.venv/bin/python -m pytest`. All tests must pass, old ones included.
4. Don't commit. Don't write the walkthrough yet.
5. Reply with the files changed, the line counts, the test results, and anything that differed from the brief. Suggest `/block-review $ARGUMENTS` as the next step.
