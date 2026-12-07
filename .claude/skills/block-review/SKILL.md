---
name: block-review
description: Write the walkthrough for a built E2D_RL block so the lead can review it. Step 4 of the block loop in docs/dev/README.md.
disable-model-invocation: true
argument-hint: "<block number>"
---

Write the walkthrough for block $ARGUMENTS. Use the walkthrough in `docs/dev/blocks/000-egg-model.md` as the format example.

1. Read the block's brief and the code and tests it produced (`git diff` and new files).
2. Fill in the **Walkthrough** section of `docs/dev/blocks/$ARGUMENTS-*.md`:
   - **Reading order:** the files and functions in the order the lead should read them, with one to three sentences on what each does.
   - **Key lines:** the few lines that carry the main idea, or that are easy to get wrong (static vs traced JAX arguments, masks, PRNG handling, and so on).
   - **See it run:** a small runnable snippet or the relevant test output, so the lead can poke at it.
   - **Video:** if the block changes what happens in the world (bodies, digging, pebbles, food and so on), use the renderer (roadmap block 009, once it is built) to save a short video of a demo scene. Save it in `videos/` (ignored by git), give its full path, and say what the lead should look for in it.
   - **How the tests show it works:** a table of test → behaviour checked.
   - **E2D rules check:** for each rule this block touches, say how it is respected: independent learning, selection driven by the environment, Darwinian inheritance, indirect encoding, inherited reward, grown networks.
   - **Differences from the brief:** anything that changed, and why.
   - **Open questions:** for the lead.
3. Set the block's status to `built` in `docs/dev/ROADMAP.md`.
4. Reply with a short summary and the open questions. Don't commit: the lead accepts the block first. Once they accept it, commit the block's code, tests and docs as one commit whose message names the block file, and set the status to `accepted`.
