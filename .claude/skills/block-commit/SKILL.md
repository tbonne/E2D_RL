---
name: block-commit
description: Accept a built E2D_RL block, commit it as one commit and push the milestone branch. Step 5 of the block loop in docs/dev/README.md.
disable-model-invocation: true
argument-hint: "<block number>"
---

The lead accepts block $ARGUMENTS. Typing this command is their go-ahead to commit and push it.

1. **Check the block is ready.** In `docs/dev/ROADMAP.md` its status must be `built`, and the **Walkthrough** in `docs/dev/blocks/$ARGUMENTS-*.md` must be filled in. Any open question in the walkthrough must be resolved, or the lead must have answered it in this conversation (record the answer in the block file). If not, stop and say what is missing.
2. **Check the branch.** Each milestone has its own branch, named `mN-short-name` (e.g. `m1-nestworld`). Find the block's milestone in ROADMAP.md. If the current branch isn't that milestone's branch, stop and ask: never commit to `main`. If the milestone has no branch yet, propose creating it from the previous milestone's branch and wait for the lead's yes.
3. **Run the full test suite:** `.venv/bin/python -m pytest`. If anything fails, stop, show the failures and commit nothing.
4. **Set the status to `accepted`** (with today's date) in ROADMAP.md and in the block file's header.
5. **Show what will be committed.** List the block's files: its code, its tests, its block file, and any docs it changed (ROADMAP.md, ASSUMPTIONS.md, DECISIONS.md, README.md, `pyproject.toml`). List separately anything else that is changed or untracked. Stage only the block's files, by name (never `git add -A` or `git add .`). Ask before adding anything from the second list. Never stage `documents/`, `videos/`, GIFs or secrets.
6. **Commit once.** Message:
   - first line: `Block NNN: <short name> (docs/dev/blocks/NNN-name.md)`
   - body: a few lines on what the block adds and which assumptions or decisions it settles
   - the attribution lines from the system reminder, if there are any
7. **Push** the milestone branch to `origin` (`git push -u origin <branch>` the first time). Never force-push, and never push to `main`. If the push fails, report the error and stop; the commit stays local.
8. **End of milestone.** If every block of this milestone in ROADMAP.md is now `accepted`, open a pull request from the milestone branch into `main` with `gh pr create`, titled after the milestone, listing its blocks. Never merge it; the lead does. If `gh` isn't logged in, give the lead this link to open it themselves: `https://github.com/<owner>/<repo>/compare/main...<branch>` (owner and repo from `git remote get-url origin`).
9. **Reply** with the commit hash, the branch, and whether the push (and pull request) succeeded. Then suggest the next `todo` block in ROADMAP.md, as `/block-plan NNN`.
