# Block 011: Rename NestWorld to ForagerWorld

**Status:** accepted (2026-12-08)
**Files:**
- Moved: `e2d_rl/envs/nestworld/` → `e2d_rl/envs/foragerworld/` (`__init__.py`, `world.py`, `render.py`); `tests/test_nestworld_world.py` → `tests/test_foragerworld_world.py`; `tests/test_nestworld_render.py` → `tests/test_foragerworld_render.py`
- Also in this block's commit (lead's choice, 2026-12-08): the roadmap restructure behind the rename (D-007 and D-008 in `docs/dev/DECISIONS.md`, `docs/dev/ROADMAP.md`, `CLAUDE.md`), and the A-008 and A-011 restatements in `docs/dev/ASSUMPTIONS.md`. The 002 work (the biped body and A-012 to A-014) stays for 002's commit.
- Edited: the moved files; the "In code" lines of A-009, A-010 and A-014 in `docs/dev/ASSUMPTIONS.md`; a one-line note at the top of `docs/dev/blocks/001-world-scaffold.md` and `009-renderer.md`; file paths in `docs/dev/blocks/002-agent-body.md`

**Decisions:** D-007 (two environments; the Jax2D world becomes ForagerWorld and the name NestWorld goes to the grid environment) · **Assumptions:** none new

---

## Brief

**Goal.** Rename the existing Jax2D world from NestWorld to ForagerWorld: package, classes, tests and docstrings. Behaviour doesn't change.

**Why.**
- Under D-007 the Jax2D world is for learning to move and forage, and "NestWorld" is the name of the later grid environment (M5). If the old name stays, two different worlds would end up with the same name, and code, docs and walkthroughs would become ambiguous.
- Doing it now, before 002 is committed, keeps the change small. Only blocks 001 and 009 use the name. The uncommitted 002 work (`e2d_rl/bodies/biped.py`) doesn't import the world, and `world.py` has no 002 changes yet.
- Its own commit (lead's choice), so 002's commit holds only the body.
- E2D rules: none touched. This block is about names only.

**Inputs → outputs.** No function changes its signature or behaviour. Only names change:

| Before | After |
|---|---|
| `e2d_rl.envs.nestworld` | `e2d_rl.envs.foragerworld` |
| `NestWorldConfig` | `ForagerWorldConfig` |
| `NestWorldState` | `ForagerWorldState` |
| `python -m e2d_rl.envs.nestworld.render videos/demo.gif` | `python -m e2d_rl.envs.foragerworld.render videos/demo.gif` |

`make_engine`, `observe`, `reset`, `step`, `render_frame`, `save_gif`, `unstack` and the module constants keep their names.

**Design choices.**
- **`git mv` for the moved files,** so git history follows them. Rejected: delete and re-create, which breaks `git log --follow`.
- **No compatibility alias** (for example `NestWorldConfig = ForagerWorldConfig`, or a `nestworld` package that re-exports ForagerWorld). Rejected because `e2d_rl.envs.nestworld` will be the grid world in M5. An alias would point the name at the wrong world in the meantime, and nothing outside this repo uses the old name.
- **Accepted block files (001, 009) get a one-line note, not a rewrite.** The note reads: *"Renamed in block 011: NestWorld is now ForagerWorld (`e2d_rl/envs/foragerworld`)."* Their walkthroughs describe what was reviewed and accepted at the time, so the text stays as it was. Rejected: find-and-replace through them, which edits accepted records.
- **Approved assumptions: only their "In code" pointers change** (A-009, A-010, A-014 name `nestworld` paths and `NestWorld...` classes). The assumption text is unchanged, because only the lead changes that. The roadmap already said this would happen (block 011 note).
- **`e2d_rl/envs/egg_model.py` is not touched.** Its docstring says "Egg-survival model for NestWorld", which is still correct: the egg model belongs to the grid NestWorld (D-007).
- **The 002 brief's file paths are updated** (`nestworld/world.py` → `foragerworld/world.py`, test file name), so that `/block-build 002` edits the right files. Its approved content doesn't change.
- **The old `e2d_rl/envs/nestworld/` folder is removed completely,** including its leftover `__pycache__`. Otherwise Python could still import the stale folder as an empty namespace package, and a wrong import would not fail.

**Biological assumptions.** None.

**Out of scope.**
- The branch name: `m1-nestworld` stays (lead, 2026-12-08).
- `docs/dev/README.md` and `.claude/skills/block-commit/SKILL.md`, which only use `m1-nestworld` as an example branch name. They change only if the branch does.
- CLAUDE.md, which was already updated when the roadmap was restructured.
- Any change in behaviour, any API change (the D-008 interface is M2), and block 002.

**Test plan.** No new tests: the code does what it did before. The block's evidence is that the existing tests pass unchanged except for names.

| Check | What it shows |
|---|---|
| `tests/test_foragerworld_world.py` (the 10 tests from block 001) | The world behaves as before under its new name |
| `tests/test_foragerworld_render.py` (the tests from block 009) | The renderer works with the renamed state and config |
| Full `pytest` run | Nothing else imported the old name; the egg-model tests are untouched |
| `grep -rn "nestworld\|NestWorld"` over `e2d_rl/` and `tests/` | The only hit left is the egg-model docstring, which is correct |
| `python -c "import e2d_rl.envs.nestworld"` fails | The old package is fully gone, not left behind as an empty namespace package |
| The demo command under its new path writes a GIF | The renderer's `__main__` still runs |

The walkthrough will be short, and has no video because nothing in the world changes.

**Questions for the lead.**
All resolved (2026-12-08):
1. Branch name: keep `m1-nestworld`. `README.md` and the block-commit skill stay as they are.
2. A-008: restated by the lead for any world, and confirmed to cover block 010's forward-distance reward.

---

## Walkthrough

**Reading order.** The change is names only, so read the diff (`git diff -M HEAD -- e2d_rl tests`, 30 lines changed each way across 5 renamed files) rather than the files.
1. **`e2d_rl/envs/foragerworld/__init__.py`.** The package docstring is the one change of meaning: it now says this is the world for learning to move and forage (D-007), not a nest-building world. It re-exports `ForagerWorldConfig` and `ForagerWorldState`.
2. **`e2d_rl/envs/foragerworld/world.py`.** `NestWorldConfig` → `ForagerWorldConfig`, `NestWorldState` → `ForagerWorldState`, in the class definitions, type hints and docstrings. No logic changed.
3. **`e2d_rl/envs/foragerworld/render.py`.** The same names in the import, type hints and the demo's `__main__`, plus the demo command in the docstring.
4. **`tests/test_foragerworld_world.py` and `tests/test_foragerworld_render.py`.** Only the import paths, the config name and the module docstrings changed. Test bodies are untouched.
5. **Docs.** The "In code" lines of A-009, A-010 and A-014; a one-line rename note under the title of `001-world-scaffold.md` and `009-renderer.md`; file paths in `002-agent-body.md`. Also in this commit (lead's choice): D-007 and D-008, the restructured roadmap, CLAUDE.md, and the A-008 and A-011 restatements.

**Key lines.**
- `from e2d_rl.envs.foragerworld import ForagerWorldConfig, make_engine, reset, step`: the new import path that later blocks (starting with 002) use.
- **No alias was left behind.** `e2d_rl/envs/nestworld/` was deleted, including its `__pycache__`. Because a bare folder can still be imported as an empty "namespace package", leftover files could have hidden a wrong import. `import e2d_rl.envs.nestworld` now fails, as it should until the grid NestWorld is built in M5.
- `egg_model.py` still says "Egg-survival model for NestWorld". This is intentional: the egg model belongs to the grid NestWorld (D-007).

**See it run.**
```bash
.venv/bin/python -c "from e2d_rl.envs.foragerworld import ForagerWorldConfig, make_engine, reset; import jax; s,_ = reset(jax.random.PRNGKey(0), ForagerWorldConfig()); print(type(s).__name__, int(s.t))"
# ForagerWorldState 0
.venv/bin/python -c "import e2d_rl.envs.nestworld"
# ModuleNotFoundError: No module named 'e2d_rl.envs.nestworld'
.venv/bin/python -m e2d_rl.envs.foragerworld.render videos/demo.gif   # the block-009 demo scene, new path
```

**Video.** None: the block doesn't change what happens in the world. The demo command above wrote a GIF during the build, confirming that the renderer runs from its new path.

**How the tests show it works.**

| Check | Result |
|---|---|
| `tests/test_foragerworld_world.py` (block 001's tests, 8 functions) and `tests/test_foragerworld_render.py` (block 009's tests, 7 functions) | 16 passed (some tests are parametrised), unchanged except for names |
| Full `pytest` | 25 passed, about 90 s on CPU. The one warning is the known Jax2D `jnp.cross` deprecation (D-004) |
| `grep -rn "nestworld\|NestWorld"` over `e2d_rl/` and `tests/` | Only hit: the egg-model docstring, as intended |
| `import e2d_rl.envs.nestworld` | `ModuleNotFoundError`, so the old package is fully gone |
| Renderer demo under the new path | Wrote a GIF |
| `git status` | All five files show as renames (`R`), so `git log --follow` keeps their history |

**E2D rules check.** The block changes names only. Independent learning, selection driven by the environment, Darwinian inheritance, indirect encoding, the inherited reward and grown networks are all untouched. `step` still returns no reward.

**Differences from the brief.**
1. **The package docstring changed in meaning, not only in name.** "nest-building world" would have been wrong after D-007, so it now says the world is for learning to move and forage.
2. **CLAUDE.md:** removed the sentence saying the code still lives in `nestworld` until block 011 is built, because it became false once this block was built.
3. **The brief said "the 10 tests from block 001".** Block 001's walkthrough counted 10 test cases, and the file has 8 test functions, some of them parametrised. Nothing was dropped.
4. **The 002 brief's text still says "NestWorld" twice** (its Goal, and one design choice). The 011 brief limited the 002 edits to file paths, so its approved wording was left alone.

**Open questions.**
Resolved (2026-12-08): the lead asked for consistent naming, so the two "NestWorld" mentions in the 002 brief's text now read "ForagerWorld". The 002 brief is untracked and goes in 002's commit, not this one.
