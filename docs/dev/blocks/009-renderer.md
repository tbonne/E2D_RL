# Block 009: Renderer

> **Renamed in block 011:** NestWorld is now ForagerWorld (`e2d_rl/envs/foragerworld`).


**Status:** accepted (2026-12-07; brief approved 2026-12-07)
**Files:** `e2d_rl/envs/nestworld/render.py`, `tests/test_nestworld_render.py`, `pyproject.toml` (new `viz` extra), `.gitignore` (videos)
**Decisions:** none new (D-006 open: the renderer draws one world) · **Assumptions:** none new

---

## Brief

**Goal.** Draw a NestWorld state as an image, and save a run of states as an animated GIF that plays in real time. From now on this gives each block's walkthrough a short video, so the lead can check by eye what the world does.

**Why.** Many choices in M1 can only be judged by watching: body shape (002), how digging looks (003), whether pebbles can be pushed and carried (004), and how far the agent travels for food (007). Tests check numbers; a video checks that the numbers mean what we think. The renderer is a review tool only:
- It **reads** a `NestWorldState` and never changes it, so it cannot affect learning or selection.
- It is never called inside training or evolution, so the E2D rules (independent learning, environment-driven selection, Darwinian inheritance, inherited reward) are untouched.
- It draws **one** world. To look at a population, the caller picks one individual from the vmapped batch. This keeps it agnostic to D-006.

**Inputs → outputs.**
- `render_frame(state, config, view_height=12.0, scale=30) -> np.ndarray`
  - `state`: one `NestWorldState` (no batch axis).
  - returns an RGB image, `uint8`, shape `(H, W, 3)`. The view spans x from just left of the left wall to just right of the right wall, and y from the bottom of the ground up to `view_height` (world units). `scale` is pixels per world unit (per body length).
  - draws: active polygons (rotated vertices), active circles with a line showing their rotation, active joints as small dots (useful from 002 and 004 on), a light grid every 5 body lengths, and a text line with the step `t` and simulated time in seconds. World slots (ground, walls) are drawn in a soil colour; other shapes get a colour from their slot index, so the same shape keeps its colour across frames.
- `unstack(trajectory) -> list[NestWorldState]`: turns a state with a leading time axis (what a `lax.scan` rollout returns) into a list of single states. Lists of states are accepted as they are.
- `save_gif(states, config, path, **frame_kwargs) -> Path`: renders each state and writes a looping GIF. One frame per env step, shown for `1 / steps_per_second` seconds (about 67 ms at the default 15 steps per second, A-010), so the video plays at close to real simulated speed. GIF timing is stored in hundredths of a second, so 67 ms is rounded to 70 ms and the video runs about 5% slow.
- `steps_per_second(config) -> float`: `1 / (dt × physics_substeps)`, read from `config.sim_params().dt`, so the video timing can't drift from the physics.

**Design choices.**
- **NumPy + Pillow, outside JAX.** The renderer calls `jax.device_get` once and draws in Python. Rejected: a JAX rasteriser that is `jit`/`vmap`-able. It would be far more code for a tool that is only used for review, and speed doesn't matter here.
- **Pillow as an optional `viz` extra** (also pulled in by `dev`), imported only inside `render.py`. Rejected: matplotlib (heavier, slow to make animations, and needs ffmpeg for video), and making Pillow a core dependency (training on the GPU workstation doesn't need it).
- **GIF, not MP4.** GIFs need no ffmpeg, open in VS Code and browsers, and loop. Rejected: MP4 (needs ffmpeg, which isn't installed here). GIFs are larger, but videos of a few seconds are fine.
- **Return an image array; saving is a separate function.** Arrays are easy to test (check pixel colours) and can be used later in notebooks. Rejected: one function that renders and saves.
- **A fixed view of the whole width**, cropped in height (the ceiling at about 32 units is not shown). Rejected: a camera that follows the agent. There is no agent yet, and with a 30-unit world the whole width fits in one 990-pixel-wide frame.
- **A demo scene as a `__main__`** (`python -m e2d_rl.envs.nestworld.render videos/demo.gif`): the block-001 scene (dropped ball, balls thrown at both walls and straight up, a spinning box). Gives the lead a one-line way to make a video, and a smoke test of the whole path. Rejected: a separate `scripts/` folder, which would be one more place to look for a ~25-line demo.

**Biological assumptions.** None. The renderer only shows the world; the grid is labelled in body lengths using A-009 (already approved).

**Out of scope.**
- Drawing things that don't exist yet: the agent's senses (005), the nest summary rays (006), food (007). Each of those blocks can extend the renderer if useful.
- Rendering a whole population side by side, and plots of learning curves (later, in `analysis`).
- Cameras, zoom, MP4 output.

**Test plan** (`tests/test_nestworld_render.py`):

| Test | Behaviour it shows |
|---|---|
| `test_frame_has_expected_shape_and_dtype` | `render_frame` returns `uint8` of shape `(H, W, 3)` matching the view size and scale |
| `test_ground_and_walls_are_drawn_where_they_are` | A pixel just below the ground surface and a pixel inside each wall have the soil colour; a pixel in the open air does not |
| `test_circle_is_drawn_at_its_position` | A circle added at a known position colours the pixel at its centre; the same pixel is background in a frame without it |
| `test_inactive_slots_are_not_drawn` | A frame of the empty world after `reset` has no shape colours other than the soil colour (inactive slots hold stale positions but must not appear) |
| `test_render_does_not_change_state` | The state's leaves are identical before and after rendering |
| `test_unstack_splits_a_scan_rollout` | A rollout made with `lax.scan` over `step` unstacks into the right number of single states, with `t` counting up |
| `test_save_gif_writes_real_time_animation` | The saved GIF has one frame per state, and each frame lasts `1000 / steps_per_second` ms to within GIF's 10 ms resolution (70 ms at default settings) |

**Questions for the lead.**
All resolved (2026-12-07):
1. Videos are saved in a `videos/` folder at the repo root, which git ignores (stray `*.gif` files are ignored too). Each walkthrough names its video's path.
2. The demo scene is included in the module as `__main__`.

---

## Walkthrough

**Reading order** in `e2d_rl/envs/nestworld/render.py` (143 lines, about 108 of them code):
1. **Module docstring.** A review tool only: it reads one world's state, never changes it, and is never called in training or evolution.
2. **Colour constants and `shape_colour`.** `SOIL` for the three world slots (ground, walls). Every other shape gets `PALETTE[global_index % 6]`, with polygons numbered first and then circles, as Jax2D does. So a shape keeps its colour for the whole video.
3. **`steps_per_second`.** `1 / (dt × physics_substeps)`, read from the physics config, so the video's speed follows any change to A-010.
4. **`render_frame`.** Copies the state to the host once, then draws with Pillow:
   - the grid every 5 body lengths
   - active polygons, with their rotated vertices
   - active circles, each with a line from the centre showing how far it has rolled
   - active joints, as small dots
   - a text line with `t` and the simulated time
5. **`unstack`.** Turns a `lax.scan` rollout, which is one state with a time axis in front, into a list of single states. A list passes straight through.
6. **`save_gif`.** Renders every state and writes a looping GIF, one frame per env step. It creates the `videos/` folder if needed.
7. **`_demo` and `__main__`.** Rebuilds the block-001 scene, rolls it out for 120 steps with `lax.scan`, and saves it.

Also in this block:
- `pyproject.toml`: a `viz` extra holding Pillow, which `dev` also pulls in.
- `.gitignore`: ignores `videos/` and `*.gif`.
- The process changes: a video step in `README.md` and in `/block-review`, and the roadmap row.

**Key lines.**
- `for i in np.flatnonzero(poly.active)` (and the same for circles and joints). Jax2D keeps a fixed number of slots, and inactive ones hold zeros or old positions. Drawing every slot would show "ghost" shapes, for example a dug-out ground block in block 003 or a released grasp joint in block 004. `test_inactive_slots_are_not_drawn` guards this.
- `local = poly.vertices[i][: poly.n_vertices[i]]`. Vertex arrays are padded to `max_polygon_vertices`, so only the first `n_vertices` are real.
- `px(...)`: `(y1 - y) * scale`. Image rows run downward, while world y runs upward. The rotation is applied in world coordinates *before* this flip, so shapes rotate the right way on screen.
- `frame_ms = round(1000.0 / steps_per_second(config), -1)`. GIF stores frame times in whole hundredths of a second, and Pillow rounds down. Without this line, 66.7 ms became 60 ms and videos ran 10% fast.
- `jax.device_get(state)` at the top of `render_frame`, and once in `unstack`. These are the only places where data leaves the device, so drawing never runs JAX code.
- `render.py` is not imported by `e2d_rl/envs/nestworld/__init__.py`. Importing the world therefore never needs Pillow, and the GPU training machine can skip the `viz` extra.

**See it run.**
```bash
.venv/bin/pip install -e ".[dev]"                         # or ".[viz]" for Pillow only
.venv/bin/python -m e2d_rl.envs.nestworld.render videos/demo.gif
```
Or from your own rollout:
```python
from e2d_rl.envs.nestworld.render import render_frame, save_gif
image = render_frame(state, config)                 # (429, 990, 3) uint8 at default settings
save_gif(trajectory, config, "videos/my_run.gif")   # a scan rollout or a list of states
```

**Video.** This block doesn't change what happens in the world. Its video is the demo itself:

**/data/tyler/data/E2D_RL/videos/demo.gif**

It shows 121 frames at 70 ms each, 990×429 pixels, about 8 simulated seconds. What to look for:
- **Physics (same as block 001):** objects fall, land on the surface, are stopped by the walls, and come to rest.
- **Drawing (new in this block):**
  - each shape keeps one colour throughout
  - the lines on the balls turn as they roll
  - the box tumbles with the right sense of rotation
  - the time readout reaches about 8 s at the end
  - the playback speed looks like real time

**How the tests show it works** (`tests/test_nestworld_render.py`; the full suite of 25 passes, about 90 s on CPU):

| Test | Behaviour checked |
|---|---|
| `test_frame_has_expected_shape_and_dtype` | The image is `uint8` with shape `(H, W, 3)`, matching the view and the scale |
| `test_ground_and_walls_are_drawn_where_they_are` | Pixels inside the ground and inside each wall are soil-coloured; a pixel in open air is background |
| `test_circle_is_drawn_at_its_position` | The same pixel is background before a circle is added and has the circle's colour after |
| `test_inactive_slots_are_not_drawn` | The empty world after `reset` contains no shape colours at all |
| `test_render_does_not_change_state` | Every leaf of the state is identical before and after rendering |
| `test_unstack_splits_a_scan_rollout` | A 5-step `lax.scan` rollout becomes 5 single states with `t = 1..5` and no time axis; a list passes through unchanged |
| `test_save_gif_writes_real_time_animation` | The GIF has one frame per state, each exactly 70 ms long (15 steps/s rounded to GIF's 10 ms resolution) |

**E2D rules check.**
- **Independent learning, environment-driven selection, Darwinian inheritance, indirect encoding, inherited reward, grown networks** — not touched. The renderer only reads state and is never part of training or evolution. A test guards that rendering leaves the state unchanged.
- **D-006 (layout open)** ✔. It draws one world. To view a population, pick one individual out of the vmapped batch first.

**Differences from the brief.**
1. **Frame timing.** As planned, the code rounds to the nearest 10 ms (70 ms), but this had to be done in our code because Pillow rounds down to 60 ms. The test now requires exactly 70 ms; the first version allowed ±10 ms and missed the bug.
2. **Import path.** The renderer is imported as `e2d_rl.envs.nestworld.render`, not from the package. This keeps Pillow out of the core import, in line with the brief's "imported only inside `render.py`".
3. **Colours.** Shape colours come from slot numbers, so they differ from the one-off block-001 GIF (the dropped ball is now purple, not red).

**Open questions.**
1. ~~Separate commit for the process changes?~~ Resolved (2026-12-07): the lead is fine with one combined commit.
