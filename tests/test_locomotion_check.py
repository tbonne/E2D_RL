"""Tests for the TEMPORARY locomotion learnability check (block 015).

The real 5 x 200k-step run takes about an hour on the workstation and is reported in the
block's walkthrough; these tests only check the arithmetic, the bar and the plumbing.
"""
import json

import jax.numpy as jnp
import numpy as np
import pytest

from e2d_rl.envs.foragerworld import ForagerWorldConfig
from e2d_rl.learnability import locomotion as loco
from e2d_rl.learnability import locomotion_check as check
from e2d_rl.learners import ppo


def test_forward_speed_converts_distance_to_body_lengths_per_second():
    # 150 steps of 0.02 body lengths at 15 steps/s: 3 body lengths in 10 s.
    assert check.forward_speed(np.full(150, 0.02), 15.0) == pytest.approx(0.3)


def test_verdict_applies_the_bar():
    speeds = [0.25, 0.25, 0.25, 0.1, 0.1]
    result = check.verdict(speeds, random_speed=0.02)
    assert result["passed"] == [True, True, True, False, False]
    assert result["n_passed"] == 3 and result["learnable"]
    # A faster random bird raises the ratio test to 5 x 0.06 = 0.3, which no seed reaches.
    result = check.verdict(speeds, random_speed=0.06)
    assert result["n_passed"] == 0 and not result["learnable"]
    # Drifting backwards doesn't make the ratio test easier: |-0.06| is used.
    assert not check.verdict(speeds, random_speed=-0.06)["learnable"]


@pytest.mark.slow
def test_short_run_has_the_right_shapes():
    world, task = ForagerWorldConfig(), loco.LocomotionConfig()
    config = ppo.PPOConfig(rollout_steps=64, epochs=1)
    _, logs = check.run_learning(2, 2, config, world, task)
    distance = logs["info"]["forward_distance"]
    assert distance.shape == (2, 2, 64) and bool(jnp.isfinite(distance).all())
    assert not np.allclose(distance[0], distance[1])  # two different birds
    baseline = check.run_baseline(2, 50, world, task)
    assert baseline["forward_distance"].shape == (2, 50)


@pytest.mark.slow
def test_main_writes_every_output(tmp_path):
    result = check.main(["--seeds", "2", "--steps", "128", "--rollout-steps", "64",
                         "--baseline-steps", "20", "--out", str(tmp_path)])
    for name in ("logs.npz", "curves.png", "video.gif", "verdict.json"):
        assert (tmp_path / name).stat().st_size > 0, name
    saved = json.loads((tmp_path / "verdict.json").read_text())
    assert len(saved["speeds"]) == 2 and isinstance(saved["learnable"], bool)
    assert saved == result and saved["lifetime_steps"] == 128
    assert np.load(tmp_path / "logs.npz")["forward_distance"].shape == (2, 128)
