from types import SimpleNamespace

import numpy as np
import pytest

from flatland.world import World, WorldConfig
from sim.memory import RetinalTrace, delayed_approach, positions
from sim.runner import SimConfig


def test_trace_fades_moves_with_turn_and_does_not_wrap():
    image = np.zeros((2, 5, 4), np.float32)
    image[0, 0, 1] = 1.0
    image[1, 4, 2] = 1.0
    trace = RetinalTrace(np, image, 90, half_life=2)
    image.fill(0)
    trace.advance(np.pi / 8)
    trace.advance(0)
    expected = np.zeros_like(image)
    expected[0, 1, 1] = 0.5
    np.testing.assert_allclose(trace.recall(), expected)


def test_targets_are_balanced_and_cannot_be_reached_by_driving_straight():
    targets, side, permutation = positions(128, 17, 10)
    assert side.sum() == 0
    assert np.all((targets[:, 1] - 5) * side > 0.75)
    assert sorted(permutation) == list(range(128))
    assert np.array_equal(targets, positions(128, 17, 10)[0])


@pytest.mark.parametrize("condition", ["visible", "blind", "hidden", "recall", "shuffled"])
def test_curtain_and_pose_during_delay(condition):
    cfg = SimConfig(n_agents=8, gpu=False, learn=False,
                    world=WorldConfig(n_food=1, n_block=0, n_poison=0))
    world = World(cfg.n_agents, cfg.world)
    frames = []

    def act(obs):
        assert np.all(sim.word_override == -1)
        if len(frames) <= 5:
            assert np.all(world.pos == 5.0)
            assert np.all(world.heading == 0)
        frames.append(obs["retina"].copy())
        return np.ones(8), np.ones(8), None

    sim = SimpleNamespace(cfg=cfg, world=world, xp=np, act=act)
    score = delayed_approach(sim, condition, delay=3, steps=2, seed=1, glimpse=2)
    assert len(frames) == 7
    assert bool(frames[0].any()) == (condition != "blind")
    assert not np.any(frames[2:5])
    assert bool(frames[5].any()) == (condition in ("visible", "recall", "shuffled"))
    if condition in ("recall", "shuffled"):
        expected = frames[0] if condition == "recall" else frames[0][positions(8, 1, 10)[2]]
        np.testing.assert_allclose(frames[5], expected * 2 ** (-3 / 64))
    assert score["reached"] == 0
    assert score["turned_toward_fraction"] == 0.5
