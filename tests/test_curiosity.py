import numpy as np
import pytest

from flatland.world import World, WorldConfig
from sim.curiosity import Coverage, ProgressPredictor, exploration_only
from sim.runner import SimConfig


def test_progress_rewards_learning_then_fades():
    predictor = ProgressPredictor(np, 1, 2)
    before = np.zeros((1, 2, 4), np.float32)
    after = np.ones_like(before)
    zero = np.zeros(1, np.float32)
    values = [predictor.update(before, zero, zero, after, zero).item() for _ in range(240)]
    assert values[0] == 0
    assert values[10] > 0.3
    assert abs(values[-1]) < 0.001
    assert predictor.error.item() < 1e-8


def test_prediction_is_action_conditioned_and_excludes_respawns():
    predictor = ProgressPredictor(np, 1, 2)
    before = np.zeros((1, 2, 4), np.float32)
    after = np.ones_like(before)
    zero = np.zeros(1, np.float32)
    one = np.ones_like(zero)
    predictor.update(before, zero, one, after, one)
    assert not predictor.seen.any()
    for _ in range(100):
        predictor.update(before, zero, one, after, zero)
        predictor.update(before, zero, -one, before, zero)
    assert predictor.seen.sum() == 4
    assert predictor.error.item() == 0
    predictor.update(before, zero, one, after, zero)
    assert predictor.error.item() < 1e-8


def test_noise_does_not_generate_sustained_progress():
    rng = np.random.default_rng(17)
    predictor = ProgressPredictor(np, 32, 16)
    before = np.zeros((32, 16, 4), np.float32)
    zero = np.zeros(32, np.float32)
    scores = []
    for _ in range(256):
        after = rng.integers(0, 2, size=before.shape).astype(np.float32)
        scores.append(predictor.update(before, zero, zero, after, zero).mean())
    assert predictor.error.mean() > 0.2
    assert abs(np.mean(scores[-60:])) < 0.002


def test_habituation_requires_visual_change():
    predictor = ProgressPredictor(np, 2, 8, habituate=True)
    before = np.zeros((2, 8, 4), np.float32)
    after = np.ones_like(before)
    zero = np.zeros(2, np.float32)
    for _ in range(8):
        predictor.update(before, zero, zero, after, zero)
    after[0] = 0
    progress = predictor.update(before, zero, zero, after, zero)
    assert progress[0] == 0
    assert progress[1] > 0


def test_coverage_measures_unique_cells_and_exploration_removes_energy_changes():
    cfg = SimConfig(world=WorldConfig(n_food=1, n_poison=0, n_block=0))
    exploration_only(cfg)
    assert not cfg.external_reward
    assert cfg.word_rate == cfg.hunger_rate == 0
    world = World(1, cfg.world)
    world.pos[:] = [[1.2, 1.2]]
    world.heading[:] = 0
    world.shape_pos[:] = [[[1.9, 1.2]]]
    coverage = Coverage(world)
    info = world.step(np.ones(1), np.zeros(1))
    assert info["food"].item() == 1
    assert info["delta"].item() == 0.0
    coverage.add()
    assert coverage.fraction() == pytest.approx(0.01)
    world.pos[:] = [[5.1, 5.9]]
    coverage.add()
    assert coverage.fraction() == pytest.approx(0.02)


def test_gpu_progress_matches_reference():
    cp = pytest.importorskip("cupy")
    cpu, gpu = ProgressPredictor(np, 5, 8), ProgressPredictor(cp, 5, 8)
    rng = np.random.default_rng(9)
    before = np.zeros((5, 8, 4), np.float32)
    for _ in range(18):
        inputs = (before, rng.random(5, dtype=np.float32), rng.random(5, dtype=np.float32),
                  rng.random(before.shape, dtype=np.float32), rng.random(5) < 0.1)
        expected = cpu.update(*inputs)
        actual = gpu.update(*(cp.asarray(value) for value in inputs))
        np.testing.assert_allclose(actual.get(), expected, atol=1e-6)
