from types import SimpleNamespace

import numpy as np
import pytest

from flatland.world import World, WorldConfig
from scripts.survival import summarize
from sim.runner import Meter, SimConfig


@pytest.mark.parametrize("gpu", [False, True])
def test_torus_unplaced_shapes_do_not_block_origin(gpu):
    world_class = World
    if gpu:
        pytest.importorskip("cupy")
        from flatland.world_gpu import WorldGPU
        world_class = WorldGPU
    world = world_class(256, WorldConfig(seed=7, n_food=2, n_poison=0, n_block=0))
    first = world.shape_pos[:, 0]
    positions = first.get() if gpu else first
    nearest = np.minimum(positions, world.cfg.room - positions)
    assert np.linalg.norm(nearest, axis=1).min() < 1.0


def test_meter_counts_reverse_movement_but_not_blocked_motion():
    cfg = SimConfig(n_agents=3, gpu=False, world=WorldConfig(max_speed=1.0))
    meter = Meter(SimpleNamespace(cfg=cfg, xp=np, world=SimpleNamespace(energy=np.ones(3))))
    info = {"bumped": np.array([0, 0, 1]), "food": np.array([1, 0, 0]),
            "poison": np.zeros(3), "died": np.array([0, 1, 0])}
    meter.add({"info": info, "dop": np.zeros(3), "fwd": np.array([0.5, -0.25, 1.0]), "turn": np.zeros(3)})
    result = meter.read()
    assert result["distance"] == pytest.approx(250)
    assert result["food_per_100_distance"] == pytest.approx(100 / 0.75)
    assert result["bumps_per_100_distance"] == pytest.approx(100 / 0.75)


def test_survival_pooling_uses_total_distance_even_for_stationary_worlds():
    rows = [{"distance": 0, "food": 0, "poison": 0, "bumps": 1, "bumps_per_100_distance": None},
            {"distance": 8, "food": 2, "poison": 1, "bumps": 3, "bumps_per_100_distance": 37.5}]
    assert summarize(rows)["bumps_per_100_distance"] == 50
    assert summarize(rows[:1])["food_per_100_distance"] is None
