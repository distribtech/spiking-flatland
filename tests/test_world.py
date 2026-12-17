import math

import numpy as np
import pytest

from flatland.world import BLOCK, FOOD, POISON, World, WorldConfig


def test_rays_hit_wall_at_right_distance():
    w = World(1, WorldConfig(n_food=0, n_poison=0, n_block=1, n_rays=3, fov_deg=90, wrap=False))
    w.pos[:] = [[2.0, 5.0]]
    w.heading[:] = [0.0]  # facing +x
    w.shape_pos[:] = [[[1.0, 1.0]]]  # behind the agent
    o = w.observe()
    assert o["hit"][0].tolist() == [-1, -1, -1]
    assert o["dist"][0, 1] == pytest.approx(8.0, abs=1e-4)
    assert o["dist"][0, 0] == pytest.approx(5.0 / math.sin(math.pi / 4), abs=1e-3)  # leftmost ray hits the top wall
    assert o["word"][0] == -1


def test_word_and_colour_of_shape_in_front():
    w = World(1, WorldConfig(n_food=1, n_poison=0, n_block=0, n_rays=5))
    w.pos[:] = [[2.0, 5.0]]
    w.heading[:] = [0.0]
    w.shape_pos[:] = [[[6.0, 5.0]]]
    o = w.observe()
    assert o["hit"][0, 2] == 0
    assert o["dist"][0, 2] == pytest.approx(4.0 - w.cfg.shape_radius, abs=1e-4)
    assert o["word"][0] == 0                     # circle
    assert o["retina"][0, 2, :3].tolist() == [0.0, 1.0, 0.0]


def test_block_stops_agent_and_hurts():
    cfg = WorldConfig(n_food=0, n_poison=0, n_block=1)
    w = World(1, cfg)
    w.shape_pos[:] = [[[5.0, 5.0]]]
    w.shape_ang[:] = 0.0
    w.pos[:] = [[5.0 - cfg.shape_radius * 0.85 - cfg.agent_radius - 0.05, 5.0]]
    w.heading[:] = [0.0]
    e0 = float(w.energy[0])
    before = w.pos.copy()
    info = w.step(np.array([1.0]), np.array([0.0]))
    assert bool(info["bumped"][0])
    assert np.allclose(w.pos, before)
    assert float(w.energy[0]) == pytest.approx(e0 - cfg.bump_energy - cfg.energy_drain, abs=1e-6)


@pytest.mark.parametrize("kind,sign", [(FOOD, 1), (POISON, -1)])
def test_eating_changes_energy_and_respawns(kind, sign):
    counts = {FOOD: (1, 0), POISON: (0, 1)}[kind]
    cfg = WorldConfig(n_food=counts[0], n_poison=counts[1], n_block=0)
    w = World(1, cfg)
    w.energy[:] = 0.5
    w.pos[:] = [[5.0, 5.0]]
    w.heading[:] = [0.0]
    w.shape_pos[:] = [[[5.0 + cfg.max_speed + cfg.shape_radius, 5.0]]]
    info = w.step(np.array([1.0]), np.array([0.0]))
    change = cfg.food_energy if kind == FOOD else -cfg.poison_energy
    assert float(info["delta"][0]) == pytest.approx(change - cfg.energy_drain, abs=1e-6)
    assert np.linalg.norm(w.shape_pos[0, 0] - w.pos[0]) > 1.0   # moved away


def test_torus_wraps_movement_and_sight():
    cfg = WorldConfig(n_food=1, n_poison=0, n_block=0, n_rays=5)
    w = World(1, cfg)
    w.pos[:] = [[9.95, 5.0]]
    w.heading[:] = [0.0]                       # facing +x, the right edge just ahead
    w.shape_pos[:] = [[[1.5, 5.0]]]            # food just past the edge, on the left side
    o = w.observe()
    assert o["hit"][0, 2] == 0                 # seen through the edge
    assert o["dist"][0, 2] == pytest.approx(0.05 + 1.5 - cfg.shape_radius, abs=1e-4)
    info = w.step(np.array([1.0]), np.array([0.0]))
    assert not bool(info["bumped"][0])
    assert float(w.pos[0, 0]) == pytest.approx((9.95 + cfg.max_speed) % cfg.room, abs=1e-5)
    w.pos[:] = [[5.0, 9.99]]
    w.heading[:] = [math.pi / 2]               # up through the top edge
    w.step(np.array([1.0]), np.array([0.0]))
    assert 0.0 <= float(w.pos[0, 1]) < 0.2


def test_torus_empty_rays_see_nothing():
    w = World(1, WorldConfig(n_food=0, n_poison=0, n_block=1, n_rays=3))
    w.pos[:] = [[2.0, 5.0]]
    w.heading[:] = [0.0]
    w.shape_pos[:] = [[[5.0, 9.0]]]            # off to the side, out of view
    o = w.observe()
    assert o["hit"][0].tolist() == [-1, -1, -1]
    assert np.allclose(o["retina"][0], 0.0)    # black and no nearness


@pytest.mark.parametrize("wrap", [True, False])
def test_gpu_world_matches_numpy_rays(wrap):
    cp = pytest.importorskip("cupy")
    from flatland.world_gpu import WorldGPU
    g = WorldGPU(64, WorldConfig(seed=3, wrap=wrap))
    for _ in range(60):
        g.step(cp.full(64, 0.7, cp.float32), cp.full(64, 0.3, cp.float32))
    og = g.observe()
    w = World(64, WorldConfig(seed=3, wrap=wrap))
    w.pos, w.heading = g.pos.get(), g.heading.get()
    w.shape_pos, w.shape_ang, w.energy = g.shape_pos.get(), g.shape_ang.get(), g.energy.get()
    on = w.observe()
    assert np.mean(on["hit"] != og["hit"].get()) < 1e-3
    same = on["hit"] == og["hit"].get()
    assert np.abs(on["dist"] - og["dist"].get())[same].max() < 1e-3
    assert np.array_equal(on["word"], og["word"].get())
    # nobody starts inside a shape or outside the room
    assert w._dist_to_shapes(w.pos).min() > 0
    assert (w.pos >= 0).all() and (w.pos < w.cfg.room).all()
