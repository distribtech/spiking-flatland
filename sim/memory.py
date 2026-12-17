"""Delayed approach task. Only the simulator and scorer see the target while occluded."""

from __future__ import annotations

import math
import numpy as np


CONDITIONS = ("visible", "blind", "hidden", "recall", "shuffled")


class RetinalTrace:
    """A fading copy of the last frame, shifted by the agent's own turns."""

    def __init__(self, xp, retina, fov_deg, half_life=64):
        self.xp = xp
        self.frame = retina.copy()
        self.age = 0
        self.half_life = half_life
        self.offset = xp.zeros(retina.shape[0], xp.float32)
        self.scale = (retina.shape[1] - 1) / math.radians(fov_deg)

    def advance(self, angle):
        self.offset += angle * self.scale
        self.age += 1

    def recall(self):
        xp = self.xp
        agents, rays, _ = self.frame.shape
        index = xp.arange(rays)[None, :] - xp.rint(self.offset).astype(xp.int32)[:, None]
        valid = (index >= 0) & (index < rays)
        image = self.frame[xp.arange(agents)[:, None], xp.clip(index, 0, rays - 1)]
        return image * valid[:, :, None] * (2.0 ** (-self.age / self.half_life))


def positions(agents, seed, room):
    rng = np.random.default_rng(seed)
    side = rng.permutation(np.tile([-1, 1], agents // 2))
    distance = rng.uniform(2.0, 2.8, agents)
    angle = side * np.radians(rng.uniform(24, 34, agents))
    target = room / 2 + distance[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return target.astype(np.float32), side, rng.permutation(agents)


def delayed_approach(sim, condition, delay, steps, seed, glimpse=6):
    cfg, world, xp = sim.cfg, sim.world, sim.xp
    if cfg.learn or (cfg.world.n_food, cfg.world.n_poison, cfg.world.n_block) != (1, 0, 0):
        raise ValueError("use a frozen brain and a world containing only one food item")
    if condition not in CONDITIONS or cfg.n_agents % 2 or delay < 0 or steps < 1 or glimpse < 1:
        raise ValueError("expected a known condition, even population, positive glimpse and steps, nonnegative delay")
    target, side, permutation = positions(cfg.n_agents, seed, cfg.world.room)
    world.pos.fill(cfg.world.room / 2)
    world.heading.fill(0)
    world.energy.fill(0.5)
    world.shape_pos[:, 0] = xp.asarray(target)
    sim.word_override = xp.full(cfg.n_agents, -1, xp.int32)
    sight = world.observe()
    blank = {"retina": xp.zeros_like(sight["retina"]), "hunger": sight["hunger"].copy()}
    trace = RetinalTrace(xp, sight["retina"], cfg.world.fov_deg)
    if condition == "shuffled":
        trace.frame = trace.frame[xp.asarray(permutation)]
    for _ in range(glimpse):
        sim.act(blank if condition == "blind" else sight)
    for _ in range(delay):
        sim.act(blank)
        trace.advance(0.0)

    reached = xp.zeros(cfg.n_agents, bool)
    first = xp.full(cfg.n_agents, steps, xp.int32)
    early_turn = xp.zeros(cfg.n_agents, xp.float32)
    for step in range(1, steps + 1):
        if condition == "visible":
            obs = world.observe()
        else:
            obs = dict(blank, hunger=1.0 - world.energy)
            if condition in ("recall", "shuffled"):
                obs["retina"] = trace.recall()
        fwd, turn, _ = sim.act(obs)
        if step <= 10:
            early_turn += turn * cfg.world.max_turn
        info = world.step(fwd, turn)
        trace.advance(turn * cfg.world.max_turn)
        hit = info["food"] > 0
        first[hit & ~reached] = step
        reached |= hit
    return {"reached": int(reached.sum()), "hit_fraction": float(reached.mean()),
            "turned_toward_fraction": float((early_turn * xp.asarray(side) > 0).mean()),
            "first_contact_capped": float(first.mean())}
