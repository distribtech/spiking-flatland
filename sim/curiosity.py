"""Learning progress for action-conditioned predictions of the next retinal frame."""

from __future__ import annotations

import numpy as np


def exploration_only(cfg):
    cfg.external_reward = False
    cfg.hunger_rate = cfg.word_rate = 0.0
    cfg.world.food_energy = cfg.world.poison_energy = 0.0
    cfg.world.energy_drain = cfg.world.bump_energy = 0.0


class ProgressPredictor:
    """Each receptor learns its next RGB and proximity from its own state and motor copy."""

    def __init__(self, xp, agents, rays, habituate=False):
        self.xp = xp
        self.habituate = habituate
        self.rays = xp.asarray(np.linspace(0, rays - 1, min(rays, 16), dtype=np.int32))
        self.agents = xp.arange(agents)[:, None]
        self.sensors = xp.arange(len(self.rays))[None, :]
        shape = (agents, len(self.rays), 10 * 9)
        self.prediction = xp.zeros((*shape, 4), xp.float32)
        self.fast = xp.zeros(shape, xp.float32)
        self.slow = xp.zeros(shape, xp.float32)
        self.seen = xp.zeros(shape, bool)
        self.error = xp.zeros(agents, xp.float32)
        self.progress = xp.zeros(agents, xp.float32)

    def update(self, before, forward, turn, after, died):
        xp = self.xp
        current = before[:, self.rays]
        rgb = current[:, :, :3]
        depth = xp.minimum((current[:, :, 3] * 3).astype(xp.int32), 2)
        state = xp.where(rgb.max(axis=2) > 0, 1 + rgb.argmax(axis=2) * 3 + depth, 0)
        speed = (forward > 0).astype(xp.int32) + (forward > 0.4)
        direction = (turn > -0.1).astype(xp.int32) + (turn > 0.1)
        address = (self.agents, self.sensors, state * 9 + (speed * 3 + direction)[:, None])
        known = self.seen[address]
        previous = self.prediction[address]
        prediction = xp.where(known[:, :, None], previous, current)
        residual = after[:, self.rays] - prediction
        error = (residual * residual).mean(axis=2)
        valid = (died == 0)[:, None]
        if self.habituate:
            change = xp.abs(after[:, self.rays] - current).max(axis=2)
            activity = xp.minimum(1, 8 * change)
            self.progress = ((self.slow[address] - self.fast[address]) * activity * valid).mean(axis=1)
        averages = []
        for table, rate in ((self.fast, 0.25), (self.slow, 0.03125)):
            old = table[address]
            updated = xp.where(known, old + rate * (error - old), error)
            table[address] = xp.where(valid, updated, old)
            averages.append(updated)
        self.prediction[address] = xp.where(valid[:, :, None], prediction + residual * 0.125, previous)
        self.seen[address] = known | valid
        self.error = (error * valid).mean(axis=1)
        if not self.habituate:
            self.progress = ((averages[1] - averages[0]) * valid).mean(axis=1)
        return self.progress


class Coverage:
    """An evaluator only. Grid coordinates never enter the predictor or the brain."""

    def __init__(self, world, resolution=10):
        self.world = world
        self.resolution = resolution
        self.agents = world.xp.arange(world.n)
        self.visited = world.xp.zeros((world.n, resolution ** 2), bool)
        self.add()

    def add(self):
        coords = (self.world.pos * (self.resolution / self.world.cfg.room)).astype(self.world.xp.int32)
        coords = coords.clip(0, self.resolution - 1)
        self.visited[self.agents, coords[:, 0] * self.resolution + coords[:, 1]] = True

    def fraction(self):
        return float(self.visited.mean())
