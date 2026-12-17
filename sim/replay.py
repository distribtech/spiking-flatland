"""Collect sequences ending in food or poison, then replay them in parallel."""

from __future__ import annotations

import numpy as np


class EpisodeBuffer:
    def __init__(self, sim):
        cfg = sim.cfg
        if not cfg.brain.shared or cfg.replay_length < 2 or cfg.replay_interval < 1:
            raise ValueError("replay requires a shared brain, length >= 2 and a positive interval")
        self.xp = xp = sim.xp
        self.length = cfg.replay_length
        self.interval = cfg.replay_interval
        self.shuffle = cfg.shuffle_replay
        self.rng = np.random.default_rng(cfg.brain.seed)
        spikes = sim.brain.spk
        self.history = xp.empty((self.interval + self.length - 1, *spikes.shape), spikes.dtype)
        self.outcomes = xp.empty((self.interval, cfg.n_agents), xp.int32)
        self.age = xp.zeros(cfg.n_agents, xp.int32)
        self.used = 0
        self.replayed = 0
        self.batches = 0

    def record(self, brain, info, dopamine):
        xp = self.xp
        self.history[self.used + self.length - 1] = brain.spk
        self.age += 1
        event = (info["food"] > 0) | (info["poison"] > 0)
        self.outcomes[self.used] = xp.where(event & (self.age >= self.length), dopamine, 0)
        self.age *= info["died"] == 0
        self.used += 1
        if self.used == self.interval:
            self.sleep(brain)

    def sleep(self, brain):
        xp = self.xp
        times, agents = xp.nonzero(self.outcomes[:self.used])
        if len(times):
            size = self.outcomes.shape[1]
            selected = xp.asarray(self.rng.choice(len(times), size=size, replace=len(times) < size))
            times, agents = times[selected], agents[selected]
            index = times[None, :] + xp.arange(self.length)[:, None]
            frames = self.history[index, agents[None, :]]
            if self.shuffle:
                frames = frames[xp.asarray(self.rng.permutation(self.length))]
            brain.replay(frames, self.outcomes[times, agents])
            self.batches += 1
            self.replayed += size
        keep = self.length - 1
        self.history[:keep] = self.history[self.used:self.used + keep].copy()
        self.used = 0
