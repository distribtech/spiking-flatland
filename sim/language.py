"""Ground a word in a visible contour and learn how to turn toward a salient ray."""

from __future__ import annotations

import numpy as np


N_CODES = 4 * 7 * 12


def contours(xp, retina, fov_deg, view_dist):
    """Bin each continuous surface by its length, accumulated bend and number of bends."""
    agents, rays = retina.shape[:2]
    distance = (1 - retina[:, :, 3]) * view_dist
    visible = (retina[:, :, 3] > 0) & (retina[:, :, :3].max(axis=2) > 0)
    linked = visible[:, 1:] & visible[:, :-1] & (xp.abs(xp.diff(distance, axis=1)) < 0.8)
    blank = xp.zeros((agents, 1), dtype=xp.int32)
    segment = xp.concatenate((blank, xp.cumsum(~linked, axis=1)), axis=1)
    address = (xp.arange(agents)[:, None], segment)

    def by_segment(values):
        totals = xp.zeros_like(distance)
        xp.add.at(totals, address, values.astype(xp.float32))
        return totals[address]

    half = np.radians(fov_deg) / 2
    angles = xp.linspace(half, -half, rays, dtype=xp.float32)
    horizontal = xp.diff(distance * xp.cos(angles), axis=1)
    vertical = xp.diff(distance * xp.sin(angles), axis=1)
    lengths = xp.sqrt(horizontal ** 2 + vertical ** 2) * linked
    slope = xp.arctan2(vertical, horizontal)
    change = xp.abs(xp.diff(slope, axis=1))
    bend = xp.minimum(change, 2 * np.pi - change) * (linked[:, 1:] & linked[:, :-1])
    bend = xp.concatenate((blank, bend, blank), axis=1)
    length = by_segment(xp.concatenate((blank, lengths), axis=1))
    turns = xp.minimum(by_segment(bend > 0.01), 3)
    angle = xp.clip(xp.rint(by_segment(bend) * (6 / np.pi)), 0, 6)
    size = xp.clip(xp.rint(length * 5), 0, 11)
    code = ((turns * 7 + angle) * 12 + size).astype(xp.int32)
    return code, visible


def learn_vocabulary(retina, labels, cfg):
    code, visible = contours(np, retina, cfg.fov_deg, cfg.view_dist)
    centre = cfg.n_rays // 2
    valid = (labels >= 0) & visible[:, centre]
    counts = np.zeros((3, N_CODES), np.float32)
    np.add.at(counts, (labels[valid], code[valid, centre]), 1)
    return counts / np.maximum(1, counts.sum(axis=0, keepdims=True))


def learn_turns(before, turn, after):
    """Reinforce active ray-to-turn links when a random turn improves fixation."""
    centrality = 1 - np.linspace(-1, 1, before.shape[1]) ** 2

    def score(frame):
        return (frame * centrality).sum(axis=1) / np.maximum(frame.sum(axis=1), 1)

    reward = score(after) - score(before)
    weights = (before * (turn * reward)[:, None]).sum(axis=0) / np.maximum(before.sum(axis=0), 1)
    return (weights / max(1e-8, np.abs(weights).max())).astype(np.float32)


def demonstrations(examples, seed):
    """The teacher names a centred shape. Motor practice uses only visual feedback."""
    from flatland.world import World, WorldConfig

    cfg = WorldConfig(n_food=1, n_poison=1, n_block=1, room=16, wrap=False, seed=seed)
    rng = np.random.default_rng(seed)
    frames, labels, before, turns, after = [], [], [], [], []
    for start in range(0, examples, 96):
        count = min(96, examples - start)
        world = World(count, cfg)
        world.pos.fill(cfg.room / 2)
        world.heading.fill(0)
        world.shape_pos[:] = [[3, 2], [3, 5], [3, 11]]
        world.shape_ang[:] = rng.uniform(-np.pi, np.pi, (count, 3))
        targets = np.arange(count) % 3
        world.shape_pos[np.arange(count), targets, 0] = cfg.room / 2 + rng.uniform(1.1, 4.5, count)
        world.shape_pos[np.arange(count), targets, 1] = cfg.room / 2
        sample = world.observe()
        labels.append(sample["word"])
        frames.append(sample["retina"])
        world.heading[:] = rng.uniform(-0.6, 0.6, count)
        before.append(world.observe()["retina"][:, :, 3] > 0)
        action = rng.uniform(-1, 1, count)
        turns.append(action)
        world.step(np.zeros(count), action)
        after.append(world.observe()["retina"][:, :, 3] > 0)
    return tuple(np.concatenate(items) for items in (frames, labels, before, turns, after))


def train_guide(examples, seed):
    from flatland.world import WorldConfig

    frames, labels, before, turns, after = demonstrations(examples, seed)
    return learn_vocabulary(frames, labels, WorldConfig()), learn_turns(before, turns, after)


class WordGuide:
    def __init__(self, xp, cfg, vocabulary, steering):
        if vocabulary.shape != (3, N_CODES) or steering.shape != (cfg.n_rays,):
            raise ValueError("incompatible word guide")
        self.xp, self.cfg = xp, cfg
        self.vocabulary = xp.asarray(vocabulary)
        self.steering = xp.asarray(steering)

    def attend(self, retina, command):
        xp = self.xp
        code, visible = contours(xp, retina, self.cfg.fov_deg, self.cfg.view_dist)
        confidence = self.vocabulary[xp.clip(command, 0, 2)[:, None], code]
        return xp.where(visible & (command >= 0)[:, None] & (confidence > 0.5), confidence, 0)

    def guide(self, retina, command, forward, turn):
        xp = self.xp
        active = self.attend(retina, command)
        strength = active.sum(axis=1)
        orient = (active * self.steering).sum(axis=1) / xp.maximum(strength, 1)
        steer = xp.where(strength > 0, orient, 0.55)
        drive = xp.where(strength > 0, 1.0, 0.1)
        return (xp.where(command >= 0, forward * drive, forward).astype(xp.float32),
                xp.clip(turn + xp.where(command >= 0, steer, 0), -1, 1).astype(xp.float32))
