"""Glue: world -> sensory encoding -> brain -> motor readout -> world, plus the
innate "hypothalamus" that turns energy changes into a global dopamine signal."""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

from brain.topology import BrainConfig, Topology
from flatland.world import WorldConfig
from sim.curiosity import ProgressPredictor
from sim.replay import EpisodeBuffer

N_WORD_COPIES = 8
N_HUNGER = 40


@dataclass
class SimConfig:
    n_agents: int = 256
    world: WorldConfig = field(default_factory=WorldConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    gpu: bool = True
    learn: bool = True
    replay_interval: int = 0
    replay_length: int = 30
    shuffle_replay: bool = False
    curiosity_gain: int = 0
    habituate: bool = False
    external_reward: bool = True
    shift_curiosity: bool = False
    ray_rate: float = 0.6        # max sigma-delta rate of ray channels (spikes per tick)
    word_rate: float = 0.5
    hunger_rate: float = 0.8
    motor_gain: float = 2.0      # turn = gain * (L - R) / (L + R + 1), same for forward/back
    base_forward: float = 0.25   # innate forward drive (a central pattern generator); learning adds to it
    hypo_threshold: int = 6      # in energy/1000 units; drain alone never reaches it
    hypo_leak_shift: int = 2
    dopamine_scale: int = 1      # dopamine = scale * hypothalamus output, clipped to +-127
    baseline_shift: int = 8      # dopamine minus a running average of itself (~2^shift steps); 0: off


class Hypothalamus:
    """Two innate integrate-and-fire neurons that never learn: "good" integrates energy
    gains, "bad" energy losses. A spike emits dopamine proportional to its potential."""

    def __init__(self, n, xp, threshold, leak_shift, scale):
        self.xp, self.th, self.ls, self.scale = xp, threshold, leak_shift, scale
        self.good = xp.zeros(n, xp.int32)
        self.bad = xp.zeros(n, xp.int32)

    def __call__(self, delta):
        xp = self.xp
        inp = xp.rint(delta * 1000).astype(xp.int32)
        self.good += xp.maximum(inp, 0) - (self.good >> self.ls)
        self.bad += xp.maximum(-inp, 0) - (self.bad >> self.ls)
        g, b = self.good >= self.th, self.bad >= self.th
        dop = xp.where(g, xp.minimum(self.good, 127), 0) - xp.where(b, xp.minimum(self.bad, 127), 0)
        self.good = xp.where(g, 0, self.good)
        self.bad = xp.where(b, 0, self.bad)
        return xp.clip(dop * self.scale, -127, 127).astype(xp.int32)


class Sim:
    def __init__(self, cfg: SimConfig | None = None):
        self.cfg = cfg = cfg or SimConfig()
        n = cfg.n_agents
        if cfg.gpu:
            import cupy as cp
            from flatland.world_gpu import WorldGPU
            from brain.gpu import GPUBrain
            self.xp = cp
            self.world = WorldGPU(n, cfg.world)
            self.topo = Topology(cfg.brain)
            self.brain = GPUBrain(cfg.brain, n, self.topo)
        else:
            from flatland.world import World
            from brain.ref import RefBrain
            self.xp = np
            self.world = World(n, cfg.world)
            self.topo = Topology(cfg.brain)
            self.brain = RefBrain(cfg.brain, n, self.topo)
        xp = self.xp
        topo = self.topo
        assert topo.by_name["rays"].size == 4 * cfg.world.n_rays
        assert topo.by_name["context"].size == 3 * N_WORD_COPIES + N_HUNGER
        pops = topo.motor_pops()
        self.pop_mask = xp.asarray(np.stack([np.isin(np.arange(topo.by_name["motor"].size), p) for p in pops]).T
                                   .astype(np.float32))           # (n_motor, 4)
        self.pop_size = xp.asarray(np.array([len(p) for p in pops], np.float32))
        self.hypo = Hypothalamus(n, xp, cfg.hypo_threshold, cfg.hypo_leak_shift, cfg.dopamine_scale)
        self.baseline = xp.zeros(n, xp.int32)   # running mean of raw dopamine, fixed point x256
        self.word_override = None      # (n,) int: force a word neuron on (-1: none), for test 3
        self.guide = None
        self.steps = 0
        self.last = {}
        self.replay = EpisodeBuffer(self) if cfg.replay_interval else None
        self.predictor = ProgressPredictor(xp, n, cfg.world.n_rays, cfg.habituate) if cfg.curiosity_gain else None

    def encode(self, obs):
        xp, cfg = self.xp, self.cfg
        n = cfg.n_agents
        rays = (obs["retina"].reshape(n, -1) * (255 * cfg.ray_rate)).astype(xp.int32)
        word = obs["word"] if self.word_override is None else self.word_override
        wv = xp.zeros((n, 3, N_WORD_COPIES), xp.int32)
        onehot = (word[:, None] == xp.arange(3)[None, :])
        wv += (onehot[..., None] * int(255 * cfg.word_rate)).astype(xp.int32)
        hunger = xp.repeat((obs["hunger"] * (255 * cfg.hunger_rate)).astype(xp.int32)[:, None], N_HUNGER, axis=1)
        return xp.concatenate([rays, wv.reshape(n, -1), hunger], axis=1)

    def motor(self, counts):
        xp, cfg = self.xp, self.cfg
        c = counts.astype(xp.float32) @ self.pop_mask                           # (n,4): F,B,L,R
        fwd = xp.clip(cfg.base_forward + cfg.motor_gain * (c[:, 0] - c[:, 1]) / (c[:, 0] + c[:, 1] + 1), -1, 1)
        turn = xp.clip(cfg.motor_gain * (c[:, 2] - c[:, 3]) / (c[:, 2] + c[:, 3] + 1), -1, 1)
        return fwd, turn

    def act(self, obs, record: int | None = None):
        inputs = self.encode(obs)
        counts, rec = self.brain.run_step(inputs, record=record)
        fwd, turn = self.motor(counts)
        if self.guide is not None and self.word_override is not None:
            fwd, turn = self.guide.guide(obs["retina"], self.word_override, fwd, turn)
        return fwd, turn, rec

    def step(self, record: int | None = None):
        xp = self.xp
        obs = self.world.observe()
        if self.predictor is not None and self.cfg.gpu:
            obs = {key: value.copy() for key, value in obs.items()}
        fwd, turn, rec = self.act(obs, record)
        info = self.world.step(fwd, turn)
        raw = self.hypo(info["delta"]) if self.cfg.external_reward else xp.zeros(self.cfg.n_agents, xp.int32)
        if self.predictor is not None:
            next_frame = self.world.observe()["retina"]
            progress = self.predictor.update(obs["retina"], fwd, turn, next_frame, info["died"])
            if self.cfg.shift_curiosity:
                progress = xp.roll(progress, 1)
            intrinsic = xp.rint(progress * self.cfg.curiosity_gain).astype(xp.int32)
            raw = xp.clip(raw + intrinsic, -127, 127)
        dop = raw
        if self.cfg.baseline_shift:
            # reward prediction error: compare with what this agent usually gets
            self.baseline += (raw * 256 - self.baseline) >> self.cfg.baseline_shift
            dop = xp.clip(raw - (self.baseline >> 8), -127, 127).astype(xp.int32)
        if self.cfg.learn:
            self.brain.learn(dop)
            if self.replay is not None:
                self.replay.record(self.brain, info, dop)
        self.steps += 1
        self.last = {"obs": obs, "info": info, "dop": dop, "raw_dop": raw, "fwd": fwd, "turn": turn, "rec": rec}
        return self.last

    def save(self, path: str, tags: bool = False):
        """Brain state, hypothalamus baseline and step count (not the world layout).
        Eligibility tags are large (agents x synapses) and saved only if asked."""
        import os
        st = self.brain.state()
        if not tags:
            st.pop("tag")
        else:
            st["tag"] = st["tag"].astype(np.int16)
        g = (lambda a: a.get()) if self.cfg.gpu else (lambda a: a)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, steps=self.steps, baseline=g(self.baseline), w=st.pop("w").astype(np.uint8),
                            tick_count=self.brain.tick_count, step_count=self.brain.step_count, **st)
        os.replace(tmp, path)

    def load(self, path: str, weights_only: bool = False):
        """Load a checkpoint. weights_only (or a different agent count) keeps fresh neuron
        state and takes weights plus the median threshold of each neuron."""
        with np.load(path) as d:
            weights = d["w"]
            expected = (self.brain.B, self.topo.n_lif, self.cfg.brain.syn)
            if weights.shape != expected:
                raise ValueError(f"checkpoint weights {weights.shape} do not match brain {expected}")
            if weights_only or d["v"].shape != self.brain.v.shape:
                self.brain.set_weights(weights)
                self.brain.thr[:] = self.xp.asarray(np.median(d["thr"], axis=0).astype(np.int32))
                return
            st = self.brain.state()
            st = {key: d[key] if key in d else np.zeros_like(value) for key, value in st.items()}
            self.brain.tick_count, self.brain.step_count = int(d["tick_count"]), int(d["step_count"])
            self.baseline = self.xp.asarray(d["baseline"])
            self.steps = int(d["steps"])
            self.brain.load_state(st)

    def layer_rates(self):
        """Mean spikes per neuron per tick in each layer over the last step (all agents)."""
        topo, T = self.topo, self.cfg.brain.ticks_per_step
        c = self.brain.counts
        return {l.name: float(c[:, topo.start[l.name]:topo.start[l.name] + l.size].mean()) / T for l in topo.layers}


def distance_rates(metrics):
    distance = metrics["distance"]
    return {key + "_per_100_distance": metrics[key] * 100 / distance if distance else None
            for key in ("food", "poison", "bumps")}


class Meter:
    """Windowed per-step averages of world events, per 1000 agent-steps."""

    def __init__(self, sim: Sim):
        self.sim = sim
        self.reset()

    def reset(self):
        self.acc = {"bumps": 0.0, "food": 0.0, "poison": 0.0, "deaths": 0.0, "dop_pos": 0.0, "dop_neg": 0.0,
                    "energy": 0.0, "fwd": 0.0, "abs_turn": 0.0, "distance": 0.0}
        self.n = 0
        self.prediction_stats = None
        self.t0 = time.time()

    def add(self, last):
        xp = self.sim.xp
        i = last["info"]
        d = last["dop"]
        distance = xp.abs(last["fwd"]) * self.sim.cfg.world.max_speed * (i["bumped"] == 0)
        vals = xp.stack([i["bumped"].sum(), i["food"].sum(), i["poison"].sum(), i["died"].sum(),
                         (d > 0).sum(), (d < 0).sum(), self.sim.world.energy.mean() * self.sim.cfg.n_agents,
                         last["fwd"].sum(), xp.abs(last["turn"]).sum(), distance.sum()]).astype(xp.float64)
        self._buf = vals if self.n == 0 else self._buf + vals
        if self.sim.cfg.curiosity_gain:
            predictor = self.sim.predictor
            stats = xp.stack([predictor.error.mean(), predictor.progress.mean()])
            self.prediction_stats = stats if self.n == 0 else self.prediction_stats + stats
        self.n += 1

    def read(self):
        if self.n == 0:
            return {}
        v = self._buf.get() if self.sim.cfg.gpu else self._buf
        per = 1000.0 / (self.n * self.sim.cfg.n_agents)
        keys = list(self.acc)
        out = {k: float(v[q]) * per for q, k in enumerate(keys)}
        out["energy"] /= 1000.0
        out["fwd"] /= 1000.0
        out["abs_turn"] /= 1000.0
        out.update(distance_rates(out))
        if self.prediction_stats is not None:
            out["prediction_error"], out["progress"] = map(float, self.prediction_stats / self.n)
        out["steps_per_s"] = self.n / max(time.time() - self.t0, 1e-9)
        return out
