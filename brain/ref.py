"""Numpy reference brain. Slow and memory-hungry (it materializes every synapse),
but simple enough to read; the CUDA brain must match it bit for bit."""
from __future__ import annotations

import numpy as np

from .topology import BrainConfig, Topology, hash3

NOISE_SALT = 0x6E01
SR_SALT = 0x5A17
TAG_MAX = 32767


class RefBrain:
    def __init__(self, cfg: BrainConfig, n_agents: int, topo: Topology | None = None):
        self.cfg = cfg
        self.topo = topo = topo or Topology(cfg)
        self.A = n_agents
        self.B = 1 if cfg.shared else n_agents
        self.src = topo.src_table()                       # (N, S) gids
        self.src_inh = topo.inh[self.src]                 # (N, S)
        self.plastic = ~self.src_inh
        self.sign = np.where(self.src_inh, -cfg.inh_gain, 1).astype(np.int64)
        st = topo.init_state(n_agents)
        for k, v in st.items():
            setattr(self, k, v)
        self.tick_count = 0
        self.step_count = 0
        self.lr_shift = cfg.effective_lr_shift(n_agents)
        m0 = topo.start["motor"]
        self.motor = slice(m0, m0 + topo.by_name["motor"].size)

    STATE_KEYS = ("w", "v", "refr", "thr", "hacc", "trace", "acc", "tag", "spk")

    def state(self) -> dict:
        return {k: getattr(self, k).copy() for k in self.STATE_KEYS}

    def set_weights(self, weights):
        self.w = np.array(weights, dtype=np.int32)

    def load_state(self, st: dict):
        for k in self.STATE_KEYS:
            setattr(self, k, np.array(st[k], dtype=bool if k == "spk" else np.int32))

    def tick(self, inputs: np.ndarray):
        """One network tick. inputs: int (A, n_in) in 0..255 (sigma-delta rate * 256)."""
        cfg, topo = self.cfg, self.topo
        A, N, NI = self.A, topo.n_lif, topo.n_in
        # input layer: first-order sigma-delta
        self.acc += inputs
        s_in = self.acc >= 256
        self.acc -= 256 * s_in

        pre = self.spk[:, self.src]                       # (A, N, S) spikes of the previous tick
        w = self.w[np.arange(A) % self.B]                 # (A, N, S)
        I = (pre * w * self.sign).sum(-1)
        h = hash3(cfg.seed ^ NOISE_SALT, self.tick_count, np.arange(A * N, dtype=np.uint32).reshape(A, N))
        I = I + np.where((h & 0xFFFF).astype(np.int64) < topo.noise_p, topo.noise_amp, 0)

        r = self.refr
        active = r == 0
        r = np.maximum(r - 1, 0)
        v_new = np.maximum(self.v - (self.v >> cfg.leak_shift) + I, cfg.vmin)
        v = np.where(active, v_new, self.v)
        spike = active & (v >= self.thr)
        self.v = np.where(spike, 0, v).astype(np.int32)
        self.refr = np.where(spike, cfg.refractory, r).astype(np.int32)

        ha = self.hacc + spike * 1024 - cfg.target_rate
        up, down = ha >= cfg.homeo_h, ha <= -cfg.homeo_h
        step = 1 + (self.thr >> cfg.homeo_mul_shift)
        self.thr = np.clip(self.thr + up * step - down * step, cfg.thr_min, cfg.thr_max).astype(np.int32)
        self.hacc = (ha - up * cfg.homeo_h + down * cfg.homeo_h).astype(np.int32)

        self._mark(self.tag, self.trace, pre, spike)
        spk = np.concatenate([s_in, spike], axis=1)
        self.trace = (self.trace - (self.trace >> cfg.trace_shift) + spk * cfg.trace_inc).astype(np.int32)
        self.spk = spk
        self.tick_count += 1

    def _mark(self, tag, trace, pre, spike):
        cfg = self.cfg
        x_pre = trace[:, self.src]
        x_post = trace[:, self.topo.n_in:]
        if cfg.ltd_mode == "rate":
            ltd = np.full_like(x_post, cfg.ltd_const)
        else:
            ltd = (x_post * cfg.ltd_num) >> cfg.ltd_shift
        d = spike[..., None] * x_pre - pre * ltd[..., None]
        d = d * self.plastic
        np.clip(tag + d, -TAG_MAX, TAG_MAX, out=tag)

    def run_step(self, inputs: np.ndarray, record: int | None = None):
        """ticks_per_step ticks with constant inputs. Returns motor spike counts (A, n_motor)
        and, if record is an agent index, its spikes (T, n_all)."""
        counts = 0
        self.counts = np.zeros((self.A, self.topo.n_all), np.int32)
        rec = []
        for _ in range(self.cfg.ticks_per_step):
            self.tick(inputs)
            counts = counts + self.spk[:, self.motor]
            self.counts += self.spk
            if record is not None:
                rec.append(self.spk[record].copy())
        return np.asarray(counts, np.int32), (np.array(rec) if record is not None else None)

    def learn(self, dopamine: np.ndarray):
        """Three-factor update with one dopamine value per agent, then tag decay."""
        self._apply_weights(dopamine, self.tag)
        self.tag -= self.tag >> self.cfg.tag_decay_shift

    def replay(self, frames, dopamine):
        """Replay one recorded spike frame per tick, with isolated traces and tags."""
        if frames.ndim != 3 or not len(frames) or frames.shape[1:] != self.spk.shape or frames.dtype != bool:
            raise ValueError("expected a sequence of boolean spike frames")
        if dopamine.shape != (self.A,):
            raise ValueError("expected one dopamine value per episode")
        cfg = self.cfg
        trace = np.zeros_like(self.trace)
        tag = np.zeros_like(self.tag)
        prev = np.zeros_like(self.spk)
        for index, frame in enumerate(frames):
            if index and (len(frames) - index) % cfg.ticks_per_step == 0:
                tag -= tag >> cfg.tag_decay_shift
            self._mark(tag, trace, prev[:, self.src], frame[:, self.topo.n_in:])
            trace += frame * cfg.trace_inc - (trace >> cfg.trace_shift)
            prev = frame
        self._apply_weights(dopamine, tag)

    def _apply_weights(self, dopamine, tag):
        cfg = self.cfg
        A, B, N, S = self.A, self.B, self.topo.n_lif, cfg.syn
        dop = np.asarray(dopamine, np.int64)
        if np.any(dop != 0):
            num = (dop.reshape(A // B, B, 1, 1) * tag.reshape(A // B, B, N, S)).sum(0) * cfg.lr_num
            num = num * self.plastic[None]
            if cfg.balance:  # heterosynaptic balance per 64-synapse chunk
                C = cfg.chunks
                n_p = self.plastic.reshape(N, C, 64).sum(-1)                       # (N, C)
                tot = num.reshape(B, N, C, 64).sum(-1)
                mean = np.where(n_p > 0, tot // np.maximum(n_p, 1), 0)
                num = num - np.repeat(mean, 64, axis=-1) * self.plastic[None]
            sh = self.lr_shift
            if cfg.soft_bounds:
                w0 = self.w.astype(np.int64)
                num = (num * np.where(num > 0, 15 - w0, w0)) >> 3
            dl = num >> sh
            rem = num - (dl << sh)
            idx = ((np.arange(B)[:, None, None] * S + np.arange(S)[None, None, :]) * N
                   + np.arange(N)[None, :, None]).astype(np.uint32)
            h = hash3(cfg.seed ^ SR_SALT, self.step_count, idx).astype(np.int64)
            dl = dl + ((h & ((1 << sh) - 1)) < rem)
            dl = dl * self.plastic[None]
            self.w = np.clip(self.w + dl, 0, 15).astype(np.int32)
        self.step_count += 1
