"""Network layout, integer hashing and connection rules shared by the numpy
reference and the CUDA brain.

Neurons are numbered globally (gid): input layers first, then LIF layers.
Connections are not stored: synapse k of neuron gid gets its source from
hash(gid, k) and the layer's projection rule (local around the topographic
position, or global). Only the weights (4-bit, 0..15) are stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

M32 = 0xFFFFFFFF


def hash32(x):
    """lowbias32 integer hash, vectorized over uint32 (same constants as the CUDA code)."""
    x = np.asarray(x).astype(np.uint32)
    x = x ^ (x >> np.uint32(16))
    x = x * np.uint32(0x7FEB352D)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x846CA68B)
    x = x ^ (x >> np.uint32(16))
    return x


def hash3(a, b, c):
    """h(a ^ h(b ^ h(c))) — the combination used for noise and stochastic rounding."""
    u = np.uint32
    return hash32(u(a) ^ hash32(np.asarray(b).astype(u) ^ hash32(c)))


@dataclass
class Projection:
    src: str
    n_syn: int
    radius_permille: int = -1   # -1: global (any neuron of src); else half-width as ‰ of src size


@dataclass
class Layer:
    name: str
    size: int
    kind: str = "lif"           # "input" or "lif"
    inh_every: int = 0          # every n-th neuron is inhibitory (0: none)
    inputs: list = field(default_factory=list)
    noise_p: int = 0            # spontaneous input probability per tick, in 1/65536
    noise_amp: int = 0


def default_layers(h1: int = 2048, h2: int = 2048, motor: int = 256, n_rays: int = 64):
    rays = 4 * n_rays
    return [
        Layer("rays", rays, "input"),          # ray-major: ray r has channels R,G,B,near at 4r..4r+3
        Layer("context", 64, "input"),         # 24 word neurons (3 shapes x 8), 40 hunger neurons
        Layer("h1", h1, inh_every=5, noise_p=600, noise_amp=24, inputs=[
            Projection("rays", 128, 60), Projection("context", 32), Projection("h1", 48, 30),
            Projection("h2", 48, 30)]),
        Layer("h2", h2, inh_every=5, noise_p=600, noise_amp=24, inputs=[
            Projection("h1", 160, 60), Projection("context", 32), Projection("h2", 64, 30)]),
        Layer("motor", motor, inh_every=5, noise_p=2500, noise_amp=40, inputs=[
            Projection("h2", 128), Projection("h1", 32), Projection("rays", 96)]),
    ]


@dataclass
class BrainConfig:
    layers: list = field(default_factory=default_layers)
    syn: int = 256               # synapses per LIF neuron, multiple of 64
    shared: bool = True          # one weight set for all agents (True) or one per agent
    ticks_per_step: int = 10
    leak_shift: int = 3          # v -= v >> leak_shift every tick
    refractory: int = 2
    vmin: int = -64
    thr_init: int = 150
    thr_min: int = 8
    thr_max: int = 4000
    target_rate: int = 30        # target firing, spikes per 1024 ticks (~3%)
    homeo_h: int = 1024 * 2      # homeostasis step: larger is slower
    homeo_mul_shift: int = 4     # each step moves the threshold by 1 + thr/16 (multiplicative)
    inh_gain: int = 3
    w_init_lo: int = 0
    w_init_hi: int = 7
    trace_inc: int = 32
    trace_shift: int = 3
    ltd_mode: str = "rate"       # LTD on each pre spike: "rate" = the LTP expected at the target
                                 # rate, so tag ~ pre x (post - mean post); "trace" = post trace
    ltd_num: int = 3             # "trace" mode: LTD = post trace * ltd_num >> ltd_shift
    ltd_shift: int = 2
    tag_decay_shift: int = 1     # per world step (1: tags halve every step)
    lr_num: int = 1              # dw = lr_num * dopamine * tag >> lr_shift (stochastic rounding)
    lr_shift: int = 10           # per agent; a shared brain adds ceil(log2(agents)) so it averages
    soft_bounds: bool = True     # potentiation scales with (15 - w), depression with w (then >> 3)
    balance: bool = True         # weight changes within each 64-synapse chunk sum to ~0
    forward_bias: int = 1500     # extra noise for the forward population (innate wandering)
    seed: int = 1

    @property
    def chunks(self):
        return self.syn // 64

    @property
    def ltd_const(self) -> int:
        """LTD per pre spike in "rate" mode: the pre trace summed over time (trace_inc << trace_shift)
        times the target post rate (target_rate / 1024), rounded."""
        return ((self.trace_inc << self.trace_shift) * self.target_rate + 512) >> 10

    def effective_lr_shift(self, n_agents: int) -> int:
        return self.lr_shift + (max(0, (n_agents - 1).bit_length()) if self.shared else 0)


class Topology:
    def __init__(self, cfg: BrainConfig):
        self.cfg = cfg
        assert cfg.syn % 64 == 0
        layers = cfg.layers
        inputs = [l for l in layers if l.kind == "input"]
        lifs = [l for l in layers if l.kind == "lif"]
        assert [l.kind for l in layers] == ["input"] * len(inputs) + ["lif"] * len(lifs), "inputs first"
        self.layers = layers
        self.start, start = {}, 0
        for l in layers:
            self.start[l.name] = start
            start += l.size
        self.by_name = {l.name: l for l in layers}
        self.n_all = start
        self.n_in = sum(l.size for l in inputs)
        self.n_lif = self.n_all - self.n_in
        self.words = (self.n_all + 63) // 64
        self.lif_layers = lifs

        # segment tables (per LIF layer: synapse ranges and their source rule)
        seg_base, k1, sstart, ssize, srad = [], [], [], [], []
        for l in lifs:
            assert sum(p.n_syn for p in l.inputs) == cfg.syn, f"{l.name}: inputs must sum to {cfg.syn}"
            seg_base.append(len(k1))
            k = 0
            for p in l.inputs:
                src = self.by_name[p.src]
                k += p.n_syn
                k1.append(k)
                sstart.append(self.start[p.src])
                ssize.append(src.size)
                srad.append(-1 if p.radius_permille < 0 else max(1, p.radius_permille * src.size // 1000))
        seg_base.append(len(k1))
        self.seg = dict(base=seg_base, k1=k1, src_start=sstart, src_size=ssize, rad=srad)

        inh = np.zeros(self.n_all, bool)
        for l in lifs:
            if l.inh_every:
                loc = np.arange(l.size)
                inh[self.start[l.name] + loc[loc % l.inh_every == l.inh_every - 1]] = True
        self.inh = inh
        self.inh_words = pack_bits(inh)

        noise_p = np.zeros(self.n_lif, np.int32)
        noise_amp = np.zeros(self.n_lif, np.int32)
        for l in lifs:
            s = self.start[l.name] - self.n_in
            noise_p[s:s + l.size] = l.noise_p
            noise_amp[s:s + l.size] = l.noise_amp
        if "motor" in self.by_name:
            s = self.start["motor"] - self.n_in
            fwd = self.motor_pops()[0]
            noise_p[s + fwd] += cfg.forward_bias
        self.noise_p, self.noise_amp = noise_p, noise_amp

    def motor_pops(self):
        """Local indices of the excitatory neurons of the 4 motor populations:
        forward, back, left, right."""
        m = self.by_name["motor"]
        loc = np.arange(m.size)
        exc = ~self.inh[self.start["motor"] + loc]
        pop = loc * 4 // m.size
        return [loc[(pop == p) & exc] for p in range(4)]

    def src_table(self) -> np.ndarray:
        """Source gid for every (LIF neuron j, synapse k): int64 (n_lif, syn).
        Same arithmetic as syn_src() in the CUDA kernel."""
        cfg, seg = self.cfg, self.seg
        S = cfg.syn
        out = np.zeros((self.n_lif, S), np.int64)
        k = np.arange(S)
        for li, l in enumerate(self.lif_layers):
            g0 = self.start[l.name]
            gid = g0 + np.arange(l.size)
            local = gid - g0
            h = hash32(np.uint32(cfg.seed) ^ hash32((gid[:, None] * S + k[None, :]).astype(np.uint32))).astype(np.int64)
            res = np.zeros((l.size, S), np.int64)
            for s in range(seg["base"][li], seg["base"][li + 1]):
                k0 = 0 if s == seg["base"][li] else seg["k1"][s - 1]
                ks = slice(k0, seg["k1"][s])
                ns, rad = seg["src_size"][s], seg["rad"][s]
                hh = h[:, ks]
                if rad < 0:
                    sl = hh % ns
                else:
                    pos = (local * ns) // l.size
                    off = hh % (2 * rad + 1) - rad
                    sl = (pos[:, None] + off) % ns
                res[:, ks] = seg["src_start"][s] + sl
            out[g0 - self.n_in:g0 - self.n_in + l.size] = res
        return out

    def init_state(self, n_agents: int):
        """Initial state as numpy arrays (identical for the reference and the GPU)."""
        cfg = self.cfg
        rng = np.random.RandomState(cfg.seed)
        B = 1 if cfg.shared else n_agents
        A, N, S = n_agents, self.n_lif, cfg.syn
        return {
            "w": rng.randint(cfg.w_init_lo, cfg.w_init_hi + 1, size=(B, N, S)).astype(np.int32),
            "v": np.zeros((A, N), np.int32),
            "refr": np.zeros((A, N), np.int32),
            "thr": np.full((A, N), cfg.thr_init, np.int32),
            "hacc": np.zeros((A, N), np.int32),
            "trace": np.zeros((A, self.n_all), np.int32),
            "acc": rng.randint(0, 256, size=(A, self.n_in)).astype(np.int32),  # sigma-delta phase
            "tag": np.zeros((A, N, S), np.int32),
            "spk": np.zeros((A, self.n_all), bool),
        }


def pack_bits(b: np.ndarray) -> np.ndarray:
    """bool (..., n) -> uint64 (..., ceil(n/64)), bit i of word w = element 64w+i."""
    n = b.shape[-1]
    words = (n + 63) // 64
    pad = np.zeros(b.shape[:-1] + (words * 64,), bool)
    pad[..., :n] = b
    by = np.packbits(pad.reshape(b.shape[:-1] + (words * 8, 8))[..., ::-1], axis=-1)
    return np.ascontiguousarray(by.reshape(b.shape[:-1] + (words * 8,))).view(np.uint64)


def unpack_bits(w: np.ndarray, n: int) -> np.ndarray:
    by = np.ascontiguousarray(w).view(np.uint8).reshape(w.shape[:-1] + (w.shape[-1] * 8, 1))
    bits = np.unpackbits(by, axis=-1)[..., ::-1]
    return bits.reshape(w.shape[:-1] + (w.shape[-1] * 64,))[..., :n].astype(bool)
