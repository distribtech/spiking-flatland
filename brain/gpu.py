"""CUDA brain: bit-packed spikes, 4-bit weights stored as bit planes, synapse
sources generated from a hash on the fly. Matches brain.ref.RefBrain bit for bit.

Layout
    spikes   uint64 [A, W]           bit i of word w = neuron 64w+i
    weights  uint64 [B, C, 4, N]     bit plane q of chunk c (64 synapses) of LIF neuron j
    tags     int16  [A, S, N]        eligibility, coalesced across neurons
Input to neuron j = sum_q 2^q * (popc(G & ~M & P_q) - inh_gain * popc(G & M & P_q)),
where G = the 64 gathered presynaptic spike bits of a chunk and M = which of those
sources are inhibitory.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from .ref import NOISE_SALT, SR_SALT, TAG_MAX
from .topology import BrainConfig, Topology, pack_bits, unpack_bits

_SRC = r"""
#define NI %(NI)d
#define NALL %(NALL)d
#define NN %(NN)d
#define S %(S)d
#define C %(C)d
#define W %(W)d
#define A %(A)d
#define B %(B)d
#define NLL %(NLL)d
#define CONN_SEED %(conn_seed)du
#define NOISE_SEED %(noise_seed)du
#define SR_SEED %(sr_seed)du
#define LEAK_SHIFT %(leak_shift)d
#define REFR %(refractory)d
#define VMIN %(vmin)d
#define THR_MIN %(thr_min)d
#define THR_MAX %(thr_max)d
#define TARGET %(target_rate)d
#define HOMEO_H %(homeo_h)d
#define HOMEO_MUL %(homeo_mul_shift)d
#define INH_GAIN %(inh_gain)d
#define TRACE_INC %(trace_inc)d
#define TRACE_SHIFT %(trace_shift)d
#define LTD_NUM %(ltd_num)d
#define LTD_SHIFT %(ltd_shift)d
#define LTD_RATE %(ltd_rate)d
#define LTD_CONST %(ltd_const)d
#define LR_NUM %(lr_num)d
#define LR_SHIFT %(lr_shift)d
#define BALANCE %(balance)d
#define SOFT_BOUNDS %(soft_bounds)d
#define TAG_MAX %(tag_max)d
#define MOTOR_START %(motor_start)d
#define NMOTOR %(n_motor)d

typedef unsigned long long u64;

__constant__ int LAYER_START[NLL] = {%(layer_start)s};
__constant__ int LAYER_SIZE[NLL] = {%(layer_size)s};
__constant__ int SEG_BASE[NLL + 1] = {%(seg_base)s};
__constant__ int SEG_K1[%(nseg)d] = {%(seg_k1)s};
__constant__ int SEG_SRC_START[%(nseg)d] = {%(seg_src_start)s};
__constant__ int SEG_SRC_SIZE[%(nseg)d] = {%(seg_src_size)s};
__constant__ int SEG_RAD[%(nseg)d] = {%(seg_rad)s};

__device__ __forceinline__ unsigned int h32(unsigned int x){
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
__device__ __forceinline__ int layer_of(int gid){
    int L = 0; while(L + 1 < NLL && gid >= LAYER_START[L + 1]) L++; return L;
}
__device__ __forceinline__ int syn_src(int L, int local, int gid, int k){
    int s = SEG_BASE[L]; while(k >= SEG_K1[s]) s++;
    unsigned int h = h32(CONN_SEED ^ h32((unsigned int)(gid * S + k)));
    int ns = SEG_SRC_SIZE[s], rad = SEG_RAD[s], sl;
    if(rad < 0) sl = (int)(h %% (unsigned int)ns);
    else {
        int pos = (int)(((long long)local * ns) / LAYER_SIZE[L]);
        int off = (int)(h %% (unsigned int)(2 * rad + 1)) - rad;
        sl = ((pos + off) %% ns + ns) %% ns;
    }
    return SEG_SRC_START[s] + sl;
}
__device__ __forceinline__ int getbit(const u64* v, int i){ return (int)((v[i >> 6] >> (i & 63)) & 1ull); }

extern "C" __global__ void k_input(const int* vals, int* acc, u64* spk_next){
    int i = blockIdx.x * blockDim.x + threadIdx.x, a = blockIdx.y;
    if(i >= NI) return;
    int idx = a * NI + i, x = acc[idx] + vals[idx];
    if(x >= 256){ x -= 256; atomicOr(&spk_next[a * W + (i >> 6)], 1ull << (i & 63)); }
    acc[idx] = x;
}

extern "C" __global__ void k_tick(const u64* spk_prev, u64* spk_next, const u64* inh, const u64* wp,
                                  const int* trace, int* v, int* refr, int* thr, int* hacc, short* tag,
                                  const int* noise_p, const int* noise_amp, unsigned int tick, int replay){
    __shared__ u64 sp[W];
    __shared__ u64 si[W];
    int a = blockIdx.y;
    for(int t = threadIdx.x; t < W; t += blockDim.x){ sp[t] = spk_prev[a * W + t]; si[t] = inh[t]; }
    __syncthreads();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if(j >= NN) return;
    int gid = NI + j, L = layer_of(gid), local = gid - LAYER_START[L], b = a %% B;

    u64 G[C], M[C];
    int I = 0;
    #pragma unroll
    for(int c = 0; c < C; c++){
        u64 g = 0, m = 0;
        for(int q = 0; q < 64; q++){
            int src = syn_src(L, local, gid, c * 64 + q);
            g |= (u64)getbit(sp, src) << q;
            m |= (u64)getbit(si, src) << q;
        }
        G[c] = g; M[c] = m;
        u64 e = g & ~m, hh = g & m;
        #pragma unroll
        for(int q = 0; q < 4; q++){
            u64 P = wp[((b * C + c) * 4 + q) * NN + j];
            I += (__popcll(e & P) - INH_GAIN * __popcll(hh & P)) << q;
        }
    }
    int spike;
    if(replay){
        spike = getbit(spk_next + a * W, gid);
    } else {
        unsigned int h = h32(NOISE_SEED ^ h32(tick ^ h32((unsigned int)(a * NN + j))));
        if((int)(h & 0xFFFFu) < noise_p[j]) I += noise_amp[j];
        int idx = a * NN + j;
        int r = refr[idx], active = r == 0;
        r = r > 0 ? r - 1 : 0;
        int vv = v[idx];
        if(active){ int vn = vv - (vv >> LEAK_SHIFT) + I; vv = vn < VMIN ? VMIN : vn; }
        int th = thr[idx];
        spike = active && vv >= th;
        if(spike){ vv = 0; r = REFR; atomicOr(&spk_next[a * W + (gid >> 6)], 1ull << (gid & 63)); }
        v[idx] = vv; refr[idx] = r;
        int ha = hacc[idx] + (spike ? 1024 : 0) - TARGET;
        if(ha >= HOMEO_H){ th += 1 + (th >> HOMEO_MUL); ha -= HOMEO_H; }
        else if(ha <= -HOMEO_H){ th -= 1 + (th >> HOMEO_MUL); ha += HOMEO_H; }
        th = th < THR_MIN ? THR_MIN : (th > THR_MAX ? THR_MAX : th);
        thr[idx] = th; hacc[idx] = ha;
    }

    // STDP tags: LTP on a post spike (pre trace), LTD on a pre spike (post trace)
    int ltd = LTD_RATE ? LTD_CONST : (trace[a * NALL + gid] * LTD_NUM) >> LTD_SHIFT;
    short* tg = tag + (long long)a * S * NN + j;
    if(spike){
        for(int k = 0; k < S; k++){
            int c = k >> 6, q = k & 63;
            if((M[c] >> q) & 1ull) continue;
            int d = trace[a * NALL + syn_src(L, local, gid, k)];
            if((G[c] >> q) & 1ull) d -= ltd;
            if(d == 0) continue;
            int t = tg[(long long)k * NN] + d;
            tg[(long long)k * NN] = (short)(t > TAG_MAX ? TAG_MAX : (t < -TAG_MAX ? -TAG_MAX : t));
        }
    } else if(ltd > 0){
        #pragma unroll
        for(int c = 0; c < C; c++){
            u64 e = G[c] & ~M[c];
            while(e){
                int q = __ffsll((long long)e) - 1; e &= e - 1;
                int k = c * 64 + q;
                int t = tg[(long long)k * NN] - ltd;
                tg[(long long)k * NN] = (short)(t < -TAG_MAX ? -TAG_MAX : t);
            }
        }
    }
}

extern "C" __global__ void k_trace(const u64* spk_next, int* trace, int* counts, u64* rec, int rec_agent){
    int g = blockIdx.x * blockDim.x + threadIdx.x, a = blockIdx.y;
    if(g < W && a == rec_agent) rec[g] = spk_next[a * W + g];
    if(g >= NALL) return;
    int s = getbit(spk_next + a * W, g), idx = a * NALL + g, x = trace[idx];
    trace[idx] = x - (x >> TRACE_SHIFT) + s * TRACE_INC;
    counts[idx] += s;
}

// one thread per (LIF neuron j, chunk c, brain b)
extern "C" __global__ void k_learn(u64* wp, const short* tag, const int* dop, unsigned int step){
    int j = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, b = blockIdx.z;
    if(j >= NN) return;
    int gid = NI + j, L = layer_of(gid), local = gid - LAYER_START[L];
    u64 P[4], Q[4] = {0, 0, 0, 0};
    for(int q = 0; q < 4; q++) P[q] = wp[((b * C + c) * 4 + q) * NN + j];
    // pass 1: dopamine-weighted tag sums of the chunk's plastic synapses
    long long nums[64];
    u64 plastic = 0;
    long long total = 0;
    int np = 0;
    for(int bit = 0; bit < 64; bit++){
        int k = c * 64 + bit;
        long long num = 0;
        if(!getbit(INH, syn_src(L, local, gid, k))){
            plastic |= 1ull << bit; np++;
            for(int a = b; a < A; a += B){
                int d = dop[a];
                if(d) num += (long long)d * tag[((long long)a * S + k) * NN + j];
            }
            num *= LR_NUM;
            total += num;
        }
        nums[bit] = num;
    }
    // heterosynaptic balance: changes within a chunk (a "dendritic branch") sum to ~0
    long long mean = 0;
    if(BALANCE && np > 0){ mean = total / np; if(total %% np != 0 && total < 0) mean--; }
    for(int bit = 0; bit < 64; bit++){
        int w = 0;
        for(int q = 0; q < 4; q++) w |= (int)((P[q] >> bit) & 1ull) << q;
        if((plastic >> bit) & 1ull){
            int k = c * 64 + bit;
            long long num = nums[bit] - mean;
            if(SOFT_BOUNDS) num = (num * (num > 0 ? 15 - w : w)) >> 3;
            if(num != 0){
                long long dl = num >> LR_SHIFT;
                long long rem = num - (dl << LR_SHIFT);
                unsigned int idx = (unsigned int)((b * S + k) * NN + j);
                unsigned int h = h32(SR_SEED ^ h32(step ^ h32(idx)));
                if((long long)(h & ((1u << LR_SHIFT) - 1u)) < rem) dl++;
                long long nw = w + dl;
                w = (int)(nw < 0 ? 0 : (nw > 15 ? 15 : nw));
            }
        }
        for(int q = 0; q < 4; q++) Q[q] |= (u64)((w >> q) & 1) << bit;
    }
    for(int q = 0; q < 4; q++) wp[((b * C + c) * 4 + q) * NN + j] = Q[q];
}
"""


def _ints(xs):
    return ", ".join(str(int(x)) for x in xs)


class GPUBrain:
    def __init__(self, cfg: BrainConfig, n_agents: int, topo: Topology | None = None):
        self.cfg = cfg
        self.topo = topo = topo or Topology(cfg)
        self.A = A = n_agents
        self.B = B = 1 if cfg.shared else n_agents
        self.lr_shift = cfg.effective_lr_shift(A)
        assert self.lr_shift < 32
        N, S, C, Wd = topo.n_lif, cfg.syn, cfg.chunks, topo.words
        lifs = topo.lif_layers
        seg = topo.seg
        params = dict(
            NI=topo.n_in, NALL=topo.n_all, NN=N, S=S, C=C, W=Wd, A=A, B=B, NLL=len(lifs),
            conn_seed=cfg.seed & 0xFFFFFFFF, noise_seed=(cfg.seed ^ NOISE_SALT) & 0xFFFFFFFF,
            sr_seed=(cfg.seed ^ SR_SALT) & 0xFFFFFFFF, tag_max=TAG_MAX,
            motor_start=topo.start["motor"], n_motor=topo.by_name["motor"].size,
            layer_start=_ints(topo.start[l.name] for l in lifs), layer_size=_ints(l.size for l in lifs),
            seg_base=_ints(seg["base"]), nseg=len(seg["k1"]), seg_k1=_ints(seg["k1"]),
            seg_src_start=_ints(seg["src_start"]), seg_src_size=_ints(seg["src_size"]),
            seg_rad=_ints(seg["rad"]), inh_name="INH")
        for k in ("leak_shift", "refractory", "vmin", "thr_min", "thr_max", "target_rate", "homeo_h", "homeo_mul_shift",
                  "inh_gain", "trace_inc", "trace_shift", "ltd_num", "ltd_shift", "lr_num"):
            params[k] = getattr(cfg, k)
        params["lr_shift"] = self.lr_shift
        params["balance"] = int(cfg.balance)
        params["soft_bounds"] = int(cfg.soft_bounds)
        assert cfg.ltd_mode in ("rate", "trace")
        params["ltd_rate"] = int(cfg.ltd_mode == "rate")
        params["ltd_const"] = cfg.ltd_const
        src = _SRC % params
        # k_learn reads the inhibitory mask from constant memory (no shared memory there)
        src = src.replace("typedef unsigned long long u64;",
                          "typedef unsigned long long u64;\n__constant__ u64 INH[W] = {%s};"
                          % ", ".join(f"{int(x)}ull" for x in topo.inh_words))
        self.module = cp.RawModule(code=src, options=("-std=c++14",))
        self.k_input, self.k_tick, self.k_trace, self.k_learn = (
            self.module.get_function(n) for n in ("k_input", "k_tick", "k_trace", "k_learn"))

        st = topo.init_state(A)
        self.load_state(st)
        self.inh = cp.asarray(topo.inh_words)
        self.noise_p = cp.asarray(topo.noise_p)
        self.noise_amp = cp.asarray(topo.noise_amp)
        self.n_motor = topo.by_name["motor"].size
        self.counts = cp.zeros((A, topo.n_all), cp.int32)   # spikes per neuron in the last step
        self.rec = cp.zeros((cfg.ticks_per_step, Wd), cp.uint64)
        self.tick_count = 0
        self.step_count = 0

    # ---------------------------------------------------------------- state io
    def set_weights(self, weights):
        topo, cfg = self.topo, self.cfg
        B, N, C = self.B, topo.n_lif, cfg.chunks
        w = weights.reshape(B, N, C, 64)
        planes = np.stack([pack_bits(((w >> q) & 1).astype(bool))[..., 0] for q in range(4)], axis=2)  # (B,N,4,C)
        self.wp = cp.asarray(np.ascontiguousarray(planes.transpose(0, 3, 2, 1)))                       # (B,C,4,N)

    def load_state(self, st: dict):
        self.set_weights(st["w"])
        for k in ("v", "refr", "thr", "hacc", "trace", "acc"):
            setattr(self, k, cp.asarray(st[k].astype(np.int32)))
        self.tag = cp.asarray(np.ascontiguousarray(st["tag"].transpose(0, 2, 1)).astype(np.int16))   # (A,S,N)
        self.spk = cp.asarray(pack_bits(st["spk"]))
        self.spk_next = cp.zeros_like(self.spk)

    def weights(self) -> np.ndarray:
        """Unpacked weights (B, N, S) int32."""
        p = self.wp.get().transpose(0, 3, 2, 1)                     # (B,N,4,C)
        B, N, _, C = p.shape
        bits = unpack_bits(p.reshape(B, N, 4, C, 1), 64)           # (B,N,4,C,64)
        w = sum(bits[:, :, q].astype(np.int32) << q for q in range(4))
        return w.reshape(B, N, C * 64)

    def state(self) -> dict:
        return {"w": self.weights(), "v": self.v.get(), "refr": self.refr.get(), "thr": self.thr.get(),
                "hacc": self.hacc.get(), "trace": self.trace.get(), "acc": self.acc.get(),
                "tag": self.tag.get().transpose(0, 2, 1).astype(np.int32),
                "spk": unpack_bits(self.spk.get(), self.topo.n_all)}

    # ---------------------------------------------------------------- dynamics
    def tick(self, inputs):
        topo = self.topo
        A = self.A
        self.spk_next.fill(0)
        self.k_input(((topo.n_in + 127) // 128, A), (128,), (inputs, self.acc, self.spk_next))
        self.k_tick(((topo.n_lif + 127) // 128, A), (128,),
                    (self.spk, self.spk_next, self.inh, self.wp, self.trace, self.v, self.refr, self.thr,
                     self.hacc, self.tag, self.noise_p, self.noise_amp, np.uint32(self.tick_count & 0xFFFFFFFF), np.int32(0)))
        self.spk, self.spk_next = self.spk_next, self.spk
        self.tick_count += 1

    def run_step(self, inputs, record: int | None = None):
        """inputs: int32 (A, n_in) on the GPU. Returns motor counts (A, n_motor) on the GPU,
        and the recorded spike words (T, W) of agent `record` if given."""
        topo = self.topo
        inputs = cp.ascontiguousarray(inputs, dtype=cp.int32)
        self.counts.fill(0)
        rec_agent = -1 if record is None else int(record)
        for t in range(self.cfg.ticks_per_step):
            self.tick(inputs)
            self.k_trace(((max(topo.n_all, topo.words) + 255) // 256, self.A), (256,),
                         (self.spk, self.trace, self.counts, self.rec[t], np.int32(rec_agent)))
        m0 = topo.start["motor"]
        return self.counts[:, m0:m0 + self.n_motor], (self.rec if record is not None else None)

    def learn(self, dopamine):
        self._apply_weights(dopamine, self.tag)
        self.tag -= self.tag >> self.cfg.tag_decay_shift

    def replay(self, frames, dopamine):
        """Clamp spikes to a compressed episode without touching the waking state."""
        if frames.ndim != 3 or not len(frames) or frames.shape[1:] != self.spk.shape or frames.dtype != cp.uint64:
            raise ValueError("expected a sequence of packed spike frames")
        if dopamine.shape != (self.A,):
            raise ValueError("expected one dopamine value per episode")
        frames = cp.ascontiguousarray(frames)
        trace = cp.zeros_like(self.trace)
        tag = cp.zeros_like(self.tag)
        prev = cp.zeros_like(self.spk)
        counts = cp.zeros_like(self.counts)
        for index, frame in enumerate(frames):
            if index and (len(frames) - index) % self.cfg.ticks_per_step == 0:
                tag -= tag >> self.cfg.tag_decay_shift
            self.k_tick(((self.topo.n_lif + 127) // 128, self.A), (128,),
                        (prev, frame, self.inh, self.wp, trace, self.v, self.refr, self.thr,
                         self.hacc, tag, self.noise_p, self.noise_amp, np.uint32(0), np.int32(1)))
            self.k_trace(((self.topo.n_all + 255) // 256, self.A), (256,),
                         (frame, trace, counts, self.rec[0], np.int32(-1)))
            prev = frame
        self._apply_weights(dopamine, tag)

    def _apply_weights(self, dopamine, tag):
        dop = cp.ascontiguousarray(dopamine, dtype=cp.int32)
        if bool(cp.any(dop != 0)):
            self.k_learn(((self.topo.n_lif + 127) // 128, self.cfg.chunks, self.B), (128,),
                         (self.wp, tag, dop, np.uint32(self.step_count & 0xFFFFFFFF)))
        self.step_count += 1
