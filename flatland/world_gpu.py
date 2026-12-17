"""CUDA version of flatland.world.World: same rules, one thread per agent (or ray).

The Python-level per-op cost of CuPy is ~0.1 ms on this machine, so the world is
written as three raw kernels instead of array expressions. The numpy World is the
reference: tests check that ray casting matches it.
"""
from __future__ import annotations

import math

import cupy as cp
import numpy as np

from .world import (FOOD, POISON, BLOCK, KIND_COLORS, POLY_SCALE, SHAPE_OF_KIND,
                    WorldConfig)

_SRC = r"""
#define L        %(room)ff
#define K        %(K)d
#define NF       %(nf)d
#define NPOI     %(np)d
#define RS       %(rs)ff
#define RP       %(rp)ff
#define RA       %(ra)ff
#define NR       %(nr)d
#define HALF     %(half)ff
#define VIEW     %(view)ff
#define VMAX     %(vmax)ff
#define WMAX     %(wmax)ff
#define DRAIN    %(drain)ff
#define EFOOD    %(efood)ff
#define EPOIS    %(epois)ff
#define EBUMP    %(ebump)ff
#define SEED     %(seed)du
#define WRAP     %(wrap)d
#define TWO_PI   6.28318530717958647692f
#define INF      1e30f

__constant__ float COLOR[3][3] = {{0.f,1.f,0.f},{1.f,0.f,0.f},{0.2f,0.3f,1.f}};
__constant__ float WALLC[3] = {%(wr)ff, %(wg)ff, %(wb)ff};

__device__ __forceinline__ unsigned int h32(unsigned int x){
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
__device__ __forceinline__ float rnd(unsigned int* ctr, int a){
    unsigned int h = h32(SEED ^ h32((unsigned int)a ^ h32((*ctr)++)));
    return (h >> 8) * (1.0f / 16777216.0f);
}
// displacement to the nearest copy on a torus (unchanged with walls)
__device__ __forceinline__ float rel(float d){ return WRAP ? d - L * floorf(d / L + 0.5f) : d; }
__device__ __forceinline__ int kind_of(int k){ return k < NF ? 0 : (k < NF + NPOI ? 1 : 2); }

// polygon vertices (CCW); triangles repeat vertex 0 as vertex 3
__device__ void verts(const float* sp, const float* sa, int a, int k, float* vx, float* vy){
    float cx = sp[(a*K + k)*2], cy = sp[(a*K + k)*2 + 1], an = sa[a*K + k];
    int tri = kind_of(k) == 1;
    for(int i = 0; i < 4; i++){
        float off = tri ? (i == 3 ? 0.f : (float)i * (TWO_PI / 3.f)) : (0.78539816339744831f + i * 1.5707963267948966f);
        vx[i] = cx + cosf(an + off) * RP; vy[i] = cy + sinf(an + off) * RP;
    }
}

__device__ float dist_shape(const float* sp, const float* sa, int a, int k, float px, float py){
    float cx = sp[(a*K + k)*2], cy = sp[(a*K + k)*2 + 1];
    px = cx + rel(px - cx); py = cy + rel(py - cy);   // point next to this copy of the shape
    if(kind_of(k) == 0){
        float dx = px - cx, dy = py - cy;
        return sqrtf(dx*dx + dy*dy) - RS;
    }
    float vx[4], vy[4]; verts(sp, sa, a, k, vx, vy);
    float best = INF; int inside = 1;
    for(int i = 0; i < 4; i++){
        int j = (i + 1) & 3;
        float ex = vx[j] - vx[i], ey = vy[j] - vy[i], wx = px - vx[i], wy = py - vy[i];
        float ee = ex*ex + ey*ey;
        if(ee <= 1e-12f) continue;
        float t = fminf(fmaxf((wx*ex + wy*ey) / ee, 0.f), 1.f);
        float qx = wx - t*ex, qy = wy - t*ey;
        best = fminf(best, sqrtf(qx*qx + qy*qy));
        if(ex*wy - ey*wx < 0.f) inside = 0;
    }
    return inside ? -1.f : best;
}

__device__ float min_dist_shapes(const float* sp, const float* sa, int a, float px, float py, int skip){
    float m = INF;
    for(int k = 0; k < K; k++) if(k != skip) m = fminf(m, dist_shape(sp, sa, a, k, px, py));
    return m;
}

__device__ void place_shape(float* sp, float* sa, const float* pos, unsigned int* ctr, int a, int k){
    float lo = WRAP ? 0.f : RS * 1.5f, span = WRAP ? L : L - 3.f * RS;
    float x = 0, y = 0;
    for(int t = 0; t < 60; t++){
        x = lo + rnd(ctr, a) * span; y = lo + rnd(ctr, a) * span;
        float dx = rel(x - pos[a*2]), dy = rel(y - pos[a*2+1]);
        if(sqrtf(dx*dx + dy*dy) <= 1.2f) continue;
        int ok = 1;
        for(int q = 0; q < K; q++){
            if(q == k || sp[(a*K+q)*2] < 0.f) continue;
            float ex = rel(x - sp[(a*K+q)*2]), ey = rel(y - sp[(a*K+q)*2+1]);
            if(sqrtf(ex*ex + ey*ey) <= 2.8f * RS){ ok = 0; break; }
        }
        if(ok) break;
    }
    sp[(a*K+k)*2] = x; sp[(a*K+k)*2+1] = y;
    sa[a*K+k] = rnd(ctr, a) * TWO_PI;
}

__device__ void place_agent(const float* sp, const float* sa, float* pos, float* hd, unsigned int* ctr, int a){
    float x = 0, y = 0;
    for(int t = 0; t < 100; t++){
        float lo = WRAP ? 0.f : 0.6f, span = WRAP ? L : L - 1.2f;
        x = lo + rnd(ctr, a) * span; y = lo + rnd(ctr, a) * span;
        if(min_dist_shapes(sp, sa, a, x, y, -1) > RA + 0.3f) break;
    }
    pos[a*2] = x; pos[a*2+1] = y; hd[a] = rnd(ctr, a) * TWO_PI;
}

extern "C" __global__ void k_init(float* pos, float* hd, float* sp, float* sa, unsigned int* rng, int n){
    int a = blockIdx.x * blockDim.x + threadIdx.x; if(a >= n) return;
    unsigned int ctr = rng[a];
    pos[a*2] = L * 0.5f; pos[a*2+1] = L * 0.5f;
    for(int k = 0; k < K; k++){ sp[(a*K+k)*2] = -100.f; sp[(a*K+k)*2+1] = -100.f; }
    for(int k = 0; k < K; k++) place_shape(sp, sa, pos, &ctr, a, k);
    place_agent(sp, sa, pos, hd, &ctr, a);
    rng[a] = ctr;
}

// one thread per (agent, ray)
extern "C" __global__ void k_observe(const float* pos, const float* hd, const float* sp, const float* sa,
                                     const float* energy, float* dist, int* hit, float* retina,
                                     int* word, float* hunger, int n){
    int r = threadIdx.x, a = blockIdx.x;
    if(r >= NR || a >= n) return;
    float ang = hd[a] + (NR > 1 ? HALF - r * (2.f * HALF / (NR - 1)) : 0.f);
    float dx = cosf(ang), dy = sinf(ang), ox = pos[a*2], oy = pos[a*2+1];
    float tx = dx > 1e-9f ? (L - ox) / dx : (dx < -1e-9f ? -ox / dx : INF);
    float ty = dy > 1e-9f ? (L - oy) / dy : (dy < -1e-9f ? -oy / dy : INF);
    float best = INF; int bk = -1;
    // every copy of every shape, ordered (image, shape) like the numpy reference
    for(int im = 0; im < (WRAP ? 9 : 1); im++){
    float sx = WRAP ? (im / 3 - 1) * L : 0.f, sy = WRAP ? (im %% 3 - 1) * L : 0.f;
    for(int k = 0; k < K; k++){
        float t = INF;
        if(kind_of(k) == 0){
            float fx = ox - sp[(a*K+k)*2] - sx, fy = oy - sp[(a*K+k)*2+1] - sy;
            float b = dx*fx + dy*fy, cc = fx*fx + fy*fy - RS*RS, disc = b*b - cc;
            if(disc >= 0.f){ float tc = -b - sqrtf(disc); if(tc > 0.f) t = tc; }
        } else {
            float vx[4], vy[4]; verts(sp, sa, a, k, vx, vy);
            for(int i = 0; i < 4; i++){ vx[i] += sx; vy[i] += sy; }
            for(int i = 0; i < 4; i++){
                int j = (i + 1) & 3;
                float ex = vx[j] - vx[i], ey = vy[j] - vy[i], wx = vx[i] - ox, wy = vy[i] - oy;
                float den = dx*ey - dy*ex;
                if(fabsf(den) <= 1e-9f) continue;
                float tp = (wx*ey - wy*ex) / den, u = (wx*dy - wy*dx) / den;
                if(tp > 0.f && u >= 0.f && u <= 1.f) t = fminf(t, tp);
            }
        }
        if(t < best){ best = t; bk = k; }
    }
    }
    float tw = WRAP ? VIEW : fminf(tx, ty);
    int h; float d;
    if(tw <= best){ h = -1; d = tw; } else { h = bk; d = best; }
    int idx = a*NR + r;
    dist[idx] = d; hit[idx] = h;
    float* o = retina + idx*4;
    if(h < 0){ o[0] = WRAP ? 0.f : WALLC[0]; o[1] = WRAP ? 0.f : WALLC[1]; o[2] = WRAP ? 0.f : WALLC[2]; }
    else { int kd = kind_of(h); o[0] = COLOR[kd][0]; o[1] = COLOR[kd][1]; o[2] = COLOR[kd][2]; }
    o[3] = fminf(fmaxf(1.f - d / VIEW, 0.f), 1.f);
    if(r == NR / 2) word[a] = h < 0 ? -1 : kind_of(h);   // shape type == kind index
    if(r == 0) hunger[a] = fminf(fmaxf(1.f - energy[a], 0.f), 1.f);
}

// one thread per agent
extern "C" __global__ void k_step(float* pos, float* hd, float* sp, float* sa, float* energy,
                                  unsigned int* rng, const float* fwd_in, const float* turn_in,
                                  float* delta, int* bumped, int* nfood, int* npois, int* died,
                                  long long* totals, int n){
    int a = blockIdx.x * blockDim.x + threadIdx.x; if(a >= n) return;
    unsigned int ctr = rng[a];
    float fwd = fminf(fmaxf(fwd_in[a], -1.f), 1.f), turn = fminf(fmaxf(turn_in[a], -1.f), 1.f);
    float h = fmodf(hd[a] + turn * WMAX, TWO_PI); if(h < 0.f) h += TWO_PI;
    hd[a] = h;
    float nx = pos[a*2] + fwd * VMAX * cosf(h), ny = pos[a*2+1] + fwd * VMAX * sinf(h);
    int blocked = 0;
    if(WRAP){ nx -= L * floorf(nx / L); ny -= L * floorf(ny / L); if(nx >= L) nx = 0.f; if(ny >= L) ny = 0.f; }
    else blocked = nx < RA || ny < RA || nx > L - RA || ny > L - RA;
    unsigned int contact = 0;
    for(int k = 0; k < K; k++){
        if(dist_shape(sp, sa, a, k, nx, ny) < RA){
            if(kind_of(k) == 2) blocked = 1; else contact |= 1u << k;
        }
    }
    int f = 0, p = 0;
    if(!blocked){
        pos[a*2] = nx; pos[a*2+1] = ny;
        for(int k = 0; k < K; k++) if(contact >> k & 1){
            if(kind_of(k) == 0) f++; else p++;
            sp[(a*K+k)*2] = -100.f; sp[(a*K+k)*2+1] = -100.f;
        }
        for(int k = 0; k < K; k++) if(contact >> k & 1) place_shape(sp, sa, pos, &ctr, a, k);
    }
    float before = energy[a];
    float e = before + f * EFOOD - p * EPOIS - blocked * EBUMP - DRAIN;
    e = fminf(e, 1.f);
    delta[a] = e - before;
    int d = e <= 0.f;
    if(d){ e = 1.f; place_agent(sp, sa, pos, hd, &ctr, a); }
    energy[a] = e;
    bumped[a] = blocked; nfood[a] = f; npois[a] = p; died[a] = d;
    totals[a*4+0] += blocked; totals[a*4+1] += f; totals[a*4+2] += p; totals[a*4+3] += d;
    rng[a] = ctr;
}
"""


class WorldGPU:
    """Same interface as flatland.world.World (observe, step, snapshot, totals)."""

    def __init__(self, n: int, cfg: WorldConfig | None = None):
        self.cfg = cfg = cfg or WorldConfig()
        self.n = n
        self.xp = cp
        kinds = [FOOD] * cfg.n_food + [POISON] * cfg.n_poison + [BLOCK] * cfg.n_block
        self.K = len(kinds)
        self.kind = cp.asarray(np.array(kinds, np.int32))
        self.shape_type = cp.asarray(np.array([SHAPE_OF_KIND[k] for k in kinds], np.int32))
        src = _SRC % dict(
            room=cfg.room, K=self.K, nf=cfg.n_food, np=cfg.n_poison, rs=cfg.shape_radius,
            rp=cfg.shape_radius * POLY_SCALE, ra=cfg.agent_radius, nr=cfg.n_rays,
            half=cfg.fov_deg * math.pi / 360.0, view=cfg.view_dist, vmax=cfg.max_speed,
            wmax=cfg.max_turn, drain=cfg.energy_drain, efood=cfg.food_energy,
            epois=cfg.poison_energy, ebump=cfg.bump_energy, seed=cfg.seed & 0xFFFFFFFF,
            wrap=int(cfg.wrap), wr=float(cfg.wall_color[0]), wg=float(cfg.wall_color[1]), wb=float(cfg.wall_color[2]))
        mod = cp.RawModule(code=src)
        self._k_init, self._k_obs, self._k_step = (mod.get_function(k) for k in ("k_init", "k_observe", "k_step"))
        f32 = cp.float32
        self.pos = cp.zeros((n, 2), f32)
        self.heading = cp.zeros(n, f32)
        self.energy = cp.ones(n, f32)
        self.shape_pos = cp.zeros((n, self.K, 2), f32)
        self.shape_ang = cp.zeros((n, self.K), f32)
        self.rng = cp.zeros(n, cp.uint32)
        self._tot = cp.zeros((n, 4), cp.int64)
        self._obs = {"dist": cp.zeros((n, cfg.n_rays), f32), "hit": cp.zeros((n, cfg.n_rays), cp.int32),
                     "retina": cp.zeros((n, cfg.n_rays, 4), f32), "word": cp.zeros(n, cp.int32),
                     "hunger": cp.zeros(n, f32)}
        self._info = {"delta": cp.zeros(n, f32), "bumped": cp.zeros(n, cp.int32), "food": cp.zeros(n, cp.int32),
                      "poison": cp.zeros(n, cp.int32), "died": cp.zeros(n, cp.int32)}
        self._grid = ((n + 127) // 128,)
        self._k_init(self._grid, (128,), (self.pos, self.heading, self.shape_pos, self.shape_ang, self.rng, np.int32(n)))

    @property
    def totals(self):
        t = self._tot
        return {"bumps": t[:, 0], "food": t[:, 1], "poison": t[:, 2], "deaths": t[:, 3]}

    def observe(self):
        o = self._obs
        nr = self.cfg.n_rays
        self._k_obs((self.n,), (max(32, (nr + 31) // 32 * 32),),
                    (self.pos, self.heading, self.shape_pos, self.shape_ang, self.energy,
                     o["dist"], o["hit"], o["retina"], o["word"], o["hunger"], np.int32(self.n)))
        return o

    def step(self, fwd, turn):
        i = self._info
        fwd = cp.ascontiguousarray(fwd, dtype=cp.float32)
        turn = cp.ascontiguousarray(turn, dtype=cp.float32)
        self._k_step(self._grid, (128,),
                     (self.pos, self.heading, self.shape_pos, self.shape_ang, self.energy, self.rng,
                      fwd, turn, i["delta"], i["bumped"], i["food"], i["poison"], i["died"],
                      self._tot, np.int32(self.n)))
        return i

    def vertices(self, i: int) -> np.ndarray:
        """Polygon vertices of room i, (K,4,2), computed like the kernel does."""
        R = self.cfg.shape_radius * POLY_SCALE
        sp, sa = self.shape_pos[i].get(), self.shape_ang[i].get()
        tp = self.shape_type.get()
        out = np.zeros((self.K, 4, 2), np.float32)
        for k in range(self.K):
            for q in range(4):
                off = ((0.0 if q == 3 else q * 2 * math.pi / 3) if tp[k] == 1
                       else math.pi / 4 + q * math.pi / 2)
                out[k, q] = sp[k] + R * np.array([math.cos(sa[k] + off), math.sin(sa[k] + off)])
        return out

    def snapshot(self, i: int):
        v = self.vertices(i)
        pos, hd, en = self.pos[i].get(), float(self.heading[i]), float(self.energy[i])
        kinds, types, sp = self.kind.get(), self.shape_type.get(), self.shape_pos[i].get()
        return {
            "room": self.cfg.room, "wrap": self.cfg.wrap, "wall_color": list(self.cfg.wall_color),
            "agent": {"x": float(pos[0]), "y": float(pos[1]), "heading": hd, "energy": en,
                      "radius": self.cfg.agent_radius},
            "shapes": [{"kind": int(kinds[k]), "type": int(types[k]), "x": float(sp[k, 0]), "y": float(sp[k, 1]),
                        "r": self.cfg.shape_radius, "verts": v[k].tolist()} for k in range(self.K)],
        }
