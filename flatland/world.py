"""Flatland: a 2D room seen through a 1D retina of rays.

Vectorized over N independent rooms (one agent per room). Works with numpy or
cupy passed as `xp`, so the whole world can live on the GPU next to the brain.

Kinds of objects:
    FOOD   green circle    eating it adds energy, then it respawns elsewhere
    POISON red triangle    touching it removes energy, then it respawns
    BLOCK  blue square     solid obstacle
With wrap=True (default) the room is a torus: leave on the right, come back on the
left; leave at the top, come back at the bottom. There are no walls, and rays see
shapes across the edges. With wrap=False the room has solid walls painted like
blocks (blue), so blue on the retina means obstacle.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

FOOD, POISON, BLOCK = 0, 1, 2
CIRCLE, TRIANGLE, SQUARE = 0, 1, 2
SHAPE_OF_KIND = (CIRCLE, TRIANGLE, SQUARE)
SHAPE_NAMES = ("circle", "triangle", "square")
KIND_COLORS = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.3, 1.0]], dtype=np.float32)
POLY_SCALE = 1.15  # circumradius of triangles/squares relative to shape radius


@dataclass
class WorldConfig:
    room: float = 10.0
    n_food: int = 4
    n_poison: int = 3
    n_block: int = 3
    shape_radius: float = 0.5
    agent_radius: float = 0.25
    n_rays: int = 64
    fov_deg: float = 90.0
    view_dist: float = 6.0        # distance at which the "near" channel reaches 0
    max_speed: float = 0.12       # room units per step
    max_turn: float = 0.20        # radians per step
    energy_drain: float = 0.0008  # per step
    food_energy: float = 0.30
    poison_energy: float = 0.30
    bump_energy: float = 0.01     # pain of hitting a wall or block
    wall_color: tuple = (0.2, 0.3, 1.0)  # RGB on the retina; same blue as blocks
    wrap: bool = True             # torus world without walls; rays see nothing past view_dist
    seed: int = 0


class World:
    def __init__(self, n: int, cfg: WorldConfig | None = None, xp=np):
        self.cfg = cfg = cfg or WorldConfig()
        self.n = n
        self.xp = xp
        self.rng = xp.random.RandomState(cfg.seed)
        kinds = [FOOD] * cfg.n_food + [POISON] * cfg.n_poison + [BLOCK] * cfg.n_block
        self.K = len(kinds)
        self.kind = xp.asarray(np.array(kinds, dtype=np.int32))
        self.shape_type = xp.asarray(np.array([SHAPE_OF_KIND[k] for k in kinds], dtype=np.int32))
        self.is_circle = self.shape_type == CIRCLE
        self.color = xp.asarray(KIND_COLORS[np.array(kinds, dtype=np.int64)].reshape(-1, 3))
        half = cfg.fov_deg * math.pi / 360.0
        # ray 0 looks furthest left (counter-clockwise), the last ray furthest right
        self.ray_offsets = xp.asarray(np.linspace(half, -half, cfg.n_rays, dtype=np.float32))

        f32 = xp.float32
        self.pos = xp.zeros((n, 2), f32)
        self.heading = self.rng.uniform(0, 2 * math.pi, size=n).astype(f32)
        self.energy = xp.ones(n, f32)
        self.shape_pos = xp.full((n, self.K, 2), -100.0, f32)
        self.shape_ang = self.rng.uniform(0, 2 * math.pi, size=(n, self.K)).astype(f32)
        self.pos[:] = cfg.room / 2
        for k in range(self.K):  # place shapes one at a time so they never overlap
            mask = xp.zeros((n, self.K), bool)
            mask[:, k] = True
            self._place_shapes(mask)
        self._place_agents(xp.ones(n, bool))
        self.totals = {k: xp.zeros(n, xp.int64) for k in ("bumps", "food", "poison", "deaths")}

    # ------------------------------------------------------------------ geometry
    def _vertices(self):
        """Polygon vertices (n, K, 4, 2). Triangles repeat their first vertex."""
        xp = self.xp
        R = self.cfg.shape_radius * POLY_SCALE
        i = xp.arange(4, dtype=xp.float32)
        tri = xp.minimum(i, 2) * (2 * math.pi / 3)
        tri = xp.where(i == 3, 0.0, tri)
        sq = math.pi / 4 + i * (math.pi / 2)
        ang_off = xp.where((self.shape_type == TRIANGLE)[:, None], tri[None, :], sq[None, :])  # (K,4)
        ang = self.shape_ang[:, :, None] + ang_off[None]
        v = xp.stack([xp.cos(ang), xp.sin(ang)], axis=-1) * R
        return self.shape_pos[:, :, None, :] + v

    def _rel(self, d):
        """Displacement d wrapped to the nearest image on a torus (unchanged with walls)."""
        if not self.cfg.wrap:
            return d
        L = self.cfg.room
        return d - L * self.xp.floor(d / L + 0.5)

    def _images(self):
        """Offsets of the shape copies a ray can meet: 3x3 on a torus, one with walls."""
        L = self.cfg.room
        if not self.cfg.wrap:
            return self.xp.zeros((1, 2), self.xp.float32)
        return self.xp.asarray(np.array([[i * L, j * L] for i in (-1, 0, 1) for j in (-1, 0, 1)], np.float32))

    def _dist_to_shapes(self, p):
        """Signed-ish distance from points p (n,2) to the boundary of every shape (n,K)."""
        xp = self.xp
        r = self.cfg.shape_radius
        rel = self._rel(p[:, None, :] - self.shape_pos)          # (n,K,2) to the nearest copy
        d_circle = xp.linalg.norm(rel, axis=-1) - r
        v = self._vertices()
        a, b = v, xp.roll(v, -1, axis=2)
        e = b - a
        w = (self.shape_pos + rel)[:, :, None, :] - a
        ee = (e * e).sum(-1)
        t = xp.clip((w * e).sum(-1) / xp.maximum(ee, 1e-12), 0.0, 1.0)
        d_edge = xp.linalg.norm(w - t[..., None] * e, axis=-1)
        cross = e[..., 0] * w[..., 1] - e[..., 1] * w[..., 0]
        valid = ee > 1e-12
        inside = xp.all(xp.where(valid, cross >= 0, True), axis=-1)  # vertices are CCW
        d_poly = xp.where(inside, -1.0, xp.where(valid, d_edge, xp.inf).min(-1))
        return xp.where(self.is_circle[None, :], d_circle, d_poly)

    def cast(self):
        """Cast all rays. Returns distance (n,R) and hit index (n,R); -1 means wall
        (or, on a torus, nothing within view_dist)."""
        xp, L = self.xp, self.cfg.room
        ang = self.heading[:, None] + self.ray_offsets[None, :]
        dx, dy = xp.cos(ang), xp.sin(ang)
        ox, oy = self.pos[:, 0:1], self.pos[:, 1:2]
        inf = xp.float32(np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = xp.where(dx > 1e-9, (L - ox) / dx, xp.where(dx < -1e-9, -ox / dx, inf))
            ty = xp.where(dy > 1e-9, (L - oy) / dy, xp.where(dy < -1e-9, -oy / dy, inf))
        t_wall = xp.full_like(tx, self.cfg.view_dist) if self.cfg.wrap else xp.minimum(tx, ty)

        # every copy of every shape, ordered (image, shape); hit index = copy % K
        img = self._images()                               # (I,2)
        nI = img.shape[0]
        sp = (self.shape_pos[:, None] + img[None, :, None, :]).reshape(self.n, nI * self.K, 2)
        is_circle = xp.tile(self.is_circle, nI)
        d = xp.stack([dx, dy], -1)                        # (n,R,2)
        # circles
        f = self.pos[:, None, :] - sp                      # (n,IK,2)
        b = xp.einsum("nrc,nkc->nrk", d, f)
        cc = (f * f).sum(-1)[:, None, :] - self.cfg.shape_radius ** 2
        disc = b * b - cc
        t_c = -b - xp.sqrt(xp.maximum(disc, 0.0))
        t_c = xp.where((disc >= 0) & (t_c > 0) & is_circle[None, None, :], t_c, inf)
        # polygons
        v = (self._vertices()[:, None] + img[None, :, None, None, :]).reshape(self.n, nI * self.K, 4, 2)
        p, e = v, xp.roll(v, -1, axis=2) - v
        w = p - self.pos[:, None, None, :]                 # (n,K,4,2)
        dd = d[:, :, None, None, :]
        denom = dd[..., 0] * e[:, None, ..., 1] - dd[..., 1] * e[:, None, ..., 0]
        cw_e = w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]           # (n,K,4)
        cw_d = w[:, None, ..., 0] * dd[..., 1] - w[:, None, ..., 1] * dd[..., 0]
        ok = xp.abs(denom) > 1e-9
        sd = xp.where(ok, denom, 1.0)
        t_p = cw_e[:, None] / sd
        u = cw_d / sd
        t_p = xp.where(ok & (t_p > 0) & (u >= 0) & (u <= 1), t_p, inf).min(-1)
        t_p = xp.where(is_circle[None, None, :], inf, t_p)

        t_s = xp.minimum(t_c, t_p)                         # (n,R,K)
        k_best = xp.argmin(t_s, axis=-1)
        t_best = xp.take_along_axis(t_s, k_best[..., None], -1)[..., 0]
        hit_wall = t_wall <= t_best
        dist = xp.where(hit_wall, t_wall, t_best)
        hit = xp.where(hit_wall, -1, k_best % self.K).astype(xp.int32)
        return dist, hit

    def observe(self):
        """Retina (n,R,4) = RGB + nearness in [0,1], word (n,) shape type at the
        centre ray or -1, hunger (n,) in [0,1]. Also returns raw dist/hit for display."""
        xp = self.xp
        dist, hit = self.cast()
        empty = np.zeros(3, np.float32) if self.cfg.wrap else np.array(self.cfg.wall_color, dtype=np.float32)
        col = xp.where((hit >= 0)[..., None], self.color[xp.maximum(hit, 0)], xp.asarray(empty))
        near = xp.clip(1.0 - dist / self.cfg.view_dist, 0.0, 1.0)
        retina = xp.concatenate([col, near[..., None]], -1).astype(xp.float32)
        c = hit[:, self.cfg.n_rays // 2]
        word = xp.where(c >= 0, self.shape_type[xp.maximum(c, 0)], -1).astype(xp.int32)
        hunger = xp.clip(1.0 - self.energy, 0.0, 1.0)
        return {"retina": retina, "word": word, "hunger": hunger, "dist": dist, "hit": hit}

    # ------------------------------------------------------------------ dynamics
    def step(self, fwd, turn):
        """Apply motor commands in [-1,1]. Returns per-agent event info."""
        xp, cfg = self.xp, self.cfg
        fwd = xp.clip(fwd, -1, 1).astype(xp.float32)
        turn = xp.clip(turn, -1, 1).astype(xp.float32)
        self.heading = (self.heading + turn * cfg.max_turn) % (2 * math.pi)
        dvec = xp.stack([xp.cos(self.heading), xp.sin(self.heading)], -1)
        new = self.pos + (fwd * cfg.max_speed)[:, None] * dvec

        ra = cfg.agent_radius
        if cfg.wrap:
            new = new % cfg.room
            hit_wall = xp.zeros(self.n, bool)
        else:
            hit_wall = xp.any((new < ra) | (new > cfg.room - ra), axis=-1)
        contact = self._dist_to_shapes(new) < ra                    # (n,K)
        hit_block = xp.any(contact & (self.kind == BLOCK)[None], axis=-1)
        blocked = hit_wall | hit_block
        free = ~blocked[:, None]
        eat_food = contact & (self.kind == FOOD)[None] & free
        eat_poison = contact & (self.kind == POISON)[None] & free
        self.pos = xp.where(blocked[:, None], self.pos, new)

        n_food = eat_food.sum(-1)
        n_poison = eat_poison.sum(-1)
        before = self.energy.copy()
        e = self.energy + n_food * cfg.food_energy - n_poison * cfg.poison_energy
        e = e - blocked * cfg.bump_energy - cfg.energy_drain
        self.energy = xp.minimum(e, 1.0).astype(xp.float32)
        delta = self.energy - before

        respawn = eat_food | eat_poison
        if bool(respawn.any()):
            self.shape_pos = xp.where(respawn[..., None], -100.0, self.shape_pos).astype(xp.float32)
            self._place_shapes(respawn)
        died = self.energy <= 0
        if bool(died.any()):
            self.energy = xp.where(died, 1.0, self.energy).astype(xp.float32)
            self._place_agents(died)

        self.totals["bumps"] += blocked
        self.totals["food"] += n_food
        self.totals["poison"] += n_poison
        self.totals["deaths"] += died
        return {"delta": delta, "bumped": blocked, "food": n_food, "poison": n_poison, "died": died}

    # ------------------------------------------------------------------ placement
    def _place_shapes(self, mask, tries: int = 40):
        """Move the shapes selected by mask (n,K) to random free spots."""
        xp, cfg = self.xp, self.cfg
        r = cfg.shape_radius
        need = mask.copy()
        lo, hi = (0.0, cfg.room) if cfg.wrap else (r * 1.5, cfg.room - r * 1.5)
        for _ in range(tries):
            if not bool(need.any()):
                break
            cand = self.rng.uniform(lo, hi, size=(self.n, self.K, 2)).astype(xp.float32)
            d_ag = xp.linalg.norm(self._rel(cand - self.pos[:, None, :]), axis=-1)
            d_sh = xp.linalg.norm(self._rel(cand[:, :, None, :] - self.shape_pos[:, None, :, :]), axis=-1)
            skip = xp.eye(self.K, dtype=bool)[None] | (self.shape_pos[:, None, :, 0] < 0)
            d_sh = xp.where(skip, xp.inf, d_sh).min(-1)
            ok = need & (d_ag > 1.2) & (d_sh > 2.8 * r)
            self.shape_pos = xp.where(ok[..., None], cand, self.shape_pos)
            need &= ~ok
            # shapes placed in this round must not collide with each other: retry later ones
            if bool(ok.any()):
                ang = self.rng.uniform(0, 2 * math.pi, size=(self.n, self.K)).astype(xp.float32)
                self.shape_ang = xp.where(ok, ang, self.shape_ang)
                break_ties = ok.sum(-1, keepdims=True) > 1
                if bool(break_ties.any()):
                    first = xp.cumsum(ok, axis=-1) == 1
                    undo = ok & ~first & break_ties
                    self.shape_pos = xp.where(undo[..., None], -100.0, self.shape_pos)
                    need |= undo
        if bool(need.any()):  # give up on separation, any spot in the room
            cand = self.rng.uniform(lo, hi, size=(self.n, self.K, 2)).astype(xp.float32)
            self.shape_pos = xp.where(need[..., None], cand, self.shape_pos)

    def _place_agents(self, mask, tries: int = 60):
        xp, cfg = self.xp, self.cfg
        need = mask.copy()
        lo, hi = (0.0, cfg.room) if cfg.wrap else (0.6, cfg.room - 0.6)
        clear = cfg.agent_radius + 0.3
        for _ in range(tries):
            if not bool(need.any()):
                break
            cand = self.rng.uniform(lo, hi, size=(self.n, 2)).astype(xp.float32)
            ok = need & (self._dist_to_shapes(cand).min(-1) > clear)
            self.pos = xp.where(ok[:, None], cand, self.pos)
            hd = self.rng.uniform(0, 2 * math.pi, size=self.n).astype(xp.float32)
            self.heading = xp.where(ok, hd, self.heading)
            need &= ~ok

    def snapshot(self, i: int):
        """Plain-python state of room i, for the browser."""
        xp = self.xp
        g = (lambda a: a.get()) if xp is not np else (lambda a: a)
        v = g(self._vertices()[i])
        return {
            "room": self.cfg.room, "wrap": self.cfg.wrap, "wall_color": list(self.cfg.wall_color),
            "agent": {"x": float(self.pos[i, 0]), "y": float(self.pos[i, 1]),
                      "heading": float(self.heading[i]), "energy": float(self.energy[i]),
                      "radius": self.cfg.agent_radius},
            "shapes": [
                {"kind": int(k), "type": int(t), "x": float(p[0]), "y": float(p[1]),
                 "r": self.cfg.shape_radius, "verts": v[j].tolist()}
                for j, (k, t, p) in enumerate(zip(g(self.kind), g(self.shape_type), g(self.shape_pos[i])))
            ],
        }
