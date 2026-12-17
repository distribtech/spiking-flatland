"""Browser view: runs the simulation in a background thread and streams one
agent's room, rays, trail and spike raster plus population metrics.

    python -m sim.server --agents 256 --port 8000
    then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
from collections import deque

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from brain.topology import BrainConfig, unpack_bits
from flatland.world import WorldConfig
from sim.runner import Meter, Sim, SimConfig

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
RASTER_ROWS = 48  # sampled neurons per layer


class Runner:
    def __init__(self, cfg: SimConfig, window: int = 200):
        self.sim = Sim(cfg)
        self.meter = Meter(self.sim)
        self.window = window
        self.lock = threading.Lock()
        self.paused = False
        self.fast = True
        self.watch = 0
        self.word = -1
        self.trail = deque(maxlen=400)
        self.energy = deque(maxlen=600)
        self.dop = deque(maxlen=600)
        self.history = deque(maxlen=500)
        self.raster = deque(maxlen=200)
        topo = self.sim.topo
        rows, labels = [], []
        for l in topo.layers:
            s = topo.start[l.name]
            idx = np.linspace(0, l.size - 1, min(RASTER_ROWS, l.size)).astype(int)
            if l.name == "rays":  # the "near" channel of evenly spaced rays
                idx = np.linspace(0, l.size // 4 - 1, min(RASTER_ROWS, l.size // 4)).astype(int) * 4 + 3
            rows.append(s + idx)
            labels.append({"name": l.name, "rows": len(idx)})
        self.raster_idx = np.concatenate(rows)
        self.raster_labels = labels
        self.frame = None
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def command(self, msg: dict):
        with self.lock:
            c = msg.get("cmd")
            if c == "pause":
                self.paused = bool(msg.get("on", not self.paused))
            elif c == "learn":
                self.sim.cfg.learn = bool(msg.get("on"))
            elif c == "fast":
                self.fast = bool(msg.get("on"))
            elif c == "watch":
                self.watch = int(msg.get("agent", 0)) % self.sim.cfg.n_agents
                self.trail.clear()
            elif c == "word":
                self.word = int(msg.get("type", -1))
                xp = self.sim.xp
                self.sim.word_override = None if self.word < 0 else xp.full(self.sim.cfg.n_agents, self.word, xp.int32)

    def loop(self):
        sim = self.sim
        last_frame = 0.0
        while True:
            if self.paused:
                time.sleep(0.05)
                self._make_frame()
                continue
            t0 = time.time()
            with self.lock:
                w = self.watch
                out = sim.step(record=w)
                self.meter.add(out)
                if self.meter.n >= self.window:
                    row = {"step": sim.steps, **self.meter.read()}
                    self.history.append(row)
                    self.meter.reset()
                pos = sim.world.pos[w].get() if sim.cfg.gpu else sim.world.pos[w]
                if bool(out["info"]["died"][w]):
                    self.trail.clear()  # respawned elsewhere
                self.trail.append([float(pos[0]), float(pos[1])])
                self.energy.append(float(sim.world.energy[w]))
                self.dop.append(int(out["dop"][w]))
                rec = out["rec"]
                spk = unpack_bits(rec.get(), sim.topo.n_all) if sim.cfg.gpu else rec
                for t in range(spk.shape[0]):
                    self.raster.append(np.flatnonzero(spk[t, self.raster_idx]).tolist())
            now = time.time()
            if now - last_frame > 1 / 20:
                self._make_frame()
                last_frame = now
            if not self.fast:
                time.sleep(max(0.0, 1 / 15 - (time.time() - t0)))

    def _make_frame(self):
        sim = self.sim
        with self.lock:
            w = self.watch
            snap = sim.world.snapshot(w)
            last = sim.last
            if last:
                g = (lambda a: a.get()) if sim.cfg.gpu else (lambda a: a)
                dist = g(last["obs"]["dist"][w]).tolist()
                hit = g(last["obs"]["hit"][w]).tolist()
                fwd, turn = float(last["fwd"][w]), float(last["turn"][w])
            else:
                dist, hit, fwd, turn = [], [], 0.0, 0.0
            tot = {k: int(v.sum()) for k, v in sim.world.totals.items()}
            self.frame = json.dumps({
                "step": sim.steps, "watch": w, "n_agents": sim.cfg.n_agents, "learn": sim.cfg.learn,
                "paused": self.paused, "fast": self.fast, "word": self.word,
                "world": snap, "fov": sim.cfg.world.fov_deg, "rays": {"dist": dist, "hit": hit},
                "motor": {"fwd": fwd, "turn": turn},
                "trail": list(self.trail), "energy": list(self.energy), "dop": list(self.dop),
                "history": list(self.history), "totals": tot,
                "raster": {"labels": self.raster_labels, "ticks": list(self.raster)},
            })


def make_app(runner: Runner) -> FastAPI:
    app = FastAPI()

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()

        async def reader():
            while True:
                runner.command(json.loads(await sock.receive_text()))

        task = asyncio.create_task(reader())
        try:
            while True:
                if runner.frame:
                    await sock.send_text(runner.frame)
                await asyncio.sleep(1 / 15)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=256)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--independent", action="store_true")
    ap.add_argument("--no-learn", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="numpy reference (slow; use few agents)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--walls", action="store_true", help="closed room with walls instead of a torus")
    ap.add_argument("--load", default=None, help="start from a saved brain.npz (weights + thresholds)")
    a = ap.parse_args()
    cfg = SimConfig(n_agents=a.agents, gpu=not a.cpu, learn=not a.no_learn,
                    brain=BrainConfig(shared=not a.independent, seed=a.seed), world=WorldConfig(seed=a.seed, wrap=not a.walls))
    runner = Runner(cfg)
    if a.load:
        runner.sim.load(a.load)
        print(f"loaded {a.load}", flush=True)
    runner.thread.start()
    uvicorn.run(make_app(runner), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
