"""Check 3: turn on the word neuron of a shape and see whether agents seek that shape.

Loads a trained brain, freezes learning, and runs the same population under four
conditions: no word input, and the word for circle / triangle / square held on
whatever the agent sees. For each condition it reports how often the centre ray
rests on each shape type (fixation) and food/poison contacts per 1000 agent-steps.

    python scripts/word_cue.py runs/xxx/brain.npz --steps 2000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from flatland.world import SHAPE_NAMES, WorldConfig  # noqa: E402
from sim.runner import Sim, SimConfig  # noqa: E402
from brain.topology import BrainConfig  # noqa: E402


def run(ckpt, steps, agents, seed, word):
    cfg = SimConfig(n_agents=agents, learn=False, world=WorldConfig(seed=seed), brain=BrainConfig(seed=1))
    sim = Sim(cfg)
    if ckpt:
        sim.load(ckpt, weights_only=True)
    xp = sim.xp
    sim.word_override = xp.full(agents, word, xp.int32)
    look = xp.zeros(3, xp.int64)
    food = poison = 0
    for _ in range(steps):
        out = sim.step()
        seen = out["obs"]["word"]          # what the centre ray actually hits (input is overridden)
        look += (seen[:, None] == xp.arange(3)[None, :]).sum(0)
        food += out["info"]["food"].sum()
        poison += out["info"]["poison"].sum()
    n = steps * agents
    look = (look.get() if cfg.gpu else look) / n
    return look, float(food) * 1000 / n, float(poison) * 1000 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=None, help="brain.npz (omit for an untrained brain)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--agents", type=int, default=256)
    ap.add_argument("--seed", type=int, default=11, help="world seed (use one not seen in training)")
    a = ap.parse_args()
    print(f"{'word cue':>10} | " + " ".join(f"look@{s:>8}" for s in SHAPE_NAMES) + " |   food  poison  (per 1000 agent-steps)")
    for word, name in [(-1, "none")] + list(enumerate(SHAPE_NAMES)):
        look, f, p = run(a.ckpt, a.steps, a.agents, a.seed, word)
        print(f"{name:>10} | " + " ".join(f"{x * 100:12.2f}%" for x in look) + f" | {f:6.2f} {p:6.2f}", flush=True)


if __name__ == "__main__":
    main()
