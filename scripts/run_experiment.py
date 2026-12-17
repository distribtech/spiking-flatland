"""Run a population of agents and log world metrics every `--window` steps.

    python scripts/run_experiment.py --steps 20000 --out runs/learn
    python scripts/run_experiment.py --steps 20000 --no-learn --out runs/frozen
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.runner import Meter, Sim, SimConfig  # noqa: E402
from sim.curiosity import Coverage, exploration_only
from brain.topology import BrainConfig  # noqa: E402
from flatland.world import WorldConfig  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--agents", type=int, default=256)
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--no-learn", action="store_true")
    ap.add_argument("--explore", choices=("progress", "shifted", "frozen"),
                    help="no external rewards, hunger or word labels")
    ap.add_argument("--independent", action="store_true", help="one weight set per agent")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr-shift", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], help="override a config field, e.g. brain.lr_shift=12")
    ap.add_argument("--out", default=None)
    ap.add_argument("--load", default=None, help="start from a checkpoint (.npz)")
    a = ap.parse_args(argv)

    cfg = SimConfig(n_agents=a.agents, learn=not a.no_learn,
                    brain=BrainConfig(shared=not a.independent, seed=a.seed),
                    world=WorldConfig(seed=a.seed))
    if a.lr_shift is not None:
        cfg.brain.lr_shift = a.lr_shift
    if a.explore:
        exploration_only(cfg)
        cfg.curiosity_gain = 512
        cfg.shift_curiosity = a.explore == "shifted"
        cfg.learn = cfg.learn and a.explore != "frozen"
    for s in a.set:
        key, val = s.split("=", 1)
        obj = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        cur = getattr(obj, parts[-1])
        setattr(obj, parts[-1], type(cur)(float(val)) if isinstance(cur, (int, float)) and not isinstance(cur, bool)
                else (val.lower() in ("1", "true", "yes") if isinstance(cur, bool) else val))

    sim = Sim(cfg)
    if a.load:
        sim.load(a.load)
    meter = Meter(sim)
    coverage = Coverage(sim.world) if a.explore else None
    rows = []
    writer = None
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        conf = asdict(cfg)
        conf["brain"]["layers"] = [str(l) for l in cfg.brain.layers]
        with open(os.path.join(a.out, "config.json"), "w") as f:
            json.dump(conf, f, indent=1, default=str)
        fcsv = open(os.path.join(a.out, "metrics.csv"), "w", newline="")
    for step in range(1, a.steps + 1):
        meter.add(sim.step())
        if coverage is not None:
            coverage.add()
        if step % a.window == 0:
            row = {"step": step, **meter.read(), **{f"rate_{k}": v for k, v in sim.layer_rates().items()}}
            if sim.replay is not None:
                row.update(replayed=sim.replay.replayed, sleep_batches=sim.replay.batches)
            if coverage is not None:
                row["coverage"] = coverage.fraction()
                coverage = Coverage(sim.world)
            rows.append(row)
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            if a.out:
                if writer is None:
                    writer = csv.DictWriter(fcsv, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fcsv.flush()
                if step % (a.window * 10) == 0 and step != a.steps:
                    sim.save(os.path.join(a.out, "brain.npz"))
            meter.reset()
    if a.out:
        fcsv.close()
        sim.save(os.path.join(a.out, "brain.npz"))
    return rows


if __name__ == "__main__":
    main()
