"""Compare frozen checkpoints in matched worlds with fresh neuron state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.topology import BrainConfig
from flatland.world import WorldConfig
from sim.curiosity import Coverage, exploration_only
from sim.runner import Meter, Sim, SimConfig, distance_rates


def checkpoint_brain(path: Path) -> BrainConfig:
    with path.with_name("config.json").open() as stream:
        params = json.load(stream)["brain"]
    layers = params.pop("layers")
    brain = BrainConfig(**params)
    if not brain.shared or layers != [str(layer) for layer in brain.layers]:
        raise ValueError(f"{path} needs a shared brain with the standard layers")
    return brain


def evaluate(checkpoint, agents, steps, seed, wrap, explore=False):
    cfg = SimConfig(n_agents=agents, learn=False, brain=checkpoint_brain(checkpoint),
                    world=WorldConfig(seed=seed, wrap=wrap))
    if explore:
        exploration_only(cfg)
    sim = Sim(cfg)
    sim.load(str(checkpoint), weights_only=True)
    meter = Meter(sim)
    xp = sim.xp
    first_life = xp.full(agents, steps, xp.int32)
    alive = xp.ones(agents, bool)
    coverage = Coverage(sim.world) if explore else None
    for step in range(1, steps + 1):
        last = sim.step()
        meter.add(last)
        if coverage is not None:
            coverage.add()
        died = last["info"]["died"] != 0
        first_life[alive & died] = step
        alive &= ~died
    row = meter.read()
    row.pop("steps_per_s")
    row["first_life_capped"] = float(first_life.mean())
    row["survived_fraction"] = float(alive.mean())
    if coverage is not None:
        row["coverage"] = coverage.fraction()
    return row


def summarize(rows):
    means = {key: sum(row[key] for row in rows) / len(rows)
             for key in rows[0] if not key.endswith("_per_100_distance")}
    return {**means, **distance_rates(means)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="brain.npz files with adjacent config.json")
    parser.add_argument("--agents", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--walls", action="store_true")
    parser.add_argument("--explore", action="store_true", help="measure grid coverage without external rewards")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.agents, args.steps) <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use positive agent and step counts and distinct world seeds")
    report = {"agents": args.agents, "steps": args.steps, "wrap": not args.walls, "explore": args.explore,
              "seeds": args.seeds, "models": {}}
    for checkpoint in args.checkpoints:
        rows = {}
        for seed in args.seeds:
            row = evaluate(checkpoint, args.agents, args.steps, seed, not args.walls, args.explore)
            rows[seed] = row
            print(f"{checkpoint} seed={seed} deaths={row['deaths']:.2f} food={row['food']:.2f} "
                  f"poison={row['poison']:.2f} bumps={row['bumps']:.2f} distance={row['distance']:.2f}", flush=True)
        summary = summarize(list(rows.values()))
        report["models"][str(checkpoint)] = {"worlds": rows, "mean": summary}
        print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
