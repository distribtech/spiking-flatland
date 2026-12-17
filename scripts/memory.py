"""Test a trained brain on balanced left/right approaches after a visual delay."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flatland.world import WorldConfig
from scripts.survival import checkpoint_brain
from sim.memory import CONDITIONS, delayed_approach
from sim.runner import Sim, SimConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--agents", type=int, default=256)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 32, 96])
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 53, 67])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.agents <= 0 or args.agents % 2 or args.steps <= 0 or min(args.delays) < 0:
        parser.error("choose a positive even population, positive steps, and nonnegative delays")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct seeds")
    cfg = SimConfig(n_agents=args.agents, learn=False, brain=checkpoint_brain(args.checkpoint),
                    world=WorldConfig(n_food=1, n_poison=0, n_block=0))
    report = {"checkpoint": str(args.checkpoint), "agents": args.agents, "steps": args.steps,
              "seeds": args.seeds, "delays": {}}
    for delay in args.delays:
        rows = {}
        for condition in CONDITIONS:
            trials = {}
            for seed in args.seeds:
                cfg.world.seed = seed
                sim = Sim(cfg)
                sim.load(str(args.checkpoint), weights_only=True)
                trials[seed] = delayed_approach(sim, condition, delay, args.steps, seed)
                del sim
            row = {key: sum(trial[key] for trial in trials.values()) / len(trials)
                   for key in next(iter(trials.values()))}
            rows[condition] = {"trials": trials, "mean": row}
            print(f"delay={delay} {condition:10} food={row['hit_fraction']:.1%} "
                  f"turned toward={row['turned_toward_fraction']:.1%}", flush=True)
        report["delays"][delay] = rows
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
