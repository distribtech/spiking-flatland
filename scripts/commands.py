"""Teach three words, then score the first object touched in a monochrome world."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flatland.world import SHAPE_NAMES, WorldConfig
from scripts.survival import checkpoint_brain
from sim.language import WordGuide, train_guide
from sim.runner import Sim, SimConfig


def scene(world, seed, hidden):
    rng = np.random.default_rng(seed)
    agents = world.n
    angles = [105, 180, 255] if hidden else [-32, 0, 32]
    angles = np.radians(np.array(angles)[rng.random((agents, 3)).argsort(axis=1)])
    angles += rng.uniform(-0.05, 0.05, (agents, 1))
    radii = rng.uniform(2.6, 3.0, (agents, 3, 1))
    world.pos.fill(world.cfg.room / 2)
    world.heading.fill(0)
    world.energy.fill(0.5)
    targets = world.cfg.room / 2 + radii * np.stack([np.cos(angles), np.sin(angles)], axis=2)
    world.shape_pos[:] = world.xp.asarray(targets)
    return world.xp.asarray(rng.permutation(np.arange(agents) % 3), dtype=world.xp.int32)


def trial(sim, guide, seed, condition, steps, hidden):
    xp, world = sim.xp, sim.world
    requested = scene(world, seed, hidden)
    sim.guide = guide
    if condition == "none":
        sim.word_override = xp.full(world.n, -1, xp.int32)
    else:
        sim.word_override = (requested + int(condition == "wrong")) % 3
    first = xp.full(world.n, -1, xp.int32)
    for _ in range(steps):
        obs = world.observe()
        retina = obs["retina"]
        retina[:, :, :3] = (retina[:, :, 3:4] > 0) * 0.5
        forward, turn, _ = sim.act(obs)
        info = world.step(forward, turn)
        contact = xp.where(info["food"] > 0, 0, xp.where(info["poison"] > 0, 1, xp.where(info["bumped"], 2, -1)))
        first = xp.where(first < 0, contact, first)
    return {"success": float((first == requested).mean()), "timeout": float((first < 0).mean()),
            **{name: float((first[requested == index] == index).mean()) for index, name in enumerate(SHAPE_NAMES)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--agents", type=int, default=192)
    parser.add_argument("--examples", type=int, default=1536)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 43])
    parser.add_argument("--visible", action="store_true")
    args = parser.parse_args()
    if min(args.agents, args.steps, args.examples) <= 0 or args.agents % 3:
        parser.error("use positive counts and equal numbers of trials per command (agents divisible by 3)")
    vocabulary, steering = train_guide(args.examples, seed=1)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "guide.npz", vocabulary=vocabulary, steering=steering)
    report = {"checkpoint": str(args.checkpoint), "agents": args.agents, "steps": args.steps,
              "examples": args.examples, "hidden": not args.visible, "conditions": {}}
    for condition in ("none", "correct", "wrong"):
        rows = {}
        for seed in args.seeds:
            cfg = SimConfig(n_agents=args.agents, learn=False, brain=checkpoint_brain(args.checkpoint),
                            world=WorldConfig(n_food=1, n_poison=1, n_block=1, seed=seed))
            sim = Sim(cfg)
            sim.load(str(args.checkpoint), weights_only=True)
            guide = WordGuide(sim.xp, cfg.world, vocabulary, steering)
            rows[seed] = trial(sim, guide, seed, condition, args.steps, not args.visible)
            print(condition, seed, rows[seed], flush=True)
            del sim
        mean = {key: sum(row[key] for row in rows.values()) / len(rows) for key in next(iter(rows.values()))}
        report["conditions"][condition] = {"worlds": rows, "mean": mean}
        print(condition, "mean", mean, flush=True)
    (args.out / "commands.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
