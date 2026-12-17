"""Freeze the balanced development and held-out scenes before training."""
import argparse
import json
from pathlib import Path

import numpy as np

from .environment import TASKS, sample_scene
from .teacher import path_for


BENCHMARK_SEEDS = {
    "development": {"base": (5381001, 67101), "waypoint": (5382001, 67201), "keepout": (5383001, 67301)},
    "heldout": {"base": (5391001, 68101), "waypoint": (5392001, 68201), "keepout": (5393001, 68301)},
}


CONFIRMATION_SEEDS = {
    "base": (5651001, 69101), "waypoint": (5652001, 69201), "keepout": (5653001, 69301),
}


def protocol(confirmation=False):
    splits = dict(BENCHMARK_SEEDS)
    if confirmation:
        splits["heldout"] = CONFIRMATION_SEEDS
    result = {}
    for split, tasks in splits.items():
        count = 96 if split == "development" else 256
        result[split] = {}
        for task, (first, latent) in tasks.items():
            cases = []
            for index in range(count):
                cross_room = bool(index % 2)
                seed = first + index
                scene = sample_scene(task, seed, cross_room)
                if path_for(scene, task, np.random.default_rng(seed)) is None:
                    raise RuntimeError(f"Procedurally infeasible frozen scene {task} {seed}")
                manifest = scene.manifest()
                cases.append(dict(reset_seed=seed, cross_room=cross_room, **manifest))
            assert len({json.dumps(case["start"]) for case in cases}) == count
            result[split][task] = dict(latent_seed=latent, cases=cases)
    metadata = dict(
        protocol_version=1, simulator_commit="21446f1ede6d5284e981bd7b47f432b994e6d812",
        execution_horizon=8, action_horizon=16, timeout=240, latent_dim=16,
        primary="Native goal reached on first arrival and assigned skill satisfied",
        strict="Primary success with no wall or border contacts",
        keepout="The swept agent disc never intersects the keepout disc",
        waypoint="The agent's center enters the waypoint disc before the final goal",
        splits=result,
    )
    if confirmation:
        metadata["panel"] = "independent_confirmation"
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirmation", action="store_true",
                        help="Generate a second independent held-out panel with the same balanced distribution")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(protocol(args.confirmation), indent=2) + "\n"
    if args.out.exists():
        if args.out.read_text() != text:
            raise ValueError("Existing protocol differs from the frozen generator")
    else:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
