"""Evaluate an unmodified RGB Cube Agent on the frozen native TwoRoom cases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from visual_latent16.policy import Agent
from .environment import (
    MAX_STEPS, REOBSERVE, TASKS, Outcome, Scene, make_env, mark, observe, reset,
)


def trial(env, agent, scene, task, latent_seed, marker_appearance="fill"):
    base_z, private_z = np.random.default_rng(latent_seed).standard_normal((2, 16)).astype(np.float32)
    agent.bz = torch.as_tensor(base_z, device=agent.device)[None]
    agent.base_hidden = agent.skill_hidden = None
    if agent.skill is not None:
        agent.code = torch.as_tensor(private_z, device=agent.device)[None]
    reset(env, scene)
    overlay = None
    if agent.skill is not None:
        overlay = mark(scene, task, (env.IMG_SIZE, env.IMG_SIZE), appearance=marker_appearance)
    position = scene.start
    outcome = Outcome(scene)
    for step in range(MAX_STEPS):
        if step % REOBSERVE == 0:
            rgb, marked = observe(env, overlay)
            kwargs = {f"{task}_rgb": marked} if overlay is not None else {}
            chunk = agent.predict(rgb, **kwargs)
            if chunk.shape != (16, 5) or not np.isfinite(chunk).all():
                raise ValueError("The native RGB Cube policy must return a finite (16, 5) action chunk")
        action = chunk[step % REOBSERVE, :2]
        state, _, reached_goal, _, _ = env.step(action)
        next_position = state[:2].numpy()
        outcome.update(position, action, next_position, bool(reached_goal))
        position = next_position
        if reached_goal:
            break
    success = outcome.success(task)
    return dict(success=success, strict=success and not outcome.wall_contacts,
                reached_goal=outcome.reached_goal, visited_waypoint=bool(outcome.visited),
                entered_goal_early=bool(outcome.entered_goal_early),
                keepout_violation=bool(outcome.keepout_violation),
                wall_contacts=outcome.wall_contacts, steps=step + 1,
                distance_to_goal=float(np.linalg.norm(position - scene.goal)))


def summary(rows):
    rows = list(rows)
    return {
        "cases": len(rows),
        "successes": sum(row["success"] for row in rows),
        "strict_successes": sum(row["strict"] for row in rows),
        "goal_reached": sum(row["reached_goal"] for row in rows),
        "waypoint_visited": sum(row["visited_waypoint"] for row in rows),
        "keepout_violations": sum(row["keepout_violation"] for row in rows),
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "heldout"), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--marker-appearance", choices=("fill", "outline"), default="fill")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.marker_appearance != "fill" and args.task != "keepout":
        parser.error("The red outline is a Keepout instruction")
    if args.task == "base" and args.checkpoint:
        parser.error("Base evaluation takes only a base checkpoint")
    torch.set_num_threads(1)
    checkpoint = {args.task: args.checkpoint} if args.checkpoint else {}
    zero = np.zeros(16, np.float32)
    agent = Agent(args.base, case=args.task if checkpoint else "base",
                  base_z=zero, private_z=zero, device=args.device, **checkpoint)
    assert agent.base.config.z_dim == 16 and agent.base.config.hidden == 768
    assert agent.base.config.action_dim == 5 and agent.base.config.horizon == 16
    assert agent.size == 256 and agent.base.vision.view_count == 2
    data = json.loads(args.protocol.read_text())["splits"][args.split][args.task]
    assert len(data["cases"]) == (96 if args.split == "development" else 256)
    assert sum(case["cross_room"] for case in data["cases"]) * 2 == len(data["cases"])
    env = make_env()
    rows = []
    started = time.monotonic()
    try:
        for index, case in enumerate(data["cases"]):
            scene = Scene.from_manifest(case)
            assert bool((scene.start[0] < 112) != (scene.goal[0] < 112)) == case["cross_room"]
            latent = np.random.SeedSequence([data["latent_seed"], index, 0, 1616])
            row = trial(env, agent, scene, args.task, latent, args.marker_appearance)
            rows.append(dict(reset_seed=case["reset_seed"], cross_room=case["cross_room"], **row))
        agent.verify()
    finally:
        env.close()
    report = dict(task=args.task, split=args.split, marker_appearance=args.marker_appearance,
                  protocol_sha256=digest(args.protocol),
                  base_sha256=digest(args.base), adapter_sha256=digest(args.checkpoint) if args.checkpoint else None,
                  all=summary(rows), same_room=summary(row for row in rows if not row["cross_room"]),
                  cross_room=summary(row for row in rows if row["cross_room"]),
                  seconds=round(time.monotonic() - started, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staged = args.out.with_suffix(".writing")
    staged.write_text(json.dumps(dict(report, results=rows), indent=2) + "\n")
    staged.replace(args.out)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    main()
