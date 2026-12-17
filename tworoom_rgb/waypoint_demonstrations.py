"""Collect training demonstrations from the already evaluated Waypoint policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from visual_latent16.policy import Agent
from .environment import (
    MAX_STEPS, REOBSERVE, Outcome, encode_actions, make_env, mark, observe, reset, sample_scene,
)


NAMESPACE = 5551107


def generate(agent, env, scene, seed):
    base_z, skill_z = np.random.default_rng(seed).standard_normal((2, 16)).astype(np.float32)
    agent.bz = torch.from_numpy(base_z).to(agent.device)[None]
    agent.code = torch.from_numpy(skill_z).to(agent.device)[None]
    agent.base_hidden = agent.skill_hidden = None
    reset(env, scene)
    overlay = mark(scene, "waypoint", (env.IMG_SIZE, env.IMG_SIZE))
    position = scene.start
    outcome = Outcome(scene)
    images, own_images, actions = [], [], []
    for step in range(MAX_STEPS):
        if step % REOBSERVE == 0:
            rgb, own = observe(env, overlay)
            images.append(rgb)
            own_images.append(own)
            chunk = agent.predict(rgb, waypoint_rgb=own)
        action = chunk[step % REOBSERVE, :2]
        state, _, done, _, _ = env.step(action)
        after = state[:2].numpy()
        outcome.update(position, action, after, bool(done))
        actions.append(action)
        position = after
        if done or outcome.wall_contacts:
            break
    if outcome.wall_contacts or not outcome.success("waypoint"):
        return None
    return np.stack(images), np.stack(own_images), encode_actions(actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    args = parser.parse_args()
    if args.episodes < 2 or args.episodes % 2:
        parser.error("Choose a positive even episode count")
    torch.set_num_threads(1)
    folder = args.out / "waypoint" / "train"
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        parser.error("Choose an empty data root")
    zero = np.zeros(16, np.float32)
    agent = Agent(args.base, case="waypoint", waypoint=args.policy, base_z=zero, private_z=zero)
    env = make_env()
    files = []
    try:
        for first in range(0, args.episodes, 32):
            count = min(32, args.episodes - first)
            controls, rejected = 0, 0
            destination = folder / f"teacher_policy_{first // 32:05d}.h5"
            staged = destination.with_suffix(".writing")
            with h5py.File(staged, "w") as f:
                for index in range(first, first + count):
                    cross_room = bool(index % 2)
                    for attempt in range(80):
                        scene = sample_scene("waypoint", np.random.SeedSequence([NAMESPACE, index, attempt]), cross_room)
                        demo = generate(agent, env, scene, np.random.SeedSequence([NAMESPACE, index, attempt, 1616]))
                        if demo is not None:
                            break
                        rejected += 1
                    else:
                        raise RuntimeError(f"Unable to generate Waypoint demonstration {index}")
                    images, marked, actions = demo
                    group = f.create_group(f"episode_{index:06d}")
                    group.attrs.update(success=True, cross_room=cross_room, sample_index=index, attempt=attempt)
                    for name, array in (("images", images), ("own_images", marked)):
                        group.create_dataset(name, data=array, compression="gzip", compression_opts=1,
                                             chunks=(1, *array.shape[1:]))
                    group.create_dataset("actions", data=actions)
                    controls += len(actions)
            staged.replace(destination)
            with destination.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            entry = dict(shard=destination.name, episodes=count, controls=controls, rejected=rejected,
                         sha256=checksum, bytes=destination.stat().st_size)
            files.append(entry)
            print(json.dumps(entry), flush=True)
    finally:
        env.close()
    same_room = cross_room = args.episodes // 2
    if args.existing:
        directory = args.existing / "waypoint"
        existing = json.loads((directory / "dataset.json").read_text())
        for entry in existing["files"]:
            os.link(directory / "train" / entry["shard"], folder / entry["shard"])
        files.extend(existing["files"])
        same_room += existing["same_room"]
        cross_room += existing["cross_room"]
    with args.policy.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    info = dict(task="waypoint", profile="policy_demonstrations", train_namespace=NAMESPACE,
                source_adapter_sha256=checksum, policy_episodes=args.episodes,
                episodes=same_room + cross_room, same_room=same_room, cross_room=cross_room,
                controls=sum(row["controls"] for row in files), files=files)
    (folder.parent / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
