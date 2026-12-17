"""Collect one deterministic dataset per task in the Cube Episodes format."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import h5py
import numpy as np

from .environment import AGENT_RADIUS, DOORS, TASKS, Scene, make_env, room_point, sample_scene
from .teacher import demonstration, plan


TRAIN_SEEDS = {"base": 5371001, "waypoint": 5372001, "keepout": 5373001}
ROOM_ENRICHED_PROFILES = ("contrast_same_room", "contrast_same_room_outline")
MIRRORED_PROFILES = ("contrast", "contrast_bright", *ROOM_ENRICHED_PROFILES)
PROFILE_OFFSETS = {
    "original": 0,
    "paired": 50_000,
    "focused": 75_000,
    "contrast": 100_000,
    "contrast_bright": 100_000,
    "diverse_base": 125_000,
    "contrast_same_room": 150_000,
    "contrast_same_room_outline": 150_000,
}
ENV = None


def worker():
    import torch

    global ENV
    torch.set_num_threads(1)
    ENV = make_env()


def approach_keepout(scene, rng):
    """Start some demonstrations where the safe turn has to begin promptly."""
    center, radius = scene.keepout
    vector = scene.start - center
    previous = np.linalg.norm(vector)
    target = radius + AGENT_RADIUS + rng.uniform(4., 10.)
    position = center + target * vector / previous
    if (
        target < previous
        and np.all(position >= 24.)
        and np.all(position <= 200.)
        and (position[0] <= 99. if scene.start[0] < 112. else position[0] >= 125.)
        and np.linalg.norm(position - scene.goal) >= 37.
    ):
        scene.start = position
        return target - radius - 1.5
    return None


def mirrored_obstacles(namespace, index, cross_room, attempt):
    """Use the same unmarked scene with two obstacles requiring different routes."""
    rng = np.random.default_rng(
        np.random.SeedSequence([namespace, index // 4, int(cross_room), attempt, 2201])
    )
    start_right = bool(rng.integers(2))
    goal_right = start_right ^ cross_room
    variant = (index % 4) // 2
    motion_seed = np.random.SeedSequence([namespace, index // 4, int(cross_room), attempt, 1616])
    for _ in range(1000):
        start, goal = room_point(rng, start_right), room_point(rng, goal_right)
        delta = goal - start
        length = np.linalg.norm(delta)
        radius = float(rng.uniform(14., 18.))
        if cross_room:
            centers = np.array([[112., door] for door in DOORS])
        else:
            if length < 58.:
                continue
            midpoint = start + rng.uniform(.36, .56) * delta
            normal = np.array([-delta[1], delta[0]]) / length
            offset = rng.uniform(9., 14.) * normal
            centers = np.stack((midpoint - offset, midpoint + offset))
            room_bounds = (128., 198.) if start_right else (26., 96.)
            if np.any(centers[:, 0] < room_bounds[0]) or np.any(centers[:, 0] > room_bounds[1]):
                continue
            if np.any(centers[:, 1] < 37.) or np.any(centers[:, 1] > 187.):
                continue
        if min(np.linalg.norm(centers - start, axis=1).min(),
               np.linalg.norm(centers - goal, axis=1).min()) < radius + 20.:
            continue
        if not cross_room:
            steering = []
            for center in centers:
                route = plan(start, goal, (center, radius + 17.), np.random.default_rng(motion_seed))
                if not route:
                    break
                first = route[0] - start
                steering.append(float(np.dot(normal, first / np.linalg.norm(first))))
            if len(steering) != 2 or steering[0] < .2 or steering[1] > -.2:
                continue
        return Scene(start, goal, keepout=(centers[variant], radius))
    raise RuntimeError(f"Insufficient mirrored Keepout space for scene {index}")


def diverse_navigation_scene(namespace, index, cross_room, attempt):
    """Record direct and detouring styles from the same unmarked scene."""
    family_seed = np.random.SeedSequence([namespace, index // 4, int(cross_room), attempt])
    scene = sample_scene("base", family_seed, cross_room)
    if index % 4 < 2:
        return scene
    for route_variant in range(30):
        anchor_seed = np.random.SeedSequence([namespace, index, attempt, route_variant, 981])
        anchor = sample_scene("waypoint", anchor_seed, cross_room, endpoints=scene,
                              off_route=True).waypoint
        if cross_room or (anchor[0] < 112) == (scene.start[0] < 112):
            scene.waypoint = anchor
            return scene
    return scene


def cross_room_case(index, profile):
    if profile in ROOM_ENRICHED_PROFILES:
        return (index // 2) % 4 == 0
    return bool(index % 2)


def collect_shard(job):
    task, path, first, count, profile = job
    total_controls, rejected = 0, 0
    namespace = TRAIN_SEEDS[task] + PROFILE_OFFSETS[profile]
    staged = path.with_suffix(".writing")
    with h5py.File(staged, "w") as file:
        for index in range(first, first + count):
            cross_room = cross_room_case(index, profile)
            mirror_index = index
            if profile in ROOM_ENRICHED_PROFILES:
                mirror_index = 4 * (index // 2) + 2 * (index % 2) + int(cross_room)
            paired = profile not in ("original", "diverse_base") and (index // 8) % 5 != 0
            mirrored = profile in MIRRORED_PROFILES and (mirror_index // 4) % 5 < 3
            for attempt in range(100):
                endpoints = None
                if paired and not mirrored:
                    family_seed = np.random.SeedSequence([namespace, index // 8, int(cross_room), attempt])
                    endpoints = sample_scene("base", family_seed, cross_room)
                scene_seed = np.random.SeedSequence([namespace, index, attempt])
                if profile == "diverse_base":
                    scene = diverse_navigation_scene(namespace, index, cross_room, attempt)
                    motion_seed = np.random.SeedSequence([namespace, index, attempt, 1616])
                elif mirrored:
                    scene = mirrored_obstacles(namespace, mirror_index, cross_room, attempt)
                    motion_seed = np.random.SeedSequence([namespace, mirror_index // 4, int(cross_room), attempt, 1616])
                else:
                    scene = sample_scene(task, scene_seed, cross_room, endpoints=endpoints,
                                         off_route=paired and index % 8 < 6)
                    motion_seed = np.random.SeedSequence([namespace, index, attempt, 1616])
                clearance = 17. if mirrored else 11.
                if not mirrored and profile != "original" and index % 8 < 6:
                    clearance = 18.
                rng = np.random.default_rng(motion_seed)
                if profile in ("focused", *MIRRORED_PROFILES) and not mirrored and index % 8 < 5:
                    close_clearance = approach_keepout(scene, rng)
                    if close_clearance is not None:
                        clearance = close_clearance
                opacity = None
                if profile in ("contrast_bright", "contrast_same_room"):
                    appearance_seed = np.random.SeedSequence([namespace, mirror_index // 4, 1101])
                    opacity = int(np.random.default_rng(appearance_seed).choice([100, 100, 160, 205, 230]))
                appearance = "outline" if profile == "contrast_same_room_outline" else "fill"
                demo = demonstration(ENV, scene, task, rng, clearance, opacity, appearance)
                if demo is not None:
                    break
                rejected += 1
            else:
                raise RuntimeError(f"No successful {task} demonstration for index {index}")
            images, marked, actions = demo
            episode = file.create_group(f"episode_{index:06d}")
            episode.attrs.update(success=True, cross_room=cross_room, sample_index=index, attempt=attempt)
            episode.create_dataset("images", data=images, compression="gzip", compression_opts=1,
                                   chunks=(1, *images.shape[1:]))
            if task != "base":
                episode.create_dataset("own_images", data=marked, compression="gzip", compression_opts=1,
                                       chunks=(1, *marked.shape[1:]))
            episode.create_dataset("actions", data=actions)
            total_controls += len(actions)
    staged.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(shard=path.name, episodes=count, rejected=rejected, controls=total_controls,
                sha256=digest, bytes=path.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--shard-size", type=int, default=32)
    parser.add_argument("--profile", choices=tuple(PROFILE_OFFSETS), default="original")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.episodes < 2 or args.episodes % 2 or args.shard_size < 2 or args.shard_size % 2:
        parser.error("Use positive even episode and shard counts")
    if args.task == "base" and args.profile not in ("original", "diverse_base"):
        parser.error("Paired instruction data are for standalone skill training")
    if args.task != "base" and args.profile == "diverse_base":
        parser.error("Unmarked route variation is for base navigation")
    if args.task != "keepout" and args.profile in ("focused", *MIRRORED_PROFILES):
        parser.error("Focused approach and mirrored obstacle demonstrations are for Keepout")
    destination = args.out / args.task / "train"
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.glob("*.h5")) or any(destination.glob("*.writing")):
        parser.error(f"Choose an empty dataset root for {args.task}")
    jobs = [
        (args.task, destination / f"shard_{first // args.shard_size:05d}.h5",
         first, min(args.shard_size, args.episodes - first), args.profile)
        for first in range(0, args.episodes, args.shard_size)
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker,
                             mp_context=multiprocessing.get_context("fork")) as executor:
        for result in executor.map(collect_shard, jobs):
            print(json.dumps(result), flush=True)
            results.append(result)
    namespace = TRAIN_SEEDS[args.task] + PROFILE_OFFSETS[args.profile]
    cross_room = sum(cross_room_case(index, args.profile) for index in range(args.episodes))
    metadata = dict(task=args.task, train_namespace=namespace, profile=args.profile,
                    episodes=sum(result["episodes"] for result in results),
                    rejected=sum(result["rejected"] for result in results),
                    controls=sum(result["controls"] for result in results),
                    same_room=args.episodes - cross_room, cross_room=cross_room,
                    format="Cube Episodes RGB/actions", files=results)
    (destination.parent / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    main()
