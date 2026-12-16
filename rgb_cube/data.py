"""Regenerate the released RGB/action training episodes from archived controls."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from multiprocessing import get_context
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tarfile

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

TASKS = ("base", "waypoint", "keepout", "tshape", "pushbox")


def seed_of(shard):
    return int(Path(shard).stem.rsplit("_", 1)[-1])


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def camera_arrays(env, camera, actions, task, marking):
    import numpy as np

    images, own = [], []
    for step, action in enumerate(actions):
        if step % 8 == 0:
            images.append(camera.observe())
            if marking is not None:
                own.append(camera.observe(task, marking))
        if task in ("waypoint", "keepout"):
            from cube_addons.env import step_traced
            step_traced(env, action)
        else:
            env.step(action)
    return np.stack(images), np.stack(own) if own else None


def spatial(scene_seed, task, source, episode, actions, camera, env):
    from cube_addons.geometry import axis_frame
    from cube_addons.probe import case, constraint
    from independent_composition.cube_diverse_demonstrations import independent_spec
    from independent_composition.observation_replay import restore_observation

    scene, style = case(env, scene_seed)
    mirror_source = source == 0 if task == "waypoint" else source in (0, 1, 2)
    if mirror_source:
        marking = independent_spec(scene, style, task, scene_seed)
        if episode.endswith("_1"):
            _, lateral, _, perpendicular, _ = axis_frame(scene["initial_cube"], scene["goal"], marking)
            marking[:2] -= 2 * lateral * perpendicular
        restore_observation(env, scene["initial_state"])
    else:
        marking = constraint(scene, style, task, scene_seed)
    return camera_arrays(env, camera, actions, task, marking)


def objects(scene_seed, episode, actions, camera, env, trace_root):
    import h5py
    import numpy as np
    from visual_object_diagnostic16.rebuild_object_rgb import restore_start
    from visual_object_skills.env import reset

    reset(env, scene_seed)
    stored = trace_root / "traces" / f"{scene_seed}.replay.h5"
    if stored.is_file():
        with h5py.File(stored, "r") as trace:
            entries = trace["episodes"]
            if episode in entries and np.array_equal(entries[episode]["actions"][:], actions):
                key = trace.attrs.get("render_asset_sha256")
                if key:
                    with np.load(trace_root / "render_assets" / f"{key}.npz", allow_pickle=False) as assets:
                        for item in assets.files:
                            getattr(env._model, item)[:] = assets[item]
                snapshot = entries[episode].attrs["initial_snapshot_id"]
                restore_start(env, trace["initial_snapshots"][str(snapshot)])
    return camera_arrays(env, camera, actions, "tshape", None)


def replay(job):
    import h5py
    import torch
    from cube.cube_gan.env import close_env
    from visual_cube.render import Cameras
    from visual_data_consolidation.build import episode_content

    task, root, destination, row, examples = job
    torch.set_num_threads(1)
    seed = seed_of(row["source_file"])
    if task == "tshape":
        from visual_object_skills.env import ObjectEnv
        env = ObjectEnv(task, 256)
    else:
        from cube_addons.env import make_env
        env = make_env(256)
    path = destination / row["shard"]
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".writing")
    checks = []
    camera = Cameras(env, 256, single_sample=True)
    try:
        with h5py.File(root / "actions.h5", "r") as saved, h5py.File(staged, "w") as result:
            shard = saved[row["shard"]]
            for info in examples:
                name = info["episode"]
                actions = shard[name]["actions"][:]
                if task == "tshape":
                    images, own = objects(seed, name, actions, camera, env, root)
                else:
                    images, own = spatial(seed, task, row["source"], name, actions, camera, env)
                entry = result.create_group(name)
                entry.attrs["success"] = True
                entry.attrs["supervise_from"] = info["supervise_from"]
                entry.attrs["supervise_until"] = info["supervise_until"]
                entry.create_dataset("images", data=images, compression="gzip", compression_opts=1,
                                     chunks=(1, *images.shape[1:]))
                if own is None:
                    entry["own_images"] = entry["images"]
                else:
                    entry.create_dataset("own_images", data=own, compression="gzip", compression_opts=1,
                                         chunks=(1, *own.shape[1:]))
                entry.create_dataset("actions", data=actions)
                begin, end, digest = episode_content(entry, (2, 3, 256, 256), 5, "teacher")
                if (begin, end) != (info["supervise_from"], info["supervise_until"]):
                    raise ValueError(f"Changed action supervision in {row['shard']}:{name}")
                checks.append(dict(episode=name, fingerprint=digest, match=digest == info["fingerprint"]))
        staged.replace(path)
    finally:
        camera.close()
        close_env(env)
    return dict(shard=row["shard"], sha256=file_sha(path), historical_sha256=row["shard_sha256"],
                episodes=checks)


def manifest_replay(task, root, out, workers, limit, strict):
    original = json.loads((root / "historical_manifest.json").read_bytes())
    examples = defaultdict(list)
    for episode in original["episodes"]:
        examples[episode["shard"]].append(episode)
    selected = [row for row in original["shards"] if row["shard"] in examples]
    if limit is not None:
        selected = selected[:limit]
    jobs = [(task, root, out, row, examples[row["shard"]]) for row in selected]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(replay, jobs))
    fingerprints = {(row["shard"], entry["episode"]): entry
                    for row in results for entry in row["episodes"]}
    changed = sum(not entry["match"] for entry in fingerprints.values())
    selected_names = {row["shard"] for row in results}
    matching = {row["shard"]: row["sha256"] for row in results}
    report = dict(task=task, episodes=len(fingerprints), files=len(results), historical_rgb_fingerprint_matches=len(fingerprints)-changed,
                  byte_identical_shards=sum(row["sha256"] == row["historical_sha256"] for row in results),
                  full=limit is None, controls_from_original_training_episodes=True)
    write_json(out / "REPLAY_REPORT.json", report)
    print(json.dumps(report, indent=2))
    if strict and changed:
        raise SystemExit("RGB fingerprints differ from the archived training run. See REPLAY_REPORT.json.")
    original["episodes"] = [dict(row, fingerprint=fingerprints[(row["shard"], row["episode"])]["fingerprint"])
                            for row in original["episodes"] if row["shard"] in selected_names]
    original["shards"] = [dict(row, shard_sha256=matching[row["shard"]]) for row in original["shards"]
                          if row["shard"] in selected_names]
    original["training_partitions"] = {"teacher": len(fingerprints)}
    original["replay"] = report
    write_json(out / "MANIFEST.json", original)


def extract(path, target):
    with tarfile.open(path) as archive:
        archive.extractall(target, filter="data")


def base_replay(root, out, workers, limit):
    from visual_cube16.replay_capacity_base import main as original_main, render

    if limit is None:
        sys.argv = ["replay_capacity_base", "--source", str(root), "--output", str(out),
                    "--workers", str(workers)]
        original_main()
        return
    files = sorted((root / "metadata/base/train").glob("*.json"))[:limit]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(render, [(root, out / "data", p.with_suffix(".h5").name) for p in files]))
    write_json(out / "SMOKE_REPORT.json", rows)


def pushbox_replay(root, out, workers, limit):
    from visual_object_diagnostic16.replay_capacity_objects import main as original_main, render

    source = out / ".replay_source"
    (source / "pushbox").mkdir(parents=True)
    (source / "precision").mkdir()
    extract(root / "training_replay_480.tar.gz", source / "pushbox")
    extract(root / "push_terminal_precision_trajectories.tar.gz", source / "precision")
    if limit is None:
        raw = out / ".rendered"
        sys.argv = ["replay_capacity_objects", "--task", "pushbox", "--source", str(source), "--output",
                    str(raw), "--workers", str(workers)]
        original_main()
    else:
        raw = out / ".rendered"
        updates = source / "precision"
        scenes = sorted(json.loads((updates / "RECORDS.json").read_bytes()), key=lambda row: row["seed"])[:limit]
        jobs = [(source/"pushbox"/"replay"/"pushbox"/f"{scene['seed']}.replay.h5",
                 source/"pushbox", raw, updates, scene) for scene in scenes]
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            write_json(out / "SMOKE_REPORT.json", list(pool.map(render, jobs)))
    report = normalize_pushbox(root, raw, out)
    if limit is None and not report["full"]:
        raise ValueError(f"Expected the complete PushBox corpus; found {report['episodes']} episodes")
    shutil.rmtree(source)
    shutil.rmtree(raw)


def normalize_pushbox(root, raw, out):
    import h5py
    from visual_data_consolidation.build import episode_content

    historical = json.loads((root / "historical_manifest.json").read_bytes())
    examples = defaultdict(list)
    for episode in historical["episodes"]:
        examples[episode["shard"]].append(episode)
    rows = []
    for item in historical["shards"]:
        if item["shard"] not in examples:
            continue
        source = raw / "data/pushbox/train" / item["source_file"]
        if not source.is_file():
            continue
        path = out / item["shard"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(source, "r") as old, h5py.File(path, "w") as new:
            for row in examples[item["shard"]]:
                name = row["episode"]
                assert old[name].attrs["success"]
                group = new.create_group(name)
                group.attrs["success"] = True
                group.attrs["supervise_from"] = row["supervise_from"]
                group.attrs["supervise_until"] = row["supervise_until"]
                old.copy(old[name]["images"], group, name="images")
                group["own_images"] = group["images"]
                old.copy(old[name]["actions"], group, name="actions")
                _start, _end, fp = episode_content(group, (2, 3, 256, 256), 5, "teacher")
                row["replay_matches_historical"] = fp == row["fingerprint"]
                row["fingerprint"] = fp
                rows.append(row)
        item["shard_sha256"] = file_sha(path)
    names = {row["shard"] for row in rows}
    report = {"episodes": len(rows), "historical_rgb_fingerprint_matches":
              sum(row["replay_matches_historical"] for row in rows), "full": len(rows) == 1822}
    write_json(out / "REPLAY_REPORT.json", report)
    historical.update(episodes=rows, shards=[row for row in historical["shards"] if row["shard"] in names],
                      training_partitions={"teacher": len(rows)}, replay=report)
    write_json(out / "MANIFEST.json", historical)
    return report


def resume_pushbox(recipe, out):
    root, raw = out / ".recipe", out / ".rendered"
    status = json.loads((raw / "REPLAY_STATUS.json").read_text())
    if not status.get("complete") or status.get("demonstrations") != {"pushbox": 1822}:
        raise ValueError("PushBox can resume export once all 480 scenes were rendered")
    with tarfile.open(recipe) as archive:
        expected = archive.extractfile("historical_manifest.json").read()
    if expected != (root / "historical_manifest.json").read_bytes():
        raise ValueError("The completed replay was built with a different recipe")
    report = normalize_pushbox(root, raw, out)
    if not report["full"]:
        raise ValueError(f"Expected 1,822 PushBox training episodes, found {report['episodes']}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--recipe", type=Path, help="Override the default recipe asset under recipes/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Render a prefix of shards for a small smoke test")
    parser.add_argument("--require-original-rgb", action="store_true", help="Fail when a released RGB fingerprint differs")
    parser.add_argument("--resume", action="store_true", help="Retry export after a completed PushBox render")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if args.require_original_rgb and args.task == "base":
        parser.error("Full historical RGB fingerprints are unavailable for base demonstrations")
    recipe = args.recipe or Path("recipes") / f"{args.task}-replay.tar.gz"
    root = args.out / ".recipe"
    if args.resume:
        if args.task != "pushbox" or args.limit is not None:
            parser.error("--resume applies to a completed full PushBox render")
        report = resume_pushbox(recipe, args.out)
        if args.require_original_rgb and report["episodes"] != report["historical_rgb_fingerprint_matches"]:
            raise SystemExit("PushBox RGB fingerprints differ from the archived training run")
        shutil.rmtree(args.out / ".replay_source")
        shutil.rmtree(args.out / ".rendered")
        shutil.rmtree(root)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    root.mkdir()
    extract(recipe, root)
    if args.task == "base":
        base_replay(root, args.out, args.workers, args.limit)
    elif args.task == "pushbox":
        pushbox_replay(root, args.out, args.workers, args.limit)
        if args.require_original_rgb:
            report = json.loads((args.out / "REPLAY_REPORT.json").read_bytes())
            if report["historical_rgb_fingerprint_matches"] != report["episodes"]:
                raise SystemExit("PushBox RGB fingerprints differ from the archived training run")
    else:
        manifest_replay(args.task, root, args.out, args.workers, args.limit, args.require_original_rgb)
    shutil.rmtree(root)


if __name__ == "__main__":
    main()
