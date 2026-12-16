"""Restore a separate RGB training corpus from verified native action traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import mujoco
import numpy as np
import torch

from cube.cube_gan.env import close_env, restore, snapshot
from visual_cube.render import Cameras
from visual_object_skills.audit import TransportAudit
from visual_object_skills.env import ObjectEnv, metrics, reset
from visual_object_skills.replay_store import frame_hashes, render_backend
from .texture_restoration import ASSET_KEY, ASSET_SHA, checked


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def restore_start(env, initial):
    state = checked(initial["integration"])
    for key, dataset in initial["model"].items():
        getattr(env._model, key)[:] = checked(dataset)
    restore(env, state)
    mujoco.mj_setState(env._model, env._data, state, int(initial.attrs["integration_state_spec"]))
    for key, dataset in initial["data"].items():
        getattr(env._data, key)[:] = checked(dataset)
    env._prev_qpos = checked(initial["prev_qpos"])
    env._prev_qvel = checked(initial["prev_qvel"])
    env._reset_next_step = False
    assert np.array_equal(snapshot(env), state)
    return env.get_reset_info()


def replay_episode(env, camera, group, info, exact, replacement=None):
    transport = TransportAudit(env, info)
    if replacement is None:
        actions = checked(group["actions"])
        historical = checked(group["rgb_sha256"])
    else:
        assert exact is None and group.attrs["success"]
        actions, historical = replacement, None
    frames = []
    stable = stem = supported = airborne = max_airborne = 0
    max_height = float(info["privileged/block_0_pos"][2])
    max_bottom = -1.0
    backend = None
    for step, action in enumerate(actions):
        if step % 8 == 0:
            frames.append(camera.observe())
            if step == 0:
                backend = render_backend()
                assert "nvidia" in backend["vendor"].lower(), backend
        _, _, _, _, info = env.step(action)
        value = metrics(env, info)
        transport.update(info, value)
        stable = stable + 1 if value["success"] else 0
        stem += value["stem_bilateral"]
        supported += value["supported_grasp"]
        airborne = airborne + 1 if not value["table_contact"] and value["bottom_clearance"] > .001 else 0
        max_airborne = max(max_airborne, airborne)
        max_height = max(max_height, value["z"])
        max_bottom = max(max_bottom, value["bottom_clearance"])
    frames = np.stack(frames)
    candidates = np.stack([frame_hashes(frame) for frame in frames])
    if historical is not None:
        assert historical.shape == candidates.shape
    if env.object_task == "tshape":
        replayed_success = stable >= 10 and max_height > .10 and stem >= 3 and transport.satisfied()
    else:
        replayed_success = (stable >= 10 and max_height < .065 and max_bottom < .005
                            and max_airborne <= 2 and supported == 0 and value["table_contact"])
    proof = {"controls": len(actions), "exact_camera_frames": int((historical == candidates).sum()) if historical is not None else 0,
             "camera_frames": candidates.size, "historical_success": bool(group.attrs["success"]),
             "replayed_success": bool(replayed_success), "renderer": backend["renderer"]}
    if exact is not None:
        assert np.array_equal(exact["actions"][:], actions)
        old = exact["images"][:]
        assert np.array_equal(np.stack([frame_hashes(frame) for frame in old]), historical)
        assert old.shape == frames.shape
        delta = np.abs(old.astype(np.int16) - frames.astype(np.int16))
        proof["max_RGB_lsb_over_compared_frames"] = int(delta.max())
        proof["compared_RGB_channels"] = delta.size
        proof["changed_RGB_channels"] = int(np.count_nonzero(delta))
    return frames, actions, proof


def rebuild(trace_path, expected_sha, asset, exact_roots, output, receipts, overrides=None):
    torch.set_num_threads(1)
    overrides = {} if overrides is None else overrides
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == expected_sha
    with h5py.File(trace_path, "r") as trace:
        assert trace.attrs["complete"] and trace.attrs["not_a_neural_input"]
        task, seed = trace.attrs["task"], int(trace.attrs["reset_seed"])
        assert trace.attrs["size"] == 256
        link = trace.attrs.get("render_asset_sha256")
        assert link == ASSET_KEY or (link is None and task == "tshape" and seed == 1300001)
        destination = output / task / "train" / f"{seed}.h5"
        receipt = receipts / task / f"{seed}.json"
        if receipt.exists():
            proven = json.loads(receipt.read_text())
            assert proven["source_sha256"] == expected_sha
            assert hashlib.sha256(destination.read_bytes()).hexdigest() == proven["rebuilt_sha256"]
            assert proven.get("precision_replacement_episodes", 0) == len(overrides)
            return proven

        destination.parent.mkdir(parents=True, exist_ok=True)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        work = destination.with_suffix(".writing.h5")
        originals = (root / task / "train" / destination.name for root in exact_roots)
        original = next((path for path in originals if path.is_file()), None)
        exact = h5py.File(original, "r") if original is not None else None
        env = ObjectEnv(task, 256)
        camera = Cameras(env, 256)
        try:
            reset(env, seed)
            with np.load(asset, allow_pickle=False) as texture:
                for key in texture.files:
                    getattr(env._model, key)[:] = texture[key]
            records = []
            assert set(overrides) <= set(trace["episodes"])
            with h5py.File(work, "w") as target:
                target.attrs.update(format="visual_object_unlabelled_v1", task=task, size=256, seed=seed,
                                    execute=8, policy_observations="RGB only", teacher_revision=trace.attrs["teacher_revision"],
                                    provenance="rerendered_native_action_trace")
                for name, group in trace["episodes"].items():
                    initial = trace["initial_snapshots"][str(group.attrs["initial_snapshot_id"])]
                    frames, actions, row = replay_episode(env, camera, group, restore_start(env, initial),
                                                          exact[name] if exact else None, overrides.get(name))
                    rows = target.create_group(name)
                    rows.attrs.update(success=bool(group.attrs["success"]), length=len(actions))
                    rows.create_dataset("images", data=frames, compression="gzip", compression_opts=1,
                                        chunks=(1, *frames.shape[1:]))
                    rows["own_images"] = rows["images"]
                    rows.create_dataset("actions", data=actions)
                    records.append({"group": name, **row})
            work.replace(destination)
        finally:
            if exact is not None:
                exact.close()
            camera.close()
            close_env(env)
    result = {"task": task, "seed": seed, "source_sha256": expected_sha, "render_asset_linked": link is not None,
              "rebuilt_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "episodes": records,
              "original_outcomes_match": all(row["historical_success"] == row["replayed_success"] for row in records)}
    if overrides:
        result["precision_replacement_episodes"] = len(overrides)
    write_json(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace-root", "asset", "output", "receipts"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exact-root", type=Path, action="append", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    assert hashlib.sha256(args.asset.read_bytes()).hexdigest() == ASSET_SHA
    manifest = json.loads((args.trace_root / "SOURCE_MANIFEST.json").read_text())
    assert len(manifest) == 320
    files = [(args.trace_root / relative, sha) for relative, sha in sorted(manifest.items())]
    if args.pilot:
        seeds = {"1300001.replay.h5", "1300002.replay.h5", "1200001.replay.h5", "1200002.replay.h5"}
        files = [(path, sha) for path, sha in files if path.name in seeds]
        assert len(files) == 4
    args.receipts.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(rebuild, path, sha, args.asset, args.exact_root, args.output, args.receipts): path
                for path, sha in files}
        for future in as_completed(jobs):
            try:
                records.append(future.result())
            except Exception as error:
                failures.append({"file": str(jobs[future]), "error": repr(error)})
            count = len(records) + len(failures)
            if count % 8 == 0 or count == len(files):
                write_json(args.receipts / "PROGRESS.json", {"replayed": len(records), "failures": failures,
                                                           "requested": len(files)})
    groups = [ep for file in records for ep in file["episodes"]]
    compared = [ep["max_RGB_lsb_over_compared_frames"] for ep in groups if "max_RGB_lsb_over_compared_frames" in ep]
    result = {"complete": len(records) == len(files) and not failures,
              "validated_for_separate_replay_training": (len(records) == len(files) and not failures
                                                           and all(r["original_outcomes_match"] for r in records)
                                                           and bool(compared) and max(compared) <= 1),
              "files": len(records), "episodes": len(groups), "failures": failures,
              "physical_outcome_disagreements": sum(not r["original_outcomes_match"] for r in records),
              "exact_camera_frames": sum(r["exact_camera_frames"] for r in groups),
              "camera_frames": sum(r["camera_frames"] for r in groups),
              "episodes_compared_with_original_RGB": len(compared),
              "maximum_pixel_difference_over_compared_episodes_only": max(compared, default=None),
              "all_actions_sha_verified": True, "full_corpus_pixel_error_bound": None}
    write_json(args.receipts / "DONE.json", result)
    print(json.dumps(result), flush=True)
    assert result["validated_for_separate_replay_training"]


if __name__ == "__main__":
    main()
