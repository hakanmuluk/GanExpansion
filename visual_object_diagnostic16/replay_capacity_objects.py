"""Build shared T-shape and precision PushBox RGB corpora for the capacity comparison."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

from .rebuild_object_rgb import rebuild, write_json
from .texture_restoration import ASSET_KEY, ASSET_SHA


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render(job):
    import h5py

    trace, collection, output, updates, scene = job
    asset = collection / "replay/render_assets" / f"{ASSET_KEY}.npz"
    assert sha(asset) == ASSET_SHA
    expected = sha(trace)
    overrides = {}
    if scene is not None:
        assert scene["native_trace_sha256"] == expected
        file = updates / "actions" / scene["action_file"]
        assert sha(file) == scene["action_file_sha256"]
        expected_overrides = {item["group"]: item["replacement"] for item in scene["episodes"] if "replacement" in item}
        with h5py.File(file) as data:
            assert set(data) == set(expected_overrides)
            assert data.attrs["source_native_trace_sha256"] == expected
            for name, proof in expected_overrides.items():
                value = data[name]["actions"][:]
                assert hashlib.sha256(value.tobytes()).hexdigest() == proof["new_action_sha256"]
                overrides[name] = value
        assert len(overrides) == scene["replacement_successes"]
    result = rebuild(trace, expected, asset, (), output / "data", output / "receipts", overrides=overrides)
    assert result["original_outcomes_match"]
    return {"task": result["task"], "seed": result["seed"], "sha256": result["rebuilt_sha256"],
            "successful_demos": sum(row["replayed_success"] for row in result["episodes"]),
            "precision_replacement_episodes": result.get("precision_replacement_episodes", 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--task", choices=("tshape", "pushbox"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    now = time.time()
    status = args.output / "REPLAY_STATUS.json"
    seen = []
    cohorts = [("tshape_wide", "tshape", 8500401, 480), ("tshape_large", "tshape", 8502001, 640),
               ("pushbox", "pushbox", 8501001, 480)]
    if args.task:
        cohorts = [cohort for cohort in cohorts if cohort[1] == args.task]
    total_scenes = sum(cohort[3] for cohort in cohorts)

    def publish(stage, **extra):
        write_json(status, {"stage": stage, "scenes_ready": len(seen), "total_scenes": total_scenes,
                            "seconds": time.time() - now, "held_test_used": False, **extra})

    try:
        precision = args.source / "precision"
        scenes = {}
        if args.task != "tshape":
            original = json.loads((precision / "RESULT.json").read_text())
            assert original["complete"] and not original["held_test_used"] and original["precision_demonstrations"] == 1779
            scenes = {row["seed"]: row for row in json.loads((precision / "RECORDS.json").read_text())}
            assert set(scenes) == set(range(8501001, 8501481))
        jobs = []
        for name, task, first, count in cohorts:
            cohort = args.source / name
            directory = cohort / "replay" / task
            assert {p.name for p in directory.glob("*.replay.h5")} == {f"{i}.replay.h5" for i in range(first, first + count)}
            jobs.extend((directory / f"{seed}.replay.h5", cohort, args.output, precision,
                         scenes[seed] if task == "pushbox" else None) for seed in range(first, first + count))
        assert len(jobs) == total_scenes
        publish("rerender_rgb")
        with get_context("spawn").Pool(args.workers) as pool:
            for row in pool.imap_unordered(render, jobs):
                seen.append(row)
                if len(seen) % 10 == 0:
                    publish("rerender_rgb")
        expected = {"tshape": 4480, "pushbox": 1822}
        if args.task:
            expected = {args.task: expected[args.task]}
        counts = {task: sum(row["successful_demos"] for row in seen if row["task"] == task) for task in expected}
        assert counts == expected
        precise = 1779 if "pushbox" in expected else 0
        assert sum(row["precision_replacement_episodes"] for row in seen) == precise
        for task in counts:
            files = [{"file": f"{row['seed']}.h5", "sha256": row["sha256"]} for row in sorted(seen, key=lambda item: item["seed"])
                     if row["task"] == task]
            write_json(args.output / f"{task}_manifest.json", files)
        write_json(args.output / "CORPUS.json", {"complete": True, "demonstrations": counts, "precise_push_demonstrations": precise,
                    "rgb_rerendered_on_nvidia": True, "exact_original_or_archived_precision_controls": True,
                    "held_test_used": False})
        publish("complete", complete=True, demonstrations=counts)
    except Exception as error:
        publish("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
