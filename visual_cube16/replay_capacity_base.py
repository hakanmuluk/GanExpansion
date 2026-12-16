"""Rebuild one common, verified Cube base corpus from archived training controls."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

from .extend_adapters import sha256, write_json


FILES = 2000
SUCCESSFUL_EPISODES = 7860


def render(job, task="base"):
    from .preservation import replay_from_traces

    source, data, filename = job
    relative = Path(task) / "train" / filename
    path = data / relative
    proof = path.with_suffix(".REPLAY.json")
    if path.is_file() and not proof.is_file():
        path.rename(path.with_name(f"{path.name}.unverified_{time.time_ns()}"))
    if not path.is_file():
        sys.argv = ["replay_from_traces", "--trace-dir", str(source), "--relative", str(relative), "--out", str(path)]
        with (data.parent / f"workers_{os.getpid()}.log").open("a") as log, redirect_stdout(log), redirect_stderr(log):
            replay_from_traces.main()
    report = json.loads(proof.read_text())
    original = json.loads((source / "metadata" / relative.with_suffix(".json")).read_text())
    assert "nvidia" in report["GL"]["vendor"].lower() and report["no_latent_labels_in_policy_HDF"]
    assert len(report["records"]) == len(original["episodes"])
    assert all(row["actions_bitwise_equal"] for row in report["records"])
    return {"file": filename, "sha256": sha256(path), "episodes": len(report["records"]),
            "successes": sum(bool(row["attrs"]["success"]) for row in original["episodes"]),
            "first_rgb_matches": sum(row["RGB"]["images"]["first_frame_SHA_equal"] for row in report["records"]),
            "last_rgb_matches": sum(row["RGB"]["images"]["last_frame_SHA_equal"] for row in report["records"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if os.environ.get("MUJOCO_GL") != "egl":
        parser.error("Use MUJOCO_GL=egl on the NVIDIA worker")
    vendor = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")
    if vendor and not all(Path(name).is_file() for name in vendor.split(":")):
        parser.error("__EGL_VENDOR_LIBRARY_FILENAMES contains a missing file")
    metadata = sorted((args.source / "metadata/base/train").glob("*.json"))
    assert len(metadata) == FILES
    args.output.mkdir(exist_ok=True)
    data = args.output / "data"
    rows = []
    started = time.monotonic()
    status = args.output / "REPLAY_STATUS.json"

    def publish(stage, **details):
        write_json(status, {"stage": stage, "pid": os.getpid(), "total_files": FILES, "completed_files": len(rows),
                            "held_test_used": False, "seconds": time.monotonic() - started, **details})

    try:
        publish("render_rgb")
        jobs = ((args.source, data, item.with_suffix(".h5").name) for item in metadata)
        with get_context("spawn").Pool(args.workers) as pool:
            for item in pool.imap_unordered(render, jobs):
                rows.append(item)
                if len(rows) % 10 == 0:
                    publish("render_rgb")
        rows.sort(key=lambda row: row["file"])
        assert len(rows) == len({row["file"] for row in rows}) == FILES
        assert sum(row["successes"] for row in rows) == SUCCESSFUL_EPISODES
        assert {p.name for p in (data / "base/train").glob("*.h5")} == {r["file"] for r in rows}
        report = {"complete": True, "files": rows, "source_actions_exactly_verified": True,
                  "rgb_rerendered_on_nvidia": True, "all_interior_rgb_bytes_claimed_exact": False,
                  "historical_feedback_rgb_included": False, "data_episodes": SUCCESSFUL_EPISODES, "held_test_used": False}
        manifest = args.output / "CORPUS.json"
        write_json(manifest, report)
        publish("complete", complete=True, manifest_sha256=sha256(manifest), successful_episodes=SUCCESSFUL_EPISODES)
    except Exception as exc:
        publish("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
