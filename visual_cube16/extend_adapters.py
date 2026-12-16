"""Run one Cube adapter role at common budgets using the existing trainer.

Run each role on a separate host with its complete verified TRAIN corpus.
The status lives with the run. Completed milestone resumes are immutable.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def item_digest(items):
    encoded = json.dumps(items, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "output", "base", "data", "grid", "resume"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--task", choices=("keepout", "waypoint"), required=True)
    parser.add_argument("--transport-labels", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    role = protocol["roles"][args.task]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, protocol, role)


def run(args, protocol, role):
    import torch
    from visual_cube16.dataset import Episodes, SkillGridEpisodes
    from visual_latent16.models import load_base, load_skill

    torch.set_num_threads(1)
    output = args.output
    status_file = output / "STATUS.json"
    protocol_sha = sha256(args.protocol)
    if status_file.exists():
        status = json.loads(status_file.read_text())
        assert status["protocol_sha256"] == protocol_sha and status["task"] == args.task
        if status["complete"]:
            return
        # Trainers inherit the lock through subprocess pass_fds only when
        # explicitly passed. A prior child may outlive an interrupted parent.
        previous_pid = status.get("child_pid")
        if previous_pid and Path(f"/proc/{previous_pid}/cmdline").exists():
            command = Path(f"/proc/{previous_pid}/cmdline").read_bytes()
            assert str(output).encode() not in command, "Previous child still runs"
    else:
        status = {"protocol_sha256": protocol_sha, "task": args.task,
                  "milestones": {}, "complete": False}

    def save(stage, **fields):
        status.update(stage=stage, updated_at=time.time(), pid=os.getpid(), **fields)
        write_json(status_file, status)

    save("verify_inputs", child_pid=None, error=None)
    source = Path(__file__).resolve().parents[1]
    for name, expected in protocol["trainer_sources"].items():
        assert sha256(source / name) == expected, name
    assert sha256(args.base) == protocol["base_sha256"]
    assert sha256(args.resume) == role["resume_sha256"]
    assert (args.transport_labels is not None) == (args.task == "keepout")
    dataset = Episodes(args.data, args.task, args.transport_labels)
    grid = SkillGridEpisodes(args.grid, args.task)
    assert len(dataset) == role["main_episodes"] and len(grid) == role["grid_queries"]
    assert dataset.image_size == grid.image_size == 256
    assert item_digest([[p.name, group] for p, group in dataset.items]) == role["main_order_sha256"]
    assert item_digest([[p.name, int(q), int(n)] for p, q, n in grid.items]) == role["grid_order_sha256"]
    base, _ = load_base(args.base, "cpu")
    original = torch.load(args.resume, map_location="cpu", weights_only=False)
    assert original["task"] == args.task and original["step"] == protocol["initial_step"]
    assert original["info"]["frozen_reference"] == protocol["frozen_reference"]
    assert original["info"]["training_recipe"] == protocol["recipe"]
    assert len(original["batches"]["permutation"]) == len(dataset)
    assert len(original["grid_batches"]["permutation"]) == len(grid)
    for key, value in protocol["same_optimizer_settings"].items():
        assert original["info"]["args"][key] == value, key
    assert original["info"]["args"]["seed"] == role["seed"]
    del original, dataset, grid, base
    if args.verify_only:
        save("verified", child_pid=None)
        return

    def launch(stage, module, options):
        command = [sys.executable, "-u", "-m", module, *map(str, options)]
        with (output / f"{stage}.log").open("a") as log:
            process = subprocess.Popen(command, cwd=source, stdout=log, stderr=subprocess.STDOUT)
            save(stage, child_pid=process.pid, command=command)
            result = process.wait()
        save(stage, child_pid=None, returncode=result)
        if result:
            raise subprocess.CalledProcessError(result, command)

    folder = output / "training"
    folder.mkdir(exist_ok=True)
    checkpoint = args.resume.resolve()
    try:
        for step in protocol["budgets"]:
            inference = folder / f"step_{step:06d}.pt"
            full = folder / f"training_{step:06d}.pt"
            latest = folder / "latest.pt"
            if not full.exists():
                last_step = protocol["initial_step"]
                if latest.exists():
                    state = torch.load(latest, map_location="cpu", weights_only=False)
                    assert state["task"] == args.task and state["info"]["frozen_reference"] == protocol["frozen_reference"]
                    assert state["step"] <= step
                    last_step = state["step"]
                    checkpoint = latest.resolve()
                    del state
                if last_step < step:
                    options = ["--task", args.task, "--base", args.base.resolve(), "--data", args.data.resolve(),
                               "--skill-grid", args.grid.resolve(), "--run", folder.resolve(),
                               "--resume", checkpoint, "--steps", step, "--seed", role["seed"], "--save-every", 500]
                    for key, value in protocol["same_optimizer_settings"].items():
                        options += [f"--{key.replace('_', '-')}", value]
                    if args.transport_labels:
                        options += ["--transport-labels", args.transport_labels.resolve()]
                    launch(f"train_{step}", "visual_cube16.train_posterior_sample", options)
                assert inference.is_file() and latest.is_file()
                base, _ = load_base(args.base, "cpu")
                skill, model = load_skill(inference, base, "cpu")
                assert model["step"] == step and model["task"] == args.task
                full_state = torch.load(latest, map_location="cpu", weights_only=False)
                assert full_state["step"] == step
                assert all(torch.equal(value, full_state["model"][key]) for key, value in model["model"].items())
                skill.assert_frozen()
                del base, skill, model, full_state
                # Future saves atomically replace latest; this link retains the complete milestone.
                os.link(latest, full)
            checkpoint = full.resolve()
            milestone = {"inference": str(inference), "inference_sha256": sha256(inference),
                         "resume": str(full), "resume_sha256": sha256(full)}
            status["milestones"][str(step)] = milestone
            save("milestone_saved")
            evaluation = output / f"dev_{step:06d}"
            summary = evaluation / "summary.json"
            if not summary.exists():
                if evaluation.exists():
                    evaluation.rename(evaluation.with_name(f"{evaluation.name}_partial_{time.time_ns()}"))
                launch(f"dev_{step}", "visual_cube16.evaluate", [
                    "--base", args.base.resolve(), f"--{args.task}", inference.resolve(),
                    "--case", args.task, "--out", evaluation.resolve(), "--contexts", 16,
                    "--codes", 4, "--seed", 241, "--split", "val", "--workers", 2, "--steps", 0])
            score = json.loads(summary.read_text())
            records = json.loads((evaluation / "records.json").read_text())
            assert len(records) == score["episodes"] == 64
            assert len({(r["context"], r["code_index"]) for r in records}) == 64
            assert sum(bool(r["success"]) for r in records) == score["successes"]
            milestone["development"] = score
            milestone["records_sha256"] = sha256(evaluation / "records.json")
            save("milestone_evaluated")
        save("complete", complete=True)
    except BaseException as error:
        save("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
