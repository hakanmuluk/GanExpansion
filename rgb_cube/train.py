"""Train the published RGB Cube base or a fresh standalone skill adapter."""
import argparse
from pathlib import Path
import sys

from .benchmark import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Output directory from rgb_cube.data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("models/base.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch", type=int, default=8, help="The published training batch was 8")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.task == "base":
        from visual_cube16.train_base_width import main as fit

        data = args.data / "data"
        steps, every, seed = args.steps or 4000, 500, 42
        options = ["--action-width", "768", "--wide-base-vision"]
    else:
        from visual_cube16.train_posterior_sample import main as fit

        if not args.base.is_file():
            parser.error("Download the frozen base with python -m rgb_cube.fetch models")
        data = args.data / "teacher"
        selected = {"waypoint": (3000, 3000, 44, 32), "keepout": (4500, 1500, 43, 64),
                    "tshape": (24000, 1500, 43, 64), "pushbox": (24000, 3000, 43, 64)}
        steps, every, seed, rank = selected[args.task]
        steps = args.steps or steps
        options = ["--base", str(args.base), "--replace-base-latent", "--cache-frozen-visual",
                   "--adapter-rank", str(rank), "--shared-skill-recipe"]
    if not any((data / args.task / "train").glob("*.h5")):
        parser.error(f"No rendered HDF5 shards under {data / args.task / 'train'}")
    sys.argv = [sys.argv[0], "--task", args.task, "--data", str(data), "--run", str(args.out),
                "--steps", str(steps), "--save-every", str(min(every, steps)), "--seed", str(seed),
                "--batch", str(args.batch), "--device", args.device, *options]
    fit()


if __name__ == "__main__":
    main()
