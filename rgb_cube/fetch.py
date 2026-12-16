"""Download and verify the published model weights and compact replay recipes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


def digest(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="all", choices=("all", "models", "recipes"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--from-dir", type=Path, help="Use a local mirror of the release assets")
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("assets.json").read_bytes())
    for asset in spec["assets"]:
        if args.group not in ("all", asset["group"]):
            continue
        path = args.root / asset["group"] / asset["name"]
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.is_file():
            if digest(path) != asset["sha256"]:
                raise SystemExit(f"Existing file fails verification: {path}")
        else:
            staged = path.with_suffix(path.suffix + ".download")
            try:
                with staged.open("wb") as target:
                    if args.from_dir:
                        with (args.from_dir / asset["name"]).open("rb") as source:
                            shutil.copyfileobj(source, target)
                    else:
                        url = spec["download_root"] + "/" + asset["name"]
                        request = urllib.request.Request(url, headers={"User-Agent": "GanExpansion-RGB"})
                        with urllib.request.urlopen(request, timeout=120) as response:
                            shutil.copyfileobj(response, target)
                if staged.stat().st_size != asset["bytes"] or digest(staged) != asset["sha256"]:
                    raise ValueError(f"Release checksum mismatch for {path}")
                staged.replace(path)
            finally:
                if staged.exists():
                    staged.unlink()
        print(path)


if __name__ == "__main__":
    main()
