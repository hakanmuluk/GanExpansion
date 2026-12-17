"""Download and verify the public TwoRoom checkpoints and test cases."""
import argparse
from http.client import IncompleteRead
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rgb_cube.fetch import digest


def download(url, path, asset):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as target:
            staged = Path(target.name)
            request = Request(url, headers={"User-Agent": "GanExpansion-TwoRoom"})
            with urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, target)
        verify(staged, asset)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def verify(path, asset):
    if path.stat().st_size != asset["bytes"] or digest(path) != asset["sha256"]:
        raise ValueError(f"TwoRoom release checksum mismatch for {asset['name']}: {path}")


def fetch_asset(url, path, asset):
    for attempt in range(1, 4):
        try:
            download(url, path, asset)
            return
        except HTTPError as error:
            transient = error.code in (408, 429, 500, 502, 503, 504)
            if attempt == 3 or not transient:
                raise
        except (ConnectionError, IncompleteRead, TimeoutError, URLError):
            if attempt == 3:
                raise
        print(f"Retrying {asset['name']} after a network error", file=sys.stderr)
        time.sleep(2 * attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="all", choices=("all", "models", "teacher", "cases"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf-8"))
    for asset in spec["assets"]:
        if args.group not in ("all", asset["group"]):
            continue
        path = args.root / asset["path"]
        if path.exists():
            verify(path, asset)
        else:
            fetch_asset(f"{spec['download_root']}/{asset['name']}", path, asset)
        print(path)


if __name__ == "__main__":
    main()
