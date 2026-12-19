"""Restore the verified per-shard Base replay bundle into the trainer layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path


def restore(job):
    root, out, row = job
    name = Path(row['source']).name
    source = root / 'base' / 'train' / (name + '.vcb')
    target = out / 'base' / 'train' / name
    with source.open('rb') as reader:
        if hashlib.file_digest(reader, 'sha256').hexdigest() != row['archive_sha256']:
            raise ValueError(f'Encoded shard digest mismatch: {source}')
    spec = importlib.util.spec_from_file_location('restore_source_codec', root / 'restore_codec.py')
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    pixels, meta = codec.restore_bytes(source)
    if meta['original_sha256'] != row['original_sha256']:
        raise ValueError(f'Restored Base shard digest mismatch: {source}')
    if target.exists():
        raise FileExistsError(target)
    stage = target.with_suffix('.restoring')
    stage.write_bytes(pixels)
    stage.replace(target)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpacked', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Restore only this many for a checksum smoke test')
    args = parser.parse_args()
    bundle = json.loads((args.unpacked / 'PACK_MANIFEST.json').read_text())
    if len(bundle['shards']) != 2000 or not bundle['original_hdf5_bytes_verified']:
        raise ValueError('Incomplete Base replay bundle')
    (args.out / 'base' / 'train').mkdir(parents=True, exist_ok=False)
    jobs = [(args.unpacked, args.out, row) for row in bundle['shards'][:args.limit]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(restore, jobs), start=1):
            if count % 100 == 0 or count == len(jobs):
                print(f'Byte-verified Base replay shards {count}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
