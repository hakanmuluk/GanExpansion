"""Fetch the frozen study inputs, deterministic weights, and raw traces."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import NamedTemporaryFile

from baselines.domain_expansion.fetch import check, fetch


CATALOG = Path(__file__).with_name('assets.json')


def extract_archive(root, archive, asset):
    """Verify every regular file and install it atomically within the study root."""
    expected = asset['members']
    root = root.resolve()
    with tarfile.open(archive, 'r:gz') as source:
        members = source.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != set(expected):
            raise ValueError(f'Unexpected archive members in {archive}')
        for member in members:
            relative = PurePosixPath(member.name)
            path = root.joinpath(*relative.parts)
            metadata = expected[member.name]
            if (not member.isfile() or relative.is_absolute() or '..' in relative.parts
                    or not path.resolve().is_relative_to(root) or member.size != metadata['bytes']):
                raise ValueError(f'Invalid archive member {member.name}')
            if path.exists():
                check(path, metadata['bytes'], metadata['sha256'])
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = None
            try:
                with source.extractfile(member) as stream, NamedTemporaryFile(
                    dir=path.parent, suffix='.download', delete=False
                ) as target:
                    staged = Path(target.name)
                    shutil.copyfileobj(stream, target)
                check(staged, metadata['bytes'], metadata['sha256'])
                staged.replace(path)
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
    print(f'Verified {len(expected)} files from {archive.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', nargs='?', default='evidence',
                        choices=('inputs', 'checkpoints', 'evidence', 'all'))
    parser.add_argument('--root', type=Path, default=Path('data/latent_sensitivity'))
    parser.add_argument('--from-dir', type=Path, help='Use a local release asset mirror')
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text())
    groups = {'inputs', 'evidence'} if args.group == 'evidence' else {args.group}
    selected = [asset for asset in catalog['assets']
                if args.group == 'all' or asset['group'] in groups]
    for asset in selected:
        if asset.get('public', True) or args.from_dir is not None or (args.root / asset['path']).is_file():
            continue
        if args.group == 'all':
            continue
        parser.error('The original raw trace archive is retained in the project archive. '
                     'Use --from-dir with the verified asset mirror, or replay the frozen plans.')
    for asset in selected:
        if not asset.get('public', True) and args.from_dir is None and not (args.root / asset['path']).is_file():
            continue
        downloaded = fetch(args.root, catalog, asset, args.from_dir)
        if 'members' in asset:
            extract_archive(args.root, downloaded, asset)



if __name__ == '__main__':
    main()
