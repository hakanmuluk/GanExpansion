"""Download published expansion checkpoints, evidence or verified replay inputs."""
import argparse
import json
from pathlib import Path
import shutil

from rgb_cube.fetch import digest
from tworoom_rgb.fetch import fetch_asset


CATALOG = Path(__file__).with_name('assets.json')


def check(path, size, sha256):
    if path.stat().st_size != size or digest(path) != sha256:
        raise ValueError(f'Checksum mismatch: {path}')


def fetch(root, catalog, asset, mirror=None):
    path = root / asset['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path, asset['bytes'], asset['sha256'])
    elif mirror is not None:
        source = mirror / asset['name']
        check(source, asset['bytes'], asset['sha256'])
        staging = path.with_name(path.name + '.download')
        shutil.copyfile(source, staging)
        staging.replace(path)
    else:
        fetch_asset(f"{catalog['download_root']}/{asset['name']}", path, asset)
    print(path, flush=True)
    return path


def assemble(root, archive, assets):
    target = root / 'data/domain_expansion/downloads' / archive['name']
    if target.exists():
        check(target, archive['bytes'], archive['sha256'])
        return target
    temporary = target.with_name(target.name + '.assembling')
    try:
        with temporary.open('wb') as output:
            for name in archive['parts']:
                path = root / assets[name]['path']
                check(path, assets[name]['bytes'], assets[name]['sha256'])
                with path.open('rb') as part:
                    shutil.copyfileobj(part, output, 8 * 2**20)
        check(temporary, archive['bytes'], archive['sha256'])
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(target, flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', nargs='?', default='models',
                        choices=('models', 'evidence', 'cube-base', 'cube-waypoint', 'cube-pushbox', 'all'))
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--domain', choices=('cube', 'tworoom'))
    parser.add_argument('--skill', choices=('keepout', 'waypoint', 'tshape', 'pushbox'))
    parser.add_argument('--variant', choices=('full', 'source_data_free'))
    parser.add_argument('--from-dir', type=Path, help='Use an existing release asset mirror')
    parser.add_argument('--no-assemble', action='store_true',
                        help='Download verified archive parts without concatenating them')
    args = parser.parse_args()
    if args.group != 'models' and any((args.domain, args.skill, args.variant)):
        parser.error('Model filters require the models group')
    catalog = json.loads(CATALOG.read_text())
    entries = {asset['name']: asset for asset in catalog['assets']}
    selected = [
        asset for asset in entries.values()
        if (args.group == 'all' or asset['group'] == args.group)
        and (asset.get('public', True) or args.from_dir or args.group != 'all')
        and all(value is None or asset.get(key) == value
                for key, value in (('domain', args.domain), ('skill', args.skill), ('variant', args.variant)))
    ]
    if not selected:
        parser.error('No matching release assets')
    if args.from_dir is None and any(not asset.get('public', True) for asset in selected):
        parser.error('Exact replay archive files are available from the project archive owner. '
                     'Use --from-dir with a local mirror, or generate fresh RGB from the public recipes.')
    for asset in selected:
        fetch(args.root, catalog, asset, args.from_dir)
    if not args.no_assemble:
        for group, archive in catalog['archives'].items():
            if args.group in ('all', group) and all(
                    entries[name].get('public', True) or args.from_dir for name in archive['parts']):
                assemble(args.root, archive, entries)


if __name__ == '__main__':
    main()
