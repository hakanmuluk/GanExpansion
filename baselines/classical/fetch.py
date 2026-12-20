"""Download verified classical baseline checkpoints, evidence and input repairs."""
import argparse
import json
from pathlib import Path

from baselines.domain_expansion.fetch import fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', nargs='?', default='models',
                        choices=('models', 'evidence', 'input-repairs', 'all'))
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--domain', choices=('cube', 'tworoom'))
    parser.add_argument('--skill', choices=('waypoint', 'keepout', 'tshape', 'pushbox'))
    parser.add_argument('--mode', choices=('finetune', 'scratch'))
    parser.add_argument('--from-dir', type=Path, help='Use a local release asset mirror')
    args = parser.parse_args()
    filters = {'domain': args.domain, 'skill': args.skill, 'mode': args.mode}
    if args.group != 'models' and any(filters.values()):
        parser.error('Domain, skill and mode filters require the models group')
    catalog = json.loads(Path(__file__).with_name('assets.json').read_text())
    selected = [
        asset for asset in catalog['assets']
        if (args.group == 'all' or asset['group'] == args.group)
        and all(value is None or asset.get(key) == value for key, value in filters.items())
    ]
    if not selected:
        parser.error('No matching release assets')
    for asset in selected:
        fetch(args.root, catalog, asset, args.from_dir)


if __name__ == '__main__':
    main()
