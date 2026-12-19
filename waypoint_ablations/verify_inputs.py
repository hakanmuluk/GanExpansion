"""Authenticate the exact released Waypoint training data and reference policy."""
import argparse
import json
from pathlib import Path

from baselines.domain_expansion.verify import verify_target, verify_hash
from rgb_cube.benchmark import PROTOCOL, cases
from visual_cube.recipes import recipe_for
from visual_latent16.models import load_base, load_skill, published_adapter_config
from visual_latent16.waypoint_ablation import parameter_breakdown
from dataclasses import replace


PLAN = Path(__file__).with_name('plan.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'reference', 'target', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(PLAN.read_text())
    verify_hash(args.base, cfg['base_sha256'])
    verify_hash(args.reference, cfg['released_skill_sha256'])
    verify_hash(PROTOCOL, cfg['protocol_sha256'])
    heldout = {seed for panel in cases()['cases'].values() for seed in panel['reset_seeds']}
    target = verify_target(args.target / 'MANIFEST.json', (args.target / 'teacher').resolve(), cfg, heldout)
    base, _ = load_base(args.base, 'cpu')
    reference, saved = load_skill(args.reference, base, 'cpu')
    expected = replace(published_adapter_config('waypoint'), rank=32, new_z_dim=16, replace_base_latent=True)
    assert reference.actor.config == expected
    assert saved['step'] == 3000 and saved['info']['episodes'] == 1021
    original = saved['info']['args']
    for key, value in [('seed', 44), ('batch', 8), ('lr', .00005), ('warmup', 500),
                       ('cache_frozen_visual', True), ('replace_base_latent', True), ('adapter_rank', 32)]:
        assert original[key] == value, (key, original[key], value)
    recipe = recipe_for('waypoint', 'published').dictionary()
    actual = {k:v for k,v in recipe.items() if k not in ('known','label','counterfactual')}
    assert actual == saved['info']['retained_loss_recipe']
    assert saved['info']['selection_weights'] == 'raw skill'
    assert not original.get('skill_grid') and not original.get('feedback') and not original.get('resume')
    result = dict(complete=True, config=cfg, target=target, reference_parameters=parameter_breakdown(reference),
                  reference_checkpoint_info=saved['info'], reference_update=saved['step'],
                  fixed_checkpoint_selection='raw policy at exactly 3000 updates',
                  source_replay=False, frozen_reference=reference.frozen_reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print('Verified exact 1021 Waypoint demonstrations, 451 HDF5 hashes, released weights, architecture, and training budget.')


if __name__ == '__main__':
    main()
