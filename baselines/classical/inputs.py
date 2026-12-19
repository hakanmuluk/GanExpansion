"""Check the verified target-only corpus and matched release exposure."""
import json
from pathlib import Path

from baselines.domain_expansion.model import sha256
from baselines.domain_expansion.verify import require
from visual_cube16.dataset import Episodes

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'domain_expansion'


def configuration(domain, task):
    return json.loads((CONFIG_DIR / f'{domain}_{task}.json').read_text())


def verify_and_load(cfg, receipt_path, allow_reconstruction_difference=False):
    receipt = json.loads(receipt_path.read_text())
    target = receipt['target']
    base_digest = receipt['base_sha256'] if 'base_sha256' in receipt else receipt['config']['base_sha256']
    assert base_digest == cfg['base_sha256']
    assert 'source' not in receipt
    assert receipt.get('training_only', receipt.get('complete')) is True
    assert target['historical_manifest_sha256'] == cfg['target_manifest_sha256']
    assert target['demonstrations'] == cfg['target_demonstrations']
    assert target['shard_count'] == cfg['target_shards']
    if cfg['domain'] == 'cube' and cfg['task'] == 'waypoint':
        assert target['exact_original_hdf5'] and receipt['config']['steps'] == cfg['steps']
        assert receipt['config']['batch'] == cfg['batch'] and receipt['config']['seed'] == cfg['seed']
    else:
        assert (receipt['target_updates'], receipt['target_batch'], receipt['target_seed']) == (cfg['steps'], cfg['batch'], cfg['seed'])
        if cfg['domain'] == 'cube':
            assert target['exact_original_action_labels'] and target['exact_original_episode_membership']
            assert target['target_recipe_sha256'] == cfg['target_replay_recipe_sha256']
        else:
            assert target['original_training_index_membership_verified'] and target['historical_per_shard_counts_verified']
            assert target['reconstruction_recipe_sha256'] == cfg['target_reconstruction_recipe_sha256']
    prior = receipt['prior_domain_expansion_shard_match']
    require(prior['total'] == cfg['target_shards'], 'Previous corpus proof is incomplete')
    require(prior['exact'] or allow_reconstruction_difference,
            'Exact prior RGB shard reproduction differs; investigate before training')
    root = Path(target['root'])
    expected = {root / row['path']: row for row in target['shards']}
    actual = set((root / cfg['task'] / 'train').glob('*.h5'))
    require(set(expected) == actual, 'Target corpus membership changed')
    for path, row in expected.items():
        require(path.stat().st_size == row['bytes'] and sha256(path) == row['sha256'],
                f'Target shard has changed: {path}')
    dataset = Episodes(root, cfg['task'], rgb_stream='marked')
    require([[p.name,n] for p,n in dataset.items] == target['ordered_training_episodes'],
            'Sorted training episode membership changed')
    require(len(dataset) == cfg['target_demonstrations'] and dataset.image_size == 256,
            'Wrong training count or RGB resolution')
    return dataset, receipt
