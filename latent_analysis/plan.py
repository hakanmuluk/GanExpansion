"""Freeze the held-out scene selection and every Gaussian intervention before rollouts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

SEED = 20261221
SCALES = (0.25, 0.5, 1.5, 2.0)
DETERMINISTIC_SEEDS = (44, 45, 46)
CUBE_EXAMPLES = (0, 64, 128, 192)
CUBE_WITHIN = tuple(range(0, 256, 4))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def gaussian(*components, shape=(16,)):
    return np.random.default_rng(np.random.SeedSequence(components)).standard_normal(shape).astype(np.float32)


def original_draws(latent_seed, index):
    return gaussian(latent_seed, index, 0, 1616, shape=(2, 16))


def row(key, family, condition, base_z, skill_z, **extra):
    return dict(id=key, family=family, condition=condition, base_z=base_z.tolist(),
                skill_z=skill_z.tolist(), **extra)


def cube_batches(protocol):
    panel = protocol['cases']['waypoint']
    fixed = [gaussian(SEED, 1, i) for i in range(3)]
    batches = []
    for index, reset_seed in enumerate(panel['reset_seeds']):
        base, source = original_draws(panel['latent_seed'], index)
        jobs = [row('standard', 'intervention', 'gaussian_1', base, source, sigma=1.0),
                row('zero', 'intervention', 'zero', base, source * 0, sigma=0.0)]
        jobs.extend(row(f'fixed_{i}', 'intervention', f'fixed_{i}', base, vector, fixed_index=i)
                    for i, vector in enumerate(fixed))
        jobs.extend(row(f'scale_{sigma}', 'intervention', f'gaussian_{sigma:g}', base,
                        source * sigma, sigma=sigma) for sigma in SCALES)
        jobs.extend(row(f'deterministic_{seed}', 'intervention', f'deterministic_{seed}', base, source,
                        model_seed=seed, probe=(seed == 44 and index % 16 == 0))
                    for seed in DETERMINISTIC_SEEDS)
        if index in CUBE_WITHIN:
            draws = [gaussian(SEED, 2, index, draw) for draw in range(16)]
            jobs.extend(row(f'within_{i:02d}', 'within', 'gaussian_1', base, vector,
                            draw=i, probe=(i == 0)) for i, vector in enumerate(draws))
            jobs.append(row('repeat_0', 'repeat', 'gaussian_1', base, draws[0], draw=0))
            if index % 16 == 0:
                jobs.append(row('repeat_1', 'repeat', 'gaussian_1', base, draws[0], draw=0))
        # Preserve the released reference first. Randomize the remaining order
        # before observing outcomes, balancing any residual renderer-history effects.
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 3, index]))
        order = rng.permutation(len(jobs) - 1) + 1
        jobs = [jobs[0], *(jobs[i] for i in order)]
        batches.append(dict(domain='cube', task='waypoint', index=index, reset_seed=reset_seed,
                            jobs=jobs))
    return batches, [z.tolist() for z in fixed]


def room_batches(protocol):
    batches = []
    selections = {}
    for task_id, task in enumerate(('waypoint', 'keepout')):
        panel = protocol['splits']['heldout'][task]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 4, task_id]))
        indices = []
        for cross in (False, True):
            candidates = [i for i, c in enumerate(panel['cases']) if c['cross_room'] == cross]
            indices.extend(sorted(rng.choice(candidates, 32, replace=False).tolist()))
        selections[task] = indices
        for index in indices:
            case = panel['cases'][index]
            base = original_draws(panel['latent_seed'], index)[0]
            jobs = [row(f'within_{draw:02d}', 'within', 'gaussian_1', base,
                        gaussian(SEED, 5, task_id, index, draw), draw=draw, probe=draw == 0)
                    for draw in range(16)]
            # A prespecified repeat on 8 scenes per stratum and task.
            if index in indices[:8] or index in indices[32:40]:
                jobs.append(row('repeat_0', 'repeat', 'gaussian_1', base,
                                np.array(jobs[0]['skill_z'], np.float32), draw=0))
            batches.append(dict(domain='tworoom', task=task, index=index,
                                reset_seed=case['reset_seed'], scene=case, jobs=jobs))
    return batches, selections


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cube-protocol', type=Path, required=True)
    p.add_argument('--tworoom-protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    cube, fixed = cube_batches(json.loads(a.cube_protocol.read_text()))
    room, selected = room_batches(json.loads(a.tworoom_protocol.read_text()))
    plan = dict(seed=SEED, cube_protocol_sha256=sha(a.cube_protocol),
                tworoom_protocol_sha256=sha(a.tworoom_protocol),
                cube_selected_indices=list(CUBE_WITHIN), cube_predefined_examples=list(CUBE_EXAMPLES),
                fixed_nonzero_codes=fixed, tworoom_selected_indices=selected,
                tworoom_predefined_examples={t:[indices[0],indices[32]] for t, indices in selected.items()},
                initial_batches=cube+room)
    assert len(cube)==256 and len(room)==128
    assert len([j for batch in cube for j in batch['jobs'] if j['family']=='within'])==1024
    assert len([j for batch in room for j in batch['jobs'] if j['family']=='within'])==2048
    a.out.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(plan,indent=2)+'\n'
    if a.out.exists():
        assert a.out.read_text()==raw, 'Existing experiment plan differs'
    else:
        a.out.write_text(raw)
    print('Frozen',len(cube),'Cube scenes and',len(room),'TwoRoom scenes,',
          sum(len(b['jobs']) for b in plan['initial_batches']),'rollouts',sha(a.out))

if __name__=='__main__':
    main()
