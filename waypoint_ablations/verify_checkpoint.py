"""Audit an ablation checkpoint using only original training RGB for input probes."""
import argparse
import json
from pathlib import Path

import h5py
import torch

from baselines.domain_expansion.verify import verify_hash
from visual_cube16.dataset import Episodes
from visual_latent16.models import fingerprint, load_base, load_skill
from visual_latent16.waypoint_ablation import parameter_breakdown
from .verify_inputs import PLAN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','checkpoint','data','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--expected-step', type=int, required=True)
    parser.add_argument('--mode', choices=('rank','input_conditioning','deterministic'), required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_text())
    verify_hash(args.base, plan['base_sha256'])
    base, _ = load_base(args.base, args.device)
    base.eval().requires_grad_(False)
    expected = fingerprint(base.vision, base.generator, base.encoder)
    model, saved = load_skill(args.checkpoint, base, args.device)
    model.eval()
    assert saved['step'] == args.expected_step and saved['task'] == 'waypoint'
    assert saved['info'].get('waypoint_ablation_mode','rank') == args.mode
    assert model.actor.config.rank == args.rank
    counts = parameter_breakdown(model)
    assert counts['all_trainable'] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.rank == 0:
        assert counts['lora_total'] == 0 and model.actor.layer_lora is None
    if args.mode == 'input_conditioning':
        assert counts['modulation_total'] == 0 and counts['input_conditioning_projection'] == 99072
    if args.mode == 'deterministic':
        assert counts['posterior_encoder'] == counts['private_mapping'] == 0
    dataset = Episodes(args.data, 'waypoint')
    assert len(dataset) == plan['target_demonstrations']
    generator = torch.Generator().manual_seed(7117)
    bz = torch.randn(1,16,generator=generator).to(args.device)
    nz = torch.randn(1,16,generator=generator).to(args.device)
    differences = []
    with torch.no_grad():
        for index in (0, len(dataset)//2, len(dataset)-1):
            path, group = dataset.items[index]
            with h5py.File(path) as file:
                episode = file[group]
                unmarked = torch.from_numpy(episode['images'][:1])[None].to(args.device)
                marked = torch.from_numpy(episode['own_images'][:1])[None].to(args.device)
            visual, _ = model.base_vision(unmarked)
            base_out, _ = base(unmarked,bz)
            gate_off = model.actor(visual[:,0],bz,gate=0)
            assert torch.equal(gate_off,base_out[:,0]), 'Base output changed with skill disabled'
            own, _ = model.vision(marked)
            clean, _ = model.vision(unmarked)
            a = model.actor(visual[:,0],bz,nz,own[:,0])
            b = model.actor(visual[:,0],bz,nz,clean[:,0])
            other = model.actor(visual[:,0],bz+1.,nz-1.,own[:,0])
            assert a.shape==(1,16,5) and torch.isfinite(a).all()
            marker_delta=float((a-b).abs().max())
            latent_delta=float((a-other).abs().max())
            if args.mode=='deterministic':
                assert torch.equal(a,other), 'Deterministic policy depends on sampled code'
            differences.append(dict(training_index=index,marker_input_differs=not torch.equal(marked,unmarked),
                                    action_difference_from_marker=marker_delta,action_difference_from_latent=latent_delta))
    assert any(row['action_difference_from_marker']>0 for row in differences if row['marker_input_differs'])
    if args.mode!='deterministic':
        assert any(row['action_difference_from_latent']>0 for row in differences)
    model.assert_frozen()
    assert expected == model.frozen_reference
    from baselines.domain_expansion.model import sha256
    result=dict(verified=True,checkpoint_sha256=sha256(args.checkpoint),step=saved['step'],
                mode=args.mode,rank=args.rank,base_sha256=plan['base_sha256'],
                frozen_reference=expected,base_gate_zero_bitwise_equal=True,
                deterministic_invariance=args.mode=='deterministic',parameters=counts,
                training_rgb_probes=differences,checkpoint_bytes=args.checkpoint.stat().st_size)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
