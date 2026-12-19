"""Train a complete RGB BicycleGAN on one verified target skill."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch

from baselines.domain_expansion.model import sha256
from baselines.domain_expansion.train import atomic_save, write_json
from visual_cube16.batchstream import BatchStream
from visual_latent16.models import BASE_FORMAT, fingerprint

from .inputs import configuration, verify_and_load
from .model import initialize, counts, metadata, deployment_state
from .objective import objective, RECIPE


def setup(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parameters_by_component(model):
    return dict(vision_cnn=list(model.vision.cnn.parameters()),
                vision_projection=list(model.vision.projection.parameters()),
                vision_memory=list(model.vision.memory.parameters())+list(model.vision.norm.parameters()),
                mapping=list(model.generator.mapping.parameters()),
                state_input=list(model.generator.state_input.parameters()),
                native_style=list(p for block in model.generator.blocks for p in block.style.parameters()),
                generator_hidden=list(p for block in model.generator.blocks for p in block.linear.parameters()),
                action_output=list(model.generator.to_actions.parameters()),
                posterior=list(model.encoder.parameters()),discriminator=list(model.discriminator.parameters()))


def gradients(model, adversarial):
    result={}
    for name, params in parameters_by_component(model).items():
        if name=='discriminator' and not adversarial:
            continue
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params), name
        result[name]=float(torch.stack([p.grad.detach().square().sum() for p in params]).sum().sqrt())
        if result[name]<=0:
            raise RuntimeError(f'No gradient in intended component {name}')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain',choices=('cube','tworoom'),required=True)
    parser.add_argument('--task',choices=('waypoint','keepout','tshape','pushbox'),required=True)
    parser.add_argument('--mode',choices=('finetune','scratch'),required=True)
    parser.add_argument('--base',type=Path,help='Required only for fine-tuning')
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--smoke-steps',type=int,help='Separate disposable test; exercise full adversarial phase')
    parser.add_argument('--no-activation-checkpointing',action='store_true')
    parser.add_argument('--allow-reconstruction-difference',action='store_true')
    args=parser.parse_args()
    cfg=configuration(args.domain,args.task)
    if args.mode=='finetune':
        assert args.base and sha256(args.base)==cfg['base_sha256']
    else:
        assert args.base is None, 'Scratch training accepts no pretrained model path'
    setup(cfg['seed'])
    data,receipt=verify_and_load(cfg,args.receipt,args.allow_reconstruction_difference)
    model=initialize(args.mode,args.base,args.device)
    model.vision.activation_checkpointing=not args.no_activation_checkpointing
    initial_fingerprint=fingerprint(model)
    initial_deploy_fingerprint=fingerprint(model.vision,model.generator)
    initial_components={name:fingerprint(module) for name,module in (
        ('vision',model.vision),('generator',model.generator),('encoder',model.encoder),('discriminator',model.discriminator))}
    # Reset the RNG after mode-specific initialization. Both modes see the
    # identical independent sample order and posterior/prior draw stream.
    setup(cfg['seed'])
    stream=BatchStream(data,cfg['batch'],cfg['seed']+202)
    ge=[p for name,p in model.named_parameters() if not name.startswith('discriminator.')]
    optimizer=torch.optim.Adam(ge,lr=cfg['lr'],betas=(.5,.99))
    optimizer_d=torch.optim.Adam(model.discriminator.parameters(),lr=cfg['lr']*.5,betas=(.5,.99))
    ema=deepcopy(model).eval().requires_grad_(False)
    steps=args.smoke_steps or cfg['steps']
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'latest.pt').exists() and args.resume is None:
        parser.error('Use --resume to continue an existing run')
    receipt_hash=sha256(args.receipt)
    info=metadata(model,dict(domain=args.domain,skill=args.task,mode=args.mode,seed=cfg['seed'],
        batch=cfg['batch'],steps=steps,episodes=len(data),image_size=data.image_size,lr=cfg['lr'],
        warmup=cfg['adversarial_warmup'],recipe=RECIPE.dictionary(),
        recipe_source='original published Base BicycleGAN, target marked RGB only',
        observation_stream='own_images',source_replay=False,teacher_model=False,
        optimizer='Adam beta=(0.5,0.99), constant lr; D lr half; reset at adaptation',
        selection_weights='EMA visual/action generator at final budget',
        pretrained_base_sha256=cfg['base_sha256'] if args.mode=='finetune' else None,
        expected_base_sha256=cfg['base_sha256'],receipt_sha256=receipt_hash,
        original_training_seed=cfg['seed'],pretraining_initialization=args.mode=='finetune',
        initial_fingerprint=initial_fingerprint,initial_deploy_fingerprint=initial_deploy_fingerprint,
        initial_components=initial_components,parameter_counts=counts(model),
        activation_checkpointing=model.vision.activation_checkpointing,smoke=bool(args.smoke_steps),
        prior_domain_expansion_shard_match=receipt['prior_domain_expansion_shard_match'],
        gpu=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else 'CPU',
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda))
    start=0
    elapsed=0.
    old_peak=0
    if args.resume:
        ck=torch.load(args.resume,map_location=args.device,weights_only=False)
        for key in ('domain','skill','mode','seed','batch','receipt_sha256','smoke','activation_checkpointing'):
            assert ck['info'][key]==info[key],key
        assert ck['step']<steps or ck['step']==steps
        model.load_state_dict(ck['raw_model'])
        ema.load_state_dict(ck['ema_model'])
        optimizer.load_state_dict(ck['optimizer'])
        optimizer_d.load_state_dict(ck['optimizer_d'])
        stream.load_state_dict(ck['batches'])
        torch.set_rng_state(ck['torch_rng'].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([v.cpu() for v in ck['cuda_rng']])
        random.setstate(ck['python_rng'])
        start=ck['step']
        elapsed=ck['elapsed_seconds']
        old_peak=ck['peak_allocated_bytes']
        for key in ('initial_fingerprint','initial_deploy_fingerprint','initial_components'):
            info[key]=ck['info'][key]
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    write_json(out/'config.json',info)
    begin=time.monotonic()

    def peak():
        return max(old_peak,torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0)

    def save(step):
        ema.encoder.load_state_dict(model.encoder.state_dict())
        ema.discriminator.load_state_dict(model.discriminator.state_dict())
        selected=dict(format=BASE_FORMAT,task='base',step=step,model=ema.state_dict(),info=info)
        full={**selected,'raw_model':model.state_dict(),'ema_model':ema.state_dict(),
              'optimizer':optimizer.state_dict(),'optimizer_d':optimizer_d.state_dict(),
              'batches':stream.state_dict(),'torch_rng':torch.get_rng_state(),
              'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
              'python_rng':random.getstate(),'elapsed_seconds':elapsed+time.monotonic()-begin,
              'peak_allocated_bytes':peak()}
        atomic_save(out/'latest.pt',full)
        if step==steps:
            atomic_save(out/f'step_{step:06d}.pt',selected)
            atomic_save(out/'deployment.pt',dict(step=step,model=deployment_state(ema),info=info))

    with (out/'train.jsonl').open('a',buffering=1) as log, (out/'gradient_audit.jsonl').open('a',buffering=1) as checks:
        for step in range(start+1,steps+1):
            model.train()
            batch={name:value.to(args.device) for name,value in next(stream).items()}
            assert set(batch)=={'images','actions','lengths','observations','loss_weights'}
            # Smoke sees R1 and the GAN objective without hundreds of warm-up updates.
            phase=cfg['adversarial_warmup']+step+8 if args.smoke_steps else step
            optimizer.zero_grad(set_to_none=True)
            loss,terms=objective(model,optimizer_d,batch,phase,cfg['adversarial_warmup'])
            if not torch.isfinite(loss) or not all(v.isfinite() for v in terms.values()):
                raise FloatingPointError(f'Nonfinite loss at {step}')
            loss.backward()
            if step in (1,2,8,501,512) or step==steps:
                norms=gradients(model,phase>cfg['adversarial_warmup'])
                checks.write(json.dumps(dict(step=step,phase=phase,gradients=norms,
                    batch_indices=stream.current_indices().tolist()))+'\n')
            torch.nn.utils.clip_grad_norm_(ge,5,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                source=dict(model.named_parameters())
                for name,param in ema.named_parameters():
                    if source[name].requires_grad:
                        param.lerp_(source[name],.01 if step>200 else .1)
            if step%25==0 or step==steps or args.smoke_steps:
                row=dict(step=step,seconds=elapsed+time.monotonic()-begin,loss=float(loss.detach()),
                         **{k:float(v.detach()) for k,v in terms.items()},peak_allocated_bytes=peak())
                log.write(json.dumps(row)+'\n')
                write_json(out/'PROGRESS.json',row)
                print(json.dumps(row),flush=True)
            if step%min(1000,cfg['save_every'])==0 or step==steps:
                save(step)
    # A fully resumed final step remains valid even when there is no new step.
    final=out/f'step_{steps:06d}.pt'
    if start==steps and not (final.exists() and (out/'deployment.pt').exists()):
        save(steps)
    assert final.exists()
    changed={name:info['initial_components'][name]!=fingerprint(module) for name,module in (
        ('vision',model.vision),('generator',model.generator),('encoder',model.encoder),('discriminator',model.discriminator))}
    assert all(changed.values()),changed
    result=dict(complete=True,step=steps,seconds=elapsed+time.monotonic()-begin,
                peak_allocated_bytes=peak(),all_components_changed=changed,
                final_checkpoint_sha256=sha256(final),checkpoint_bytes=final.stat().st_size,
                inference_only_bytes=(out/'deployment.pt').stat().st_size,
                optimizer_checkpoint_bytes=(out/'latest.pt').stat().st_size,gpu=info['gpu'])
    write_json(out/'DONE.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
