"""Allowlisted RGB/action training fields; no numeric observation side channel."""
from pathlib import Path
import h5py
import numpy as np
import torch
import hashlib,json

def check_images(owner, dataset):
    shape=dataset.shape
    assert dataset.dtype==np.uint8 and len(shape)==5 and shape[1:3]==(2,3) and shape[3]==shape[4],('RGB layout',shape)
    size=int(shape[-1]);previous=getattr(owner,'image_size',None)
    assert previous in (None,size),('Mixed RGB resolutions',previous,size)
    owner.image_size=size

class Episodes(torch.utils.data.Dataset):
    def __init__(self,root,task,transport_labels=None):
        self.task=task;self.items=[];self.transport_labels=Path(transport_labels) if transport_labels else None
        label_manifest={}
        if self.transport_labels:
            done=json.loads((self.transport_labels/'DONE.json').read_text());assert done['complete'] and done['loss_labels_only']
            label_manifest={x['file']:x for x in done['files_manifest']}
        for p in sorted((Path(root)/task/'train').glob('*.h5')):
            if self.transport_labels:
                row=label_manifest[p.name];label_path=self.transport_labels/p.name
                assert hashlib.sha256(p.read_bytes()).hexdigest()==row['source_sha256']
                assert hashlib.sha256(label_path.read_bytes()).hexdigest()==row['labels_sha256']
            with h5py.File(p) as f:
                for name,g in f.items():
                    allowed={'images','actions','base_z','private_z'}|({'own_images'} if task!='base' else set())
                    assert set(g)==allowed,(p,set(g))
                    for key in allowed & {'images','own_images'}:check_images(self,g[key])
                    if g.attrs['success']:self.items.append((p,name))
        if not self.items:raise ValueError('No successful visual episodes')

    def __len__(self):return len(self.items)

    def __getitem__(self,index):
        p,name=self.items[index]
        with h5py.File(p) as f:
            g=f[name];n=len(g['actions']);steps=(n+7)//8
            data={'images':g['images'][:],'actions':g['actions'][:],'base_z':g['base_z'][:],'private_z':g['private_z'][:]}
            if self.task!='base':data['own_images']=g['own_images'][:]
        assert len(data['images'])==steps
        loss_weights=np.ones(steps,np.float32)
        if self.transport_labels:
            with h5py.File(self.transport_labels/p.name) as labels:
                assert labels.attrs['format']=='visual_cube_transport_loss_labels_v1' and labels.attrs['no_policy_input']
                loss_weights=labels[name][:]
                assert loss_weights.shape==(steps,) and np.isin(loss_weights,[1.,3.]).all()
        # Fixed 30 replans / 240 controls. Padding is masked in all losses.
        result={}
        for k,x in data.items():
            if k.endswith('images'):
                dest=np.zeros((30,*x.shape[1:]),np.uint8);dest[:steps]=x;result[k]=torch.from_numpy(dest)
            elif k=='actions':
                dest=np.zeros((240,5),np.float32);dest[:n]=x;result[k]=torch.from_numpy(dest)
            else:result[k]=torch.from_numpy(x)
        result['lengths']=torch.tensor(n);result['observations']=torch.tensor(steps)
        weights=np.zeros(30,np.float32);weights[:steps]=loss_weights;result['loss_weights']=torch.from_numpy(weights)
        return result

def chunks(actions,lengths):
    idx=torch.arange(30,device=actions.device)[:,None]*8+torch.arange(16,device=actions.device)[None]
    mask=idx[None]<lengths[:,None,None]
    target=actions[:,idx.clamp_max(239)]
    return target,mask.float()

class FeedbackEpisodes(torch.utils.data.Dataset):
    """Causal student RGB histories plus training-only teacher action labels."""
    def __init__(self,root):
        self.items=sorted(Path(root).glob('*.h5'))
        if not self.items:raise ValueError('No visual feedback episodes')
        for path in self.items:
            with h5py.File(path) as f:
                assert set(f)=={'images','targets','base_z'}
                assert f.attrs['format']=='visual_cube_base_feedback_v1'
                check_images(self,f['images'])

    def __len__(self):return len(self.items)

    def __getitem__(self,index):
        with h5py.File(self.items[index]) as f:
            rgb=f['images'][:];targets=f['targets'][:];bz=f['base_z'][:]
        n=len(rgb);assert 0<n<=30 and targets.shape==(n,16,5)
        images=np.zeros((30,*rgb.shape[1:]),np.uint8);images[:n]=rgb
        actions=np.zeros((30,16,5),np.float32);actions[:n]=targets
        mask=np.zeros((30,16),np.float32);mask[:n]=1.
        return {'images':torch.from_numpy(images),'targets':torch.from_numpy(actions),
                'base_z':torch.from_numpy(bz),'mask':torch.from_numpy(mask),'observations':torch.tensor(n)}

class SkillGridEpisodes(torch.utils.data.Dataset):
    """Same-state targets; only the actually observed prefix reaches vision."""
    def __init__(self,root,skill):
        self.items=[];root=Path(root)
        import json
        done=json.loads((root/'DONE.json').read_text());assert done['complete'] and done['no_numeric_state_fields']
        for path in sorted(root.glob('*.h5')):
            with h5py.File(path) as f:
                assert set(f)=={'images','own_images','query_steps','targets','mask','base_z','private_z'}
                assert f.attrs['format']=='visual_cube_skill_grid_v1' and f.attrs['skill']==skill
                assert f.attrs['native_integration_render_and_model_fields_checked_bitwise'] and f.attrs['own_region_only'] and not f.attrs['other_skill_observed']
                for key in ['images','own_images']:check_images(self,f[key])
                assert f['targets'].shape==(len(f['query_steps']),18,16,5) and f['mask'].shape==(len(f['query_steps']),18,16)
                assert f['base_z'].shape==(18,2) and f['private_z'].shape==(18,1)
                bz=f['base_z'][:];uz=f['private_z'][:]
                for amp in range(3):
                    assert np.array_equal(bz[amp*6:amp*6+6],np.repeat(bz[amp*6:amp*6+1],6,0))
                    assert len(np.unique(uz[amp*6:amp*6+6]))==6
                for q,step in enumerate(f['query_steps'][:]):
                    assert 0<=step<len(f['images'])<=30
                    if f['mask'][q].any():self.items.append((path,q,int(step)+1))
        if not self.items:raise ValueError('No own-safe image-grid query states')
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        path,q,n=self.items[index]
        with h5py.File(path) as f:
            result={k:torch.from_numpy(f[k][q]) for k in ['targets','mask']}
            for k in ['images','own_images']:
                data=f[k][:n];dest=np.zeros((30,*data.shape[1:]),np.uint8);dest[:n]=data;result[k]=torch.from_numpy(dest)
            for k in ['base_z','private_z']:result[k]=torch.from_numpy(f[k][:])
        result['observations']=torch.tensor(n)
        return result
