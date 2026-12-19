"""RGB encoders wrap the original action generator and independent LoRA logic."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from .core import ModelConfig,Generator,TrajectoryEncoder,Discriminator
from .adapters import AdapterConfig,GatedGenerator,LowRank,zero_modulation,SkillDiscriminator
from .rgb_moments import MOMENT_COUNT, SpatialMomentReadout, spatial_moments

DIM=128

def published_adapter_config(skill):
    """Retained composition checkpoints' ranks; numeric context becomes RGB128."""
    if skill not in ['keepout','waypoint']:raise ValueError(skill)
    return AdapterConfig(rank=8,context_dim=DIM,context_hidden=128,
        modulation_rank=8,output_modulation=True,output_rank=64 if skill=='waypoint' else 8,
        transport_gate=False,ignore_time=False,sign_feature=False)

def inference_numerics(full_fp32):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=not full_fp32
    torch.backends.cudnn.benchmark=False

def fingerprint(*modules):
    h=hashlib.sha256()
    for j,m in enumerate(modules):
        for name,value in sorted(m.state_dict().items()):
            h.update(f'{j}:{name}'.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class VisualMemory(nn.Module):
    """Only RGB in. A recurrent feature summarizes actually observed images."""
    def __init__(self,dim=DIM,precision='legacy',view_count=2,spatial_grid_size=0):
        super().__init__();self.view_count=view_count;layers=[];channels=3
        if precision not in ['legacy','fine','fine_wide','fine_wider','fine_residual','resnet18_s8']:raise ValueError(precision)
        self.precision=precision;self.spatial_logit_scale=5. if precision=='legacy' else 1.
        if precision=='resnet18_s8':
            from torchvision.models import resnet18
            backbone=resnet18(weights=None)
            # Keep spatial resolution for the small task markers. No maxpool,
            # classifier or layer4. Every retained convolution is trainable.
            self.cnn=nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu,backbone.layer1,backbone.layer2,backbone.layer3)
            channels=256;self.image_chunk=8
            self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
            self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
            self.freeze_batch_norm_statistics()
        else:
            width={'fine_wide':2,'fine_wider':4}.get(precision,1)
            for out,stride in [(24,2),(48,2),(64,2 if precision=='legacy' else 1),(64,1)]:
                layers.extend([nn.Conv2d(channels,width*out,3,stride,padding=1),nn.GroupNorm(width*8,width*out),nn.LeakyReLU(.2)])
                channels=width*out
            self.cnn=nn.Sequential(*layers)
            if width>1:self.image_chunk=16//width
        self.projection=nn.Sequential(nn.Linear(view_count*(2*channels+channels),dim),nn.LayerNorm(dim),nn.Tanh())
        self.memory=nn.GRU(dim,dim,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        if not 0 <= spatial_grid_size <= 16:
            raise ValueError('Spatial grid size must be between 0 and 16')
        self.spatial_grid_size=spatial_grid_size
        self.pooled_size=view_count*3*channels
        self.orientation_readout = None
        self.grasp_heading = None
        self.grasp_heading_projection = None
        self.spatial_context = None
        self.spatial_context_dilation = 0
        if spatial_grid_size:
            grid_features=view_count*channels*spatial_grid_size**2
            self.spatial_projection=nn.Linear(grid_features,dim,bias=False)
            nn.init.zeros_(self.spatial_projection.weight)

    def enable_orientation_moments(self):
        if self.spatial_grid_size or self.orientation_readout is not None:
            raise ValueError('Choose one supplemental visual readout')
        reference = self.projection[0].weight
        inputs = self.pooled_size // 3 * MOMENT_COUNT
        with torch.random.fork_rng(devices=[]):
            readout = SpatialMomentReadout(inputs, self.memory.hidden_size)
        self.orientation_readout = readout.to(device=reference.device, dtype=reference.dtype)

    def enable_spatial_context(self, dilation):
        if self.spatial_context is not None or not 2 <= dilation <= 12:
            raise ValueError('Spatial context dilation must be between 2 and 12 and enabled only once')
        channels = self.pooled_size // (3 * self.view_count)
        width = min(32, channels)
        reference = self.projection[0].weight
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(39187)
            context = nn.Sequential(
                nn.Conv2d(channels, width, 1), nn.LeakyReLU(.2),
                nn.Conv2d(width, width, 3, groups=width, padding=dilation, dilation=dilation), nn.LeakyReLU(.2),
                nn.Conv2d(width, channels, 1),
            )
            nn.init.zeros_(context[-1].weight)
            nn.init.zeros_(context[-1].bias)
        self.spatial_context = context.to(device=reference.device, dtype=reference.dtype)
        self.spatial_context_dilation = dilation

    def enable_grasp_heading(self):
        if not self.spatial_grid_size or self.grasp_heading is not None:
            raise ValueError('Grasp headings need the existing spatial grid')
        reference = self.spatial_projection.weight
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(self.spatial_projection.in_features, 4)
            projection = nn.Linear(6, self.spatial_projection.out_features, bias=False)
            nn.init.zeros_(projection.weight)
        self.grasp_heading = head.to(device=reference.device, dtype=reference.dtype)
        self.grasp_heading_projection = projection.to(device=reference.device, dtype=reference.dtype)

    def predict_grasp_headings(self, rgb):
        features = self.feature_map(rgb.float().flatten(0, 1) / 255.)
        grid = F.adaptive_avg_pool2d(features, self.spatial_grid_size).reshape(len(rgb), -1)
        return self.grasp_heading(F.layer_norm(grid, (grid.shape[-1],)))

    def grasp_orientation_features(self, grid):
        angles = self.grasp_heading(grid).reshape(-1, 2, 2)
        object_heading, wrist_heading = F.normalize(angles, dim=-1, eps=1.e-4).unbind(1)
        relative_cosine = (object_heading * wrist_heading).sum(-1)
        relative_sine = object_heading[:, 1] * wrist_heading[:, 0] - object_heading[:, 0] * wrist_heading[:, 1]
        relative = torch.stack((relative_cosine, relative_sine), dim=-1)
        return self.grasp_heading_projection(torch.cat((object_heading, wrist_heading, relative), dim=-1))

    def freeze_batch_norm_statistics(self):
        # Fixed statistics give identical causal frame semantics in training
        # and streaming, and avoid double updates during checkpoint recompute.
        # Affine BN parameters remain trainable along with every convolution.
        for module in self.cnn.modules():
            if isinstance(module,nn.BatchNorm2d):module.eval()

    def train(self,mode=True):
        super().train(mode)
        if self.precision=='resnet18_s8':self.freeze_batch_norm_statistics()
        return self

    def load_rgb_pretrained(self,path):
        if self.precision!='resnet18_s8':raise ValueError('RGB initialization requires resnet18_s8')
        from torchvision.models import resnet18
        backbone=resnet18(weights=None)
        backbone.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.cnn.load_state_dict(nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu,backbone.layer1,backbone.layer2,backbone.layer3).state_dict())
        self.freeze_batch_norm_statistics()

    def feature_map(self,x):
        if self.precision=='resnet18_s8':x=(x-self.rgb_mean)/self.rgb_std
        features = self.cnn(x)
        if self.spatial_context is not None:
            features = features + self.spatial_context(features)
        return features

    def spatial_features(self,x):
        h=self.feature_map(x);n,c,hh,ww=h.shape
        ys,xs=torch.meshgrid(torch.linspace(-1,1,hh,device=h.device),torch.linspace(-1,1,ww,device=h.device),indexing='ij')
        weights=(h.flatten(2)*self.spatial_logit_scale).softmax(-1)
        xy=torch.stack([(weights*xs.flatten()).sum(-1),(weights*ys.flatten()).sum(-1)],-1).flatten(1)
        pooled=torch.cat([xy,h.mean((-1,-2))],-1)
        if self.spatial_grid_size:
            grid=F.adaptive_avg_pool2d(h,self.spatial_grid_size).flatten(1)
            pooled=torch.cat([pooled,grid],-1)
        if self.orientation_readout is not None:
            moments = spatial_moments(weights.detach().reshape_as(h)).flatten(1)
            pooled = torch.cat((pooled, moments), -1)
        return pooled

    def frames(self,rgb,valid_steps=None):
        if rgb.ndim!=6 or rgb.shape[2:4]!=(self.view_count,3):
            raise ValueError(f'Expected RGB [batch,time,{self.view_count} cameras,3,height,width]; state arrays are forbidden')
        b,t=rgb.shape[:2]
        selected=rgb.reshape(b*t,*rgb.shape[2:]);valid=None
        if valid_steps is not None:
            valid=torch.arange(t,device=rgb.device)[None]<valid_steps[:,None]
            if not valid.any():raise ValueError('No observed images')
            selected=selected[valid.flatten()]
        x=selected.float().flatten(0,1)/255. if rgb.dtype==torch.uint8 else selected.flatten(0,1)
        if not torch.isfinite(x).all():raise ValueError('Invalid RGB')
        if self.precision in ('resnet18_s8','fine_wide','fine_wider'):
            from torch.utils.checkpoint import checkpoint
            parts=[]
            for part in x.split(self.image_chunk):
                if (getattr(self, 'activation_checkpointing', True) and self.training and torch.is_grad_enabled()
                        and any(p.requires_grad for p in self.cnn.parameters())):
                    parts.append(checkpoint(self.spatial_features,part,use_reentrant=False,preserve_rng_state=False))
                else:parts.append(self.spatial_features(part))
            features=torch.cat(parts,0).reshape(len(selected),-1)
        else:features=self.spatial_features(x).reshape(len(selected),-1)
        if self.spatial_grid_size or self.orientation_readout is not None:
            camera_features=features.reshape(len(selected),self.view_count,-1)
            pooled=camera_features[...,:self.pooled_size//self.view_count].flatten(1)
            supplemental=camera_features[...,self.pooled_size//self.view_count:].flatten(1)
            if self.orientation_readout is not None:
                spatial = self.orientation_readout(supplemental)
            else:
                supplemental=F.layer_norm(supplemental,(supplemental.shape[-1],))
                spatial = self.spatial_projection(supplemental)
                if self.grasp_heading is not None:
                    spatial = spatial + self.grasp_orientation_features(supplemental)
            projected=torch.cat([self.projection(pooled),spatial],-1)
        else:
            projected=self.projection(features)
        if valid is None:return projected.reshape(b,t,-1)
        # Valid features depend only on their RGB. Future padding is skipped
        # for compute efficiency and cannot affect a causal GRU prefix.
        dense=projected.new_zeros((b*t,projected.shape[-1]))
        return dense.index_copy(0,valid.flatten().nonzero().flatten(),projected).reshape(b,t,-1)

    def forward(self,rgb,hidden=None,valid_steps=None):
        frames=self.frames(rgb,valid_steps)
        spatial=None
        if self.spatial_grid_size or self.orientation_readout is not None:
            frames,spatial=frames.chunk(2,dim=-1)
        out,hidden=self.memory(frames,hidden)
        out=self.norm(out+frames if self.precision=='fine_residual' else out)
        if spatial is not None:
            out=out+spatial
        return out,hidden

class BasePolicy(nn.Module):
    def __init__(self,visual_precision='fine',full_fp32=True,action_dim=5,view_count=2,z_dim=16,route_feature=False,*,action_hidden=384):
        if z_dim < 1:raise ValueError('Base latent dimension must be positive')
        super().__init__();self.visual_precision=visual_precision;self.full_fp32=full_fp32;self.vision=VisualMemory(precision=visual_precision,view_count=view_count)
        self.config=ModelConfig(obs_dim=DIM,action_dim=action_dim,z_dim=z_dim,route_feature=route_feature,hidden=action_hidden)
        self.generator=Generator(self.config)
        self.encoder=TrajectoryEncoder(self.config)
        self.discriminator=Discriminator(self.config)

    def forward(self,rgb,z,hidden=None):
        if z.shape[-1]!=self.config.z_dim:raise ValueError('Base latent dimension differs from model')
        visual,hidden=self.vision(rgb,hidden)
        if z.ndim==2:z=z[:,None].expand(-1,visual.shape[1],-1)
        return self.generator(visual,z),hidden

class ActionAdapter(GatedGenerator):
    """Original forward unchanged; its inputs are learned visual features now."""
    def __init__(self,base,config=None):
        nn.Module.__init__(self)
        self.base=base.generator;self.original_encoder=base.encoder
        self.base.eval().requires_grad_(False);self.original_encoder.eval().requires_grad_(False)
        self.base_config=b=base.config
        self.config=c=config or AdapterConfig(rank=8,context_dim=DIM,context_hidden=128,
                                    modulation_rank=8,output_modulation=True,output_rank=8,
                                    transport_gate=False,ignore_time=False,sign_feature=False)
        if isinstance(c,dict):self.config=c=AdapterConfig(**c)
        assert c.context_dim==DIM and not c.transport_gate and not c.ignore_time,'Visual context has no numeric transport/time slots'
        if c.replace_base_latent:
            if c.new_z_dim != b.z_dim or c.sign_feature or c.no_new_latent or b.route_feature:
                raise ValueError("Latent replacement requires a full, unlabelled skill code matching the frozen base")
        self.active_backbone=None
        self.mapping=nn.Sequential(nn.Linear(c.new_z_dim+int(c.sign_feature),c.style_dim),nn.LeakyReLU(.2),nn.Linear(c.style_dim,c.style_dim),nn.LeakyReLU(.2),nn.Linear(c.style_dim,c.style_dim))
        self.context=nn.Sequential(nn.Linear(c.style_dim+b.obs_dim+c.context_dim+b.z_dim,c.context_hidden),nn.LeakyReLU(.2),nn.Linear(c.context_hidden,c.context_hidden),nn.LeakyReLU(.2))
        if c.rank < 0:
            raise ValueError('LoRA rank must be nonnegative')
        self.input_lora=LowRank(b.obs_dim,b.hidden,c.rank) if c.rank else None
        self.layer_lora=nn.ModuleList([LowRank(b.hidden,b.hidden,c.rank) for _ in self.base.blocks]) if c.rank else None
        self.output_lora=LowRank(b.hidden,b.horizon*b.action_dim,c.rank) if c.rank else None
        self.modulations=nn.ModuleList([zero_modulation(c.context_hidden,c.modulation_rank,2*b.hidden) for _ in self.base.blocks])
        self.output_modulation=zero_modulation(c.context_hidden,c.output_rank,2*b.horizon*b.action_dim)
        self.execute_steps=8

class PrivateEncoder(nn.Module):
    """Masked visual/action episode encoder; no hand-coded geometry moments."""
    def __init__(self,masked_layers=False,action_dim=5,base_z_dim=16,latent_dim=1):
        super().__init__();self.masked_layers=masked_layers;self.base_z_dim=base_z_dim
        self.temporal=nn.Sequential(nn.Conv1d(2*DIM+base_z_dim+action_dim,128,5,stride=2,padding=2),nn.LeakyReLU(.2),nn.Conv1d(128,128,5,stride=2,padding=2),nn.LeakyReLU(.2),nn.Conv1d(128,128,3,padding=1),nn.LeakyReLU(.2))
        self.head=nn.Sequential(nn.Linear(256+2*DIM+base_z_dim,128),nn.LeakyReLU(.2))
        self.mu=nn.Linear(128,latent_dim);self.logvar=nn.Linear(128,latent_dim)
        nn.init.constant_(self.logvar.bias,-3)

    def forward(self,visual,actions,context,bz,lengths):
        if self.base_z_dim == 0:
            bz = visual.new_empty((len(visual), 0))
        elif bz.shape[-1]!=self.base_z_dim:
            raise ValueError('Private encoder received an incompatible base latent')
        t=actions.shape[1];valid=torch.arange(t,device=actions.device)[None]<lengths[:,None]
        x=torch.cat([visual[:,:t],context[:,:t],bz[:,None].expand(-1,t,-1),actions],-1)*valid[...,None]
        if self.masked_layers:
            h=x.transpose(1,2);n=lengths
            for i in range(0,len(self.temporal),2):
                conv=self.temporal[i];h=self.temporal[i+1](conv(h))
                if conv.stride[0]==2:n=(n+1)//2
                keep=torch.arange(h.shape[-1],device=h.device)[None]<n[:,None]
                h=h*keep[:,None]
        else:h=self.temporal(x.transpose(1,2));n=(lengths+3)//4
        mask=torch.arange(h.shape[-1],device=h.device)[None]<n[:,None]
        avg=(h*mask[:,None]).sum(-1)/n.clamp_min(1)[:,None]
        mx=h.masked_fill(~mask[:,None],-1e4).amax(-1)
        pooled=self.head(torch.cat([avg,mx,visual[:,0],context[:,0],bz],-1))
        return self.mu(pooled),self.logvar(pooled).clamp(-7,2)

class SkillPolicy(nn.Module):
    def __init__(self,base,adapter_config=None,encoder_layer_masks=False,initialize_discriminator=False,
                 *,spatial_grid_size=0,orientation_moments=False,actor_factory=ActionAdapter):
        super().__init__();base.eval().requires_grad_(False)
        self.visual_precision=getattr(base,'visual_precision','legacy');self.full_fp32=getattr(base,'full_fp32',False)
        self.base_vision=base.vision
        self.vision=deepcopy(base.vision).requires_grad_(True)
        if spatial_grid_size:
            self.enable_spatial_grid(spatial_grid_size)
        if orientation_moments:
            self.vision.enable_orientation_moments()
        self.actor=actor_factory(base,adapter_config)
        adapter = self.actor.config
        self.encoder=PrivateEncoder(encoder_layer_masks,base.config.action_dim,
                                    0 if adapter.replace_base_latent else base.config.z_dim, adapter.new_z_dim)
        self.discriminator=SkillDiscriminator(base.generator,source=base.discriminator.state_dict() if initialize_discriminator else None,context_dim=DIM)
        self.frozen_reference=fingerprint(self.base_vision,self.actor.base,self.actor.original_encoder)

    def enable_spatial_grid(self,size):
        original=self.vision
        reference=next(original.parameters())
        with torch.random.fork_rng(devices=[]):
            expanded=VisualMemory(dim=original.memory.hidden_size,precision=original.precision,
                                  view_count=original.view_count,spatial_grid_size=size)
        expanded=expanded.to(device=reference.device,dtype=reference.dtype)
        result=expanded.load_state_dict(original.state_dict(),strict=False)
        if result.missing_keys!=['spatial_projection.weight'] or result.unexpected_keys:
            raise ValueError('Expected exactly one new skill spatial projection')
        self.vision=expanded

    def train(self,mode=True):
        super().train(mode)
        self.base_vision.eval();self.actor.base.eval();self.actor.original_encoder.eval()
        return self

    def assert_frozen(self):
        assert fingerprint(self.base_vision,self.actor.base,self.actor.original_encoder)==self.frozen_reference


BASE_FORMAT='visual_latent16_base_v1'
SKILL_FORMAT='visual_latent16_skill_v1'


def checkpoint_info(model,info=None):
    """Attach dimensions explicitly; no shape guessing for new checkpoints."""
    result=dict(info or {})
    if isinstance(model,BasePolicy):
        config=model.config;vision=model.vision
    else:
        config=model.actor.base_config;vision=model.base_vision
        adapter = asdict(model.actor.config)
        if not adapter["replace_base_latent"]:
            del adapter["replace_base_latent"]
        result.update(frozen_reference=model.frozen_reference,
                      adapter_config=adapter,
                      encoder_layer_masks=getattr(model.encoder,'masked_layers',False))
        if hasattr(model, 'waypoint_ablation_mode'):
            result['waypoint_ablation_mode'] = model.waypoint_ablation_mode
        if model.vision.precision != vision.precision:
            result['skill_visual_precision']=model.vision.precision
        if model.vision.spatial_grid_size:
            result['skill_spatial_grid_size']=model.vision.spatial_grid_size
        if model.vision.orientation_readout is not None:
            result['skill_orientation_moments'] = True
        if model.vision.spatial_context_dilation:
            result['skill_spatial_context_dilation'] = model.vision.spatial_context_dilation
        if model.vision.grasp_heading is not None:
            result['skill_grasp_heading'] = True
    result.update(z_dim=config.z_dim,action_dim=config.action_dim,
                  view_count=vision.view_count,visual_precision=model.visual_precision,
                  full_fp32=model.full_fp32,pixel_inputs_only=True,
                  model_config=asdict(config))
    return result


def inference_checkpoint(model,task,step,info=None):
    """Optimizer/resume dictionaries may extend this exact inference schema."""
    return dict(format=BASE_FORMAT if task=='base' else SKILL_FORMAT,
                task=task,step=step,model=model.state_dict(),
                info=checkpoint_info(model,info))


def load_base(path,device='cpu',*,expected_z_dim=16,allow_legacy_2d=False):
    x=torch.load(path,map_location=device,weights_only=False)
    legacy=x['format']=='visual_cube_base_v1'
    if legacy:
        assert allow_legacy_2d and expected_z_dim==2,'Legacy2D checkpoints require explicit compatibility mode'
    else:assert x['format']==BASE_FORMAT,'Wrong RGB base checkpoint format'
    info=x.get('info',{})
    z_dim=2 if legacy else info['z_dim']
    assert z_dim==expected_z_dim,'Checkpoint base latent dimension mismatch'
    precision=info.get('visual_precision','legacy');full_fp32=info.get('full_fp32',False)
    inference_numerics(full_fp32)
    action_hidden=info['model_config']['hidden'] if not legacy else ModelConfig.hidden
    model=BasePolicy(precision,full_fp32,info.get('action_dim',5),info.get('view_count',2),z_dim,
                     route_feature=legacy,action_hidden=action_hidden).to(device)
    model.image_size=info.get('image_size')
    if not legacy:
        assert info.get('pixel_inputs_only') is True
        assert info['model_config']['route_feature'] is False,'New learned latent has no assigned route/sign feature'
        assert info['model_config']==asdict(model.config),'Saved model architecture mismatch'
    model.load_state_dict(x['model'])
    return model,x


def load_skill(path,base,device='cpu',*,allow_legacy_2d=False):
    x=torch.load(path,map_location=device,weights_only=False)
    legacy=x['format']=='visual_cube_skill_v1'
    info=x.get('info',{})
    if legacy:
        assert allow_legacy_2d and base.config.z_dim==2,'Legacy2D skill requires explicit compatibility mode'
    else:
        assert x['format']==SKILL_FORMAT,'Wrong RGB skill checkpoint format'
        assert info['z_dim']==base.config.z_dim,'Skill/base latent dimension mismatch'
        assert info['action_dim']==base.config.action_dim
        assert info['view_count']==base.vision.view_count
        assert info['pixel_inputs_only'] is True
        assert info['model_config']==asdict(base.config),'Skill/base architecture mismatch'
        assert info['adapter_config']['sign_feature'] is False,'New learned private latent has no assigned sign feature'
    assert info.get('visual_precision','legacy')==base.visual_precision,'Skill/base visual architecture mismatch'
    assert info.get('image_size',128)==(getattr(base,'image_size',None) or 128),'Skill/base RGB resolution mismatch'
    expected=fingerprint(base.vision,base.generator,base.encoder)
    assert info.get('frozen_reference')==expected,'Skill was trained with a different frozen base'
    if info.get('waypoint_ablation_mode') is not None:
        from .waypoint_ablation import build_policy
        model=build_policy(base,AdapterConfig(**info['adapter_config']),info['waypoint_ablation_mode'],
                           info.get('encoder_layer_masks',False),initialize_discriminator=False)
    else:
        model=SkillPolicy(base,info.get('adapter_config'),info.get('encoder_layer_masks',False))
    skill_precision=info.get('skill_visual_precision')
    if skill_precision is not None:
        widening={'fine':'fine_wide','fine_wide':'fine_wider'}
        assert widening.get(base.visual_precision)==skill_precision,'Unsupported skill RGB architecture'
        model.vision=VisualMemory(precision=skill_precision,view_count=base.vision.view_count)
    if info.get('skill_spatial_grid_size'):
        model.enable_spatial_grid(info['skill_spatial_grid_size'])
    if info.get('skill_orientation_moments'):
        model.vision.enable_orientation_moments()
    if info.get('skill_spatial_context_dilation'):
        model.vision.enable_spatial_context(info['skill_spatial_context_dilation'])
    if info.get('skill_grasp_heading'):
        model.vision.enable_grasp_heading()
    model=model.to(device)
    model.load_state_dict(x['model']);model.assert_frozen()
    return model,x
