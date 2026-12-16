"""Original action-space penalties; no simulator, state labels or new model."""
import torch
from cube_addons.losses import reconstruction
from independent_composition.counterfactual_action_loss import action_difference_loss

def reconstruct(pred,target,mask,logits,legacy=False):
    return reconstruction(pred,target,mask,logits,legacy=legacy)

def preserve(rec,prior,reference,mask):
    return (((prior-reference).norm(dim=-1)+(rec-reference).norm(dim=-1))*.5*mask).sum()/mask.sum().clamp_min(1)

def prefix_mse(pred,target,mask,horizon=8):
    m=mask[...,:horizon,None]
    return ((pred[...,:horizon,:]-target[...,:horizon,:]).square()*m).sum()/(m.sum()*pred.shape[-1]).clamp_min(1)

def same_query_pairs(mask):
    """Pair distinct private codes at identical RGB histories/base codes only."""
    b,rows,h=mask.shape;assert rows==18
    local=torch.combinations(torch.arange(6,device=mask.device),r=2)
    local=(local[None]+6*torch.arange(3,device=mask.device)[:,None,None]).reshape(-1,2)
    pairs=(local[None]+18*torch.arange(b,device=mask.device)[:,None,None]).reshape(-1,2)
    valid=mask.any(-1).flatten()
    return pairs[valid[pairs].all(-1)]
