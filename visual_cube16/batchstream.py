"""Resumeable shuffled dataset batches, including permutation/cursor/RNG."""
import torch
from torch.utils.data import default_collate

class BatchStream:
    def __init__(self,dataset,batch,seed,weights=None):
        self.dataset=dataset;self.batch=min(batch,len(dataset));self.rng=torch.Generator().manual_seed(seed)
        self.weights = weights
        self.permutation=self._sample();self.cursor=0
    def _sample(self):
        if self.weights is not None:
            return torch.multinomial(self.weights,len(self.dataset),replacement=True,generator=self.rng)
        return torch.randperm(len(self.dataset),generator=self.rng)
    def __iter__(self):return self
    def __next__(self):
        if self.cursor+self.batch>len(self.dataset):
            self.permutation=self._sample();self.cursor=0
        ids=self.permutation[self.cursor:self.cursor+self.batch];self.cursor+=self.batch
        return default_collate([self.dataset[int(i)] for i in ids])
    def current_indices(self):
        return self.permutation[self.cursor-self.batch:self.cursor]
    def state_dict(self):return {'permutation':self.permutation,'cursor':self.cursor,'rng':self.rng.get_state()}
    def load_state_dict(self,state):
        assert len(state['permutation'])==len(self.dataset)
        self.permutation=state['permutation'].cpu();self.cursor=int(state['cursor']);self.rng.set_state(state['rng'].cpu())
