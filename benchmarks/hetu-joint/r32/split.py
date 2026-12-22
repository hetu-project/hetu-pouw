"""Paired comparison: 96 ready inputs as 3x32 ordinary vs 1x96 ordinary and selected layers."""
from dense import Model as Base
import torch
class Model(Base):
    def step(self,ids,steps=1):
        assert ids.shape==(96,512) and steps==1
        if self.mode=='D':
            chunks=[Base.step(self,b,1) for b in ids.split(32)]
            assert self.macs==self.hits==0
            return torch.cat(chunks,dim=0)
        return Base.step(self,ids,1)
