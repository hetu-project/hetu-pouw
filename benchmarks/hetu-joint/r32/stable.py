"""Preserve the prefill path. Only 1-token decoding forces the FlashAttention backend."""
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from dense import Model as Base
class Model(Base):
    @staticmethod
    def next_id(z):return z.argmax(-1,keepdim=True)
    def step(self,ids,steps=1):
        if steps==1:return super().step(ids,1)
        self.macs=self.hits=0
        # Same prefill and cache as R31. Change the SDPA policy once for the entire decode.
        a=self.net(input_ids=ids,logits_to_keep=1,past_key_values=None,use_cache=True)
        z=a.logits[:,-1,:]
        logits=[z]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for _ in range(steps-1):
                a=self.net(input_ids=self.next_id(z),logits_to_keep=1,past_key_values=a.past_key_values,use_cache=True)
                z=a.logits[:,-1,:]
                logits.append(z)
        return torch.stack(logits,1)
