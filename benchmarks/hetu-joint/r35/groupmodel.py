"""Offline resident measurements. Scheduling, copies and local scratch space only."""
import sys,os,re
from pathlib import Path
sys.path.insert(0,str(Path('r34').resolve()))
import torch,compare,route,ops,functools
from compare import queue
go=route.go
base_read=go.tensor_hash
base_upload=go.make_pow_target_tensor
def packed(value,device="cuda"):
    # The original function writes eight uint32 words one at a time.
    # Transfer the same eight words together, with host memory retained by the event.
    assert queue.active is not None
    h=base_upload(value,device='cpu').pin_memory()
    queue.active.append(h)
    return h.to(device,non_blocking=True)
class Model(compare.Model):
    def patch(self):
        self.arm='D';self.checking=False
        super().patch()
        self.index={int(op.weight.data_ptr()):(op.l,op.name)for op in self.items}
        assert len(self.index)==112
        self.routes=[(i,p)for i in range(28)for p in ('qog' if i<4 else 'g')]
    def configure(self,mode):
        m=re.fullmatch(r'([A-Z]*?)([0-9]*)(U4|D)',mode)
        assert m,mode
        tag,w,q=m.groups()
        assert tag in ['','H','E','T','F','L','A','V','B','C','P','G']
        assert q=='U4' or tag in ['', 'A']
        width=int(w or 24)
        super().configure(f'AVM{width}'+q)
        self.arm=mode
        if tag in ('E','B','C','F','P'):
            assert '/r35/grouped/' in sys.modules['pearl_gemm'].__file__
        new=tag in ['H','L','E','F','V','P','C']
        self.fast_read=new or tag=='T'
        self.fast_copy=new or tag=='G'
        # In grouped only, both slots 2 and 4 use three inner stages.
        stage=2 if tag in ['B','C','E'] else 4 if tag in ['F','P'] else 3
        def upload(value,device='cuda'):
            if not self.fast_copy:return base_upload(value,device)
            result=packed(value,device)
            if self.checking:
                assert torch.equal(result,base_upload(value,device))
                self.checked_words+=1
            return result
        def read(x,key,target,scratch):
            if self.fast_read:
                base_read(x,key,target,scratch,threads_per_block=256,num_stages=2)
                if self.checking:
                    ref=torch.empty_like(target)
                    base_read(x,key,ref,scratch)
                    assert torch.equal(target,ref)
                    self.checked_reads+=1
            else:base_read(x,key,target,scratch)
        def matrix(**kw):
            assert kw['run_noising_A'] and kw['run_noising_B'] and not kw['skip_reduction'] and not kw['skip_denoising']
            b=kw['B']
            l,k=self.index[int(b.data_ptr())]
            assert kw['A'].shape==(self.rows,3584) and b.shape==({'g':37888,'q':4608,'o':3584}[k],3584)
            self.traced.append((l,k))
            if k=='g':
                kw.update(swizzle=width,swizzle_n_maj=False,pipeline_stages=stage)
            return route.original(**kw)
        compare.alternate.update(noisy_gemm=matrix,tensor_hash=read,make_pow_target_tensor=upload)
    def step(self,ids,steps=1):
        self.rows=ids.numel();self.traced=[];self.checked_reads=self.checked_words=0
        z=super().step(ids,steps)
        assert self.traced==(self.routes if self.arm.endswith('U4') else [])
        assert self.macs==self.rows*3919577088*(self.arm.endswith('U4'))
        if self.checking and self.arm.endswith('U4'):
            assert self.checked_words==36*int(self.fast_copy) and self.checked_reads==72*int(self.fast_read)
        return z
