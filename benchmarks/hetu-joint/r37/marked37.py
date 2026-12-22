"""H100 R37. Reuse identical per-token W7A7 input and weight quantization,
same fusion and actual full operator. Modes refer to offline arithmetic only."""
import sys,os,re,functools
from pathlib import Path
sys.path.insert(0,str(Path('r34').resolve()))
import torch,compare,route,ops
from compare import queue
go=route.go
base_read=go.tensor_hash
base_upload=go.make_pow_target_tensor
def packed(value,device='cuda'):
    assert queue.active is not None
    h=base_upload(value,device='cpu').pin_memory()
    queue.active.append(h)
    return h.to(device,non_blocking=True)
def recover(kw,order,width):
    for tag,sz in [('AxEBL',kw['A'].shape[0]),('EARxBpEB',kw['B'].shape[0])]:
        kw[tag+'_int32']=torch.zeros((sz,128),device='cuda',dtype=torch.int32)
    kw.update(pipeline_stages=4)
    if order in ('N','M'):kw.update(swizzle_n_maj=order=='N',swizzle=width)
    if order=='S':kw.update(k_blocks_per_split_noising_A=0,k_blocks_per_split_noising_B=0)
class Model(compare.Model):
    def patch(self):
        self.arm='D';self.checking=False
        super().patch()
        self.index={int(op.weight.data_ptr()):(op.l,op.name)for op in self.items}
        assert len(self.index)==112
    def configure(self,mode):
        assert '/r37/marked/' in sys.modules['pearl_gemm'].__file__
        if mode=='D':name='D';order=None;w=0
        elif mode=='E24U4':name='U4';order=None;w=0
        else:
            tag=re.fullmatch(r'([XABM])([NMAS])([0-9]+)T([0-9]+)',mode)
            assert tag,mode
            variant,order,w,nq=tag.groups()
            name='T'+nq;w=int(w)
        super().configure('AVM24'+('D' if name=='D' else 'U4'))
        self.arm=mode
        self.routes=[]
        if name!='D':
            for op in self.items:
                op.active=op.name=='g' or (op.name=='d' and name.startswith('T')) or (op.l<int(name[1:]) and op.name in 'qo')
            self.routes=[(i,p)for i in range(28) for p in (('qo' if i<int(name[1:]) else '')+'g'+('d' if name.startswith('T') else ''))]
        def upload(value,device='cuda'):
            result=packed(value,device)
            if self.checking:
                assert torch.equal(result,base_upload(value,device))
                self.checked_words+=1
            return result
        def read(x,key,target,scratch):
            base_read(x,key,target,scratch,threads_per_block=256,num_stages=2)
            if self.checking:
                ref=torch.empty_like(target)
                base_read(x,key,ref,scratch)
                assert torch.equal(target,ref)
                self.checked_reads+=1
        def matrix(**kw):
            assert kw['run_noising_A'] and kw['run_noising_B'] and not kw['skip_reduction'] and not kw['skip_denoising']
            b=kw['B'];a=kw['A'];l,k=self.index[int(b.data_ptr())]
            n,inner={'g':(37888,3584),'q':(4608,3584),'o':(3584,3584),'d':(3584,18944)}[k]
            assert a.shape==(self.rows,inner) and b.shape==(n,inner)
            self.traced.append((l,k))
            if k=='g':kw.update(swizzle=24,swizzle_n_maj=False,pipeline_stages=2)
            if k=='d':
                if variant in ('B','M'):
                    if not hasattr(self,'temporary37'):
                        self.temporary37=torch.empty((self.rows+3584,128),device='cuda',dtype=torch.int32)
                    assert self.temporary37.shape[0]==self.rows+3584
                    tmp=self.temporary37.zero_()
                    kw.update(AxEBL_int32=tmp[:self.rows],EARxBpEB_int32=tmp[self.rows:],swizzle_n_maj=False,swizzle=w,pipeline_stages=(6 if variant=='M' else 5))
                else:
                    recover(kw,order,w)
                    if variant=='A':kw.update(pipeline_stages=5)
                assert kw['pipeline_stages']==(4 if variant=='X' else 6 if variant=='M' else 5)

            result=route.original(**kw)
            if self.checking:
                alt=ops.mat(False,a,b,kw['A_scales'],kw['B_scales'])
                v=kw['C']
                diff=int((v.view(torch.int16)!=alt.view(torch.int16)).sum())
                self.compared.append([l,k,v.numel(),diff])
                if k=='d' and variant!='Z':
                    data=[]
                    for key in ['AxEBL','EARxBpEB']:
                        var=kw[key+'_int32']
                        line=128 if key=='AxEBL' else 256
                        nz=((var< -32896)|(var>32639)).reshape(-1,line*128).any(-1)
                        data.append([int(var.abs().amax()),int((var.half().int()!=var).sum()),int(nz.sum()),nz.numel()])
                    self.ranges.append([l,*data])
            return result
        compare.alternate.update(noisy_gemm=matrix,tensor_hash=read,make_pow_target_tensor=upload)
    def step(self,ids,steps=1):
        self.rows=ids.numel();self.traced=[];self.checked_reads=self.checked_words=0
        self.compared=[];self.ranges=[]
        z=super().step(ids,steps)
        assert self.traced==self.routes
        assert self.hits==len(self.routes)
        assert self.macs==self.rows*3584*sum({'g':37888,'d':18944,'q':4608,'o':3584}[k] for l,k in self.traced)
        if self.checking:
            assert self.checked_words==len(self.traced) and self.checked_reads==2*len(self.traced)
            assert len(self.compared)==len(self.traced)
        return z
