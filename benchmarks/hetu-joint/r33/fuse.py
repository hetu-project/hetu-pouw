"""R33: inference-side fusion only. No extra GEMM or change to Pearl kernels."""
import torch, triton, triton.language as tl, ops
from triton.language.extra.cuda import libdevice
from dense import Model as Base
import types
@triton.jit
def _sq(g, u, lut, q, s, N:tl.constexpr, BS:tl.constexpr, LUT:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)
    x=tl.arange(0,BS)
    keep=x<N
    gv=tl.load(g+i*(2*N)+x,mask=keep,other=0.)
    uv=tl.load(u+i*(2*N)+x,mask=keep,other=0.)
    if LUT:
        idx=gv.to(tl.uint16,bitcast=True).to(tl.int32)
        sil=tl.load(lut+idx)
    else:
        gf=gv.to(tl.float32)
        sil=tl.div_rn(gf,1.+libdevice.exp(-gf)).to(tl.bfloat16)
    val=(sil.to(tl.float32)*uv.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    peak=tl.max(tl.abs(val),0)
    inv=tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;",constraints="=f,f",dtype=tl.float32,is_pure=True,pack=1,args=[peak+1.e-30])
    out=libdevice.rint(val*(63.*inv))
    tl.store(q+i*N+x,tl.minimum(tl.maximum(out,-63.),63.).to(tl.int8),mask=keep)
    tl.store(s+i,peak*(1./63.))
def table():
    return torch.nn.functional.silu(torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(torch.bfloat16))
def sq(g,u,lut,use_lut=True):
    n=g.shape[-1];m=g.numel()//n
    assert g.stride(-2)==u.stride(-2)==2*n and g.stride(-1)==1 and g.is_contiguous()==False
    a=torch.empty((m,n),device=g.device,dtype=torch.int8)
    s=torch.empty((m,),device=g.device,dtype=torch.float32)
    _sq[(m,)](g,u,lut,a,s,n,triton.next_power_of_2(n),use_lut,num_warps=16)
    return a,s
def fast(self,x):
    r=self.down_proj.op.r
    if r.mode.startswith('R'):return self.old(x)
    g=self.gate_proj(x);u=self.up_proj(x)
    a,s=sq(g,u,r.lut)
    f=self.down_proj.op
    m=a.shape[0];act=f.active and ops.config.should_use_noisy_gemm(m,f.n,f.k)
    out=ops.mat(act,a,f.weight,s,f.scale)
    if act:
        assert m%128==0
        r.macs+=m*f.n*f.k;r.hits+=1
    assert f.bias is None
    return out.reshape(*x.shape[:-1],f.n)
class Model(Base):
    def patch(self):
        super().patch()
        self.lut=table()
        for block in self.net.model.layers:
            mlp=block.mlp;mlp.old=mlp.forward;mlp.forward=types.MethodType(fast,mlp)
    def configure(self,mode):
        name=mode.removeprefix('R') or 'D'
        super().configure(name);self.mode=mode
        if name[:1] in ('T','U') and name[1:].isdigit():
            for op in self.items:
                op.active=(op.name=='g' or (op.name in 'qo' and op.l<int(name[1:])) or (name[0]=='T' and op.name=='d'))
if __name__=='__main__':
    import os
    lut=table()
    for n in [18944,12288]:
        torch.manual_seed(33326)
        g,u=torch.randn((8192,2*n),device='cuda',dtype=torch.bfloat16).chunk(2,dim=-1)
        def ref():return ops.q7(torch.nn.functional.silu(g)*u)
        r,s=ref()
        for which in ['ref','lut','exp']:
            call=ref if which=='ref' else lambda:sq(g,u,lut,which=='lut')
            a,b=call();print(which,n,'changed',int((a!=r).sum()),int((s!=b).sum()))
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(40):call()
            end.record();end.synchronize();print('ms',start.elapsed_time(end)/40)
