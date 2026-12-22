"""R33 DeepSeek. Fuse RoPE and RMS pointwise stages. Keep reduction order and BF16 rounding."""
import sys,types,torch,triton,triton.language as tl
from fuse import Model as Parent
@triton.jit
def _rot(X,C,S,Y,H:tl.constexpr,HD:tl.constexpr,STR:tl.constexpr,L:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    # rows are contiguous within the head axis, original packed stride between tokens
    idx=row*B+tl.arange(0,B)
    col=idx%(H*HD)
    t=idx//(H*HD)
    p=t*STR+col
    u=tl.load(X+p)
    v=tl.load(X+(p^(HD//2)))
    off=(t%L)*HD+col%HD
    c=tl.load(C+off)
    s=tl.load(S+off)
    a=(u.to(tl.float32)*c.to(tl.float32)).to(tl.bfloat16)
    b=(v.to(tl.float32)*s.to(tl.float32)).to(tl.bfloat16)
    neg=tl.where(col%HD<HD//2,-b.to(tl.float32),b.to(tl.float32))
    tl.store(Y+idx,(a.to(tl.float32)+neg).to(tl.bfloat16))
def rotate(q,k,c,s,*a,**kw):
    assert c.shape==s.shape==(1,q.size(2),q.size(3)) and c.is_contiguous() and s.is_contiguous()
    def one(x):
        b,h,l,d=x.shape
        assert x.dtype==torch.bfloat16 and d==128 and x.stride(1)==d and x.stride(0)==l*x.stride(2) and x.stride(2)%128==0
        y=torch.empty((b,l,h,d),dtype=x.dtype,device=x.device)
        assert x.numel()%1024==0
        _rot[(x.numel()//1024,)](x,c,s,y,h,d,x.stride(2),l,1024,enable_fp_fusion=False)
        return y.transpose(1,2)
    return one(q),one(k)
@triton.jit
def _pow(X,Y,BS:tl.constexpr):
    ix=tl.program_id(0)*BS+tl.arange(0,BS)
    val=tl.load(X+ix).to(tl.float32)
    tl.store(Y+ix,val*val)
@triton.jit
def _norm(X,R,W,Y,N:tl.constexpr,B:tl.constexpr):
    ix=tl.program_id(0)*B+tl.arange(0,B)
    fac=tl.load(R+ix//N)
    a=tl.load(X+ix).to(tl.float32)
    w=tl.load(W+ix%N).to(tl.float32)
    val=(a*fac).to(tl.bfloat16)
    tl.store(Y+ix,(val.to(tl.float32)*w).to(tl.bfloat16))
def new_norm(self,x):
    if self.router.mode.startswith('R'):return self.old_norm(x)
    n=x.size(-1)
    assert x.is_contiguous() and x.dtype==torch.bfloat16 and x.numel()%1024==0
    z=torch.empty_like(x,dtype=torch.float32)
    _pow[(x.numel()//1024,)](x,z,1024)
    fac=torch.rsqrt(z.mean(-1,keepdim=True)+self.variance_epsilon)
    y=torch.empty_like(x)
    _norm[(x.numel()//1024,)](x,fac,self.weight,y,n,1024)
    return y
class Model(Parent):
    def patch(self):
        assert self.alias=='d'
        super().patch()
        self.mod=sys.modules[type(self.net.model.layers[0].self_attn).__module__]
        self.old_rotate=self.mod.apply_rotary_pos_emb
        for block in self.net.model.layers:
            for m in [block.input_layernorm,block.post_attention_layernorm]:
                m.router=self
                m.old_norm=m.forward
                m.forward=types.MethodType(new_norm,m)
    def configure(self,mode):
        super().configure(mode)
        if hasattr(self,'mod'):
            self.mod.apply_rotary_pos_emb=self.old_rotate if mode.startswith('R') else rotate
