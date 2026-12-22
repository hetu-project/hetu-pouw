"""Isolated arithmetic unit test with deliberately nonzero third digits.
This unit exercises real GPU integer tensor cores and an independent reference.
This is not a benchmark of the integrated CUDA dispatch or measured mining work.
"""
import torch, json, sys
from pathlib import Path
def one(tag,x,y,l,t):
    m,n=x.shape[0],y.shape[0]
    def digits(z):
        lo=z.to(torch.int8);q=(z-lo.int())//256
        md=q.to(torch.int8);h=((q-md.int())//256).to(torch.int8)
        assert torch.equal(z,lo.int()+256*(md.int()+256*h.int()))
        return lo,md,h
    a=digits(x); b=digits(y)
    exact=(x.double()@t.double().T+l.double()@y.double().T).long()
    def mm(i):
        return torch._int_mm(a[i],t.T)+torch._int_mm(l,b[i].T)
    low=(mm(0)+256*mm(1)).int()
    use=(a[2].view(m//128,-1).ne(0).any(1)[:,None]|b[2].view(n//256,-1).ne(0).any(1)[None,:])
    out=low.clone()
    for i,j in use.nonzero().tolist():
        u=slice(i*128,i*128+128);v=slice(j*256,j*256+256)
        h=torch._int_mm(a[2][u],t[v].T)+torch._int_mm(l[u],b[2][v].T)
        out[u,v]+=h<<16
    assert torch.equal(exact.int(),out)
    return dict(tag=tag,tiles=use.numel(),fallback=int(use.sum()),bad_two=int((low!=exact.int()).sum()),bad_adaptive=int((out!=exact.int()).sum()),N=out.numel())
def stress():
    torch.manual_seed(3756)
    m,n=512,1024
    def r(h):return torch.randint(-32,32,(h,128),dtype=torch.int8,device='cuda')
    l,t=r(m),r(n)
    a=torch.randint(-32896,32640,(m,128),device='cuda',dtype=torch.int32)
    b=torch.randint(-32896,32640,(n,128),device='cuda',dtype=torch.int32)
    a[0,0]=32639;b[-1,-1]=-32896
    out=[one('lower-and-upper',a,b,l,t)]
    a[0,0]=32640;out.append(one('first-row-positive',a,b,l,t))
    b[-1,-1]=-32897;out.append(one('cross',a,b,l,t))
    a[0,0]=0;out.append(one('last-col-negative',a,b,l,t))
    b[-1,-1]=0;out.append(one('reset',a,b,l,t))
    a[:,0]=2424832;b[:,-1]=-2424832
    out.append(one('all-wide',a,b,l,t))
    assert [r['fallback']for r in out]==[0,4,7,4,0,16]
    return out
if __name__=='__main__':
    with torch.inference_mode():Path(sys.argv[1]).write_text(json.dumps(stress(),indent=1))
