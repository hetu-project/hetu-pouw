import ctypes as c,torch as t
L=c.CDLL('./actops.so');P=c.c_void_p;L.ratio.argtypes=[P,P,c.c_int,c.c_int,P];L.act.argtypes=[P,P,c.c_int,P,P,c.c_int,P];S=lambda:t.cuda.current_stream().cuda_stream
def ratio(x):
    r=t.empty(len(x),device='cuda');assert x.is_contiguous() and x.dtype==t.bfloat16 and x.data_ptr()%16==0 and not L.ratio(x.data_ptr(),r.data_ptr(),*x.shape,S());return r
def act(g,u,want=False):
    """g,u: n x 14336 (可以是同一矩阵的左右两半)"""
    n=len(g);assert g.shape==u.shape==(n,14336) and g.stride()==u.stride() and g.stride(1)==1 and g.stride(0)%8==0 and g.dtype==u.dtype==t.bfloat16 and g.data_ptr()%16==u.data_ptr()%16==0
    y=t.empty((n,14336),dtype=t.bfloat16,device='cuda');r=t.empty(n,device='cuda') if want else None;assert not L.act(g.data_ptr(),u.data_ptr(),g.stride(0)//8,y.data_ptr(),r.data_ptr() if want else None,n,S());return (y,r) if want else y
def check():
    a=t.arange(65536,device='cuda',dtype=t.int32).to(t.uint16).view(t.bfloat16);a=a[a.isfinite()];one=t.ones_like(a);k=-len(a)%14336     # 所有有限 BF16 数过一遍 silu
    g=t.cat((a,a[:k])).view(-1,14336);bad=int((act(g,t.ones_like(g)).view(t.int16)!=t.nn.functional.silu(g).view(t.int16)).sum())
    x=t.randn(4000,28672,device='cuda',dtype=t.bfloat16)*3;g,u=x[:,:14336],x[:,14336:];y,r=act(g,u,True);z=t.nn.functional.silu(g)*u;q=z.float();w=q.abs().amax(1)/q.pow(2).mean(1).sqrt()
    return dict(silu_all_bf16_diff=bad,rand_diff=int((y.view(t.int16)!=z.view(t.int16)).sum()),ratio_rel_err=float((r/w-1).abs().max()),ratio2=float((ratio(z.contiguous())/w-1).abs().max()))
