import pp,json,time,torch as t
from safetensors import safe_open
from pathlib import Path
t.set_grad_enabled(False);D='/workspace/hetu-poci/step4/data/';import numpy as np
W={}
for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cuda') as f:
        for k in f.keys():
            if k.startswith('model.layers.15.mlp'):W[k.split('.')[4][0]]=f.get_tensor(k)
raw=np.fromfile(D+'trace.bin','<u2',count=512*55296,offset=15*512*55296*2).reshape(512,-1)
bf=lambda a:t.from_numpy(a.astype(np.int32)).to(t.uint16).view(t.bfloat16).cuda().contiguous()
mid=bf(raw[:,4096:8192]);g=bf(raw[:,8192:22528]);u=bf(raw[:,22528:36864]);nw=bf(np.fromfile(D+'w15.n2','<u2'))
x=t.nn.functional.rms_norm(mid,(4096,),nw,eps=1e-5).repeat(16,1);p=(t.nn.functional.silu(g)*u).repeat(16,1);m=len(x);print('rows',m)
def nat(a,w):
    q=lambda v:(lambda s:((v.float()/s).clamp(-448,448).to(t.float8_e4m3fn),s))(v.abs().amax(1,keepdim=True).float()/448)
    (a,s),(w,r)=q(a),q(w);return t._scaled_mm(a,w.T,scale_a=s,scale_b=r.T,out_dtype=t.bfloat16,use_fast_accum=False)
for name,a,w in (('gate_up',x,t.cat((W['g'],W['u']))),('down',p,W['d'])):
    M=pp.Mine(m);t0=time.time();q=M.prep(w);t1=time.time();o=q.run(a).c.clone();t.cuda.synchronize();print(name,'B prep s',round(t1-t0,2),'first run s',round(time.time()-t1,2),'finite',bool(o.isfinite().all()))
    ref=(a.float()@w.float().T);rel=lambda y:float((y.float()-ref).norm()/ref.norm())
    print('  rel err vs fp32: native fp8 %.5f  pearl pow %.5f'%(rel(nat(a,w)),rel(o)))
    same=lambda y:float((y.view(t.uint16)==o.view(t.uint16)).double().mean())
    print('  rerun identical',same(q.run(a).c));q2=M.prep(w,pp.header(1_700_000_777));print('  other header identical frac',same(q2.run(a).c))
    b=a.clone();b[-1]=b[0]*1.5;print('  one other row changed: identical frac of untouched rows',float((q.run(b).c[:-1].view(t.uint16)==o[:-1].view(t.uint16)).double().mean()))
    def tm(f,n=20):
        for _ in range(3):f()
        t.cuda.synchronize();s=time.time()
        for _ in range(n):f()
        t.cuda.synchronize();return round((time.time()-s)/n*1e3,3)
    print('  ms: native',tm(lambda:nat(a,w)),'pow',tm(lambda:q.run(a)),{k:tm(f) for k,f in (('prequant',lambda:q.stage_prequant(a)),('commit',q.stage_commit),('noise',q.stage_prepare),('gemm',q.stage_gemm))})
print('mem GB',t.cuda.max_memory_allocated()/1e9)
