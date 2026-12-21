import ctypes as c,json,statistics,sys
from pathlib import Path
import torch as t
from safetensors import safe_open
import engine as e

check=c.CDLL('./check.so').replay
check.argtypes=[c.c_void_p]*8+[c.c_int]*3+[c.c_void_p]
dev=int(sys.argv[1])
t.cuda.set_device(dev)
lib=c.CDLL('./trace.so')
fn=lib.project
fn.argtypes=[c.c_void_p]*7+[c.c_int]*6+[c.c_void_p]
with safe_open('shard.safetensors',framework='pt',device=dev) as f:
    emb=f.get_tensor('model.embed_tokens.weight')
    norm=f.get_tensor('model.layers.0.input_layernorm.weight')
    weights=[e.quant(f.get_tensor('model.layers.0.self_attn.'+j+'_proj.weight')) for j in 'kv']
def timed(op):
    start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
    start.record()
    op()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)
def diff(a,b):
    mask=a.view(t.int16)!=b.view(t.int16)
    return [int(mask.sum()),int(mask.any(1).sum())]
def test(ids):
    x,s=e.quant(e.rms(emb[t.tensor(ids,device='cuda')],norm))
    assert x.shape==(8000,4096)
    trace=t.empty((160,998,1024),device='cuda',dtype=t.float32)
    out=t.empty((8000,1024),device='cuda',dtype=t.bfloat16)
    coeff=t.ones(160,device='cuda',dtype=t.int32)
    results=[]
    inv=1./(500000.**(t.arange(0,128,2,dtype=t.float32)/128))
    blend=((8192*inv/(2*t.pi)-1.)/3.).clamp_(0.,1.)
    phase=(t.arange(2000)[:,None]*(inv*(blend+(1-blend)/8.))).cuda()[2:1000,None,:]
    def rotate(z):
        return e.rotate(z.view(998,8,128),(phase.cos(),phase.sin())).reshape(998,1024)
    for side,(w,sw) in enumerate(weights):
        native=e.mm((x,s),(w,sw))[2:1000].contiguous()
        def run(mode):
            rc=fn(*[z.data_ptr() for z in (x,w,s,sw,out,trace,coeff)],8000,1024,4096,mode,-1,-1,t.cuda.current_stream().cuda_stream)
            if rc: raise RuntimeError(rc)
        run(5)
        assert diff(native,out[2:1000])==[0,0]
        times={4:[],5:[]}
        for i in range(15):
            for mode in ((4,5) if i%2==0 else (5,4)):
                times[mode].append(timed(lambda:run(mode)))
        run(5)
        assert bool(t.isfinite(trace).all())
        # All E4M3 products are exact multiples of 2^-18. Even the absolute
        # sum of 4096 terms at max magnitude fits in 48 significant bits.
        X=x[2:1000].float().double()
        W=w.float().double()
        exact=X@W.T
        def scale(z): return ((z.float()*sw.T)*s[2:1000]).bfloat16()
        ideal=scale(exact)
        orig=scale(trace[-1])
        assert diff(native,orig)==[0,0]
        reverse=((trace[-1]*s[2:1000])*sw.T).bfloat16()
        # Diagnostics for matrix-level equalities at native window boundaries.
        windows=trace.view(32,5,998,1024)
        totals=t.zeros_like(trace[0])
        bad=t.zeros((),device='cuda',dtype=t.int64)
        bad_steps=t.zeros_like(bad)
        bad_window=t.zeros_like(bad)
        for h in range(32):
            totals=totals+windows[h,3]
            bad+=(totals.view(t.int32)!=windows[h,4].view(t.int32)).sum()
            a=128*h
            blocks=t.bmm(X[:,a:a+128].reshape(998,4,32).transpose(0,1),
                         W[:,a:a+128].reshape(1024,4,32).permute(1,2,0))
            prior=t.zeros_like(blocks[0])
            for j in range(4):
                bad_steps+=((prior+blocks[j]).float()!=windows[h,j]).sum()
                prior=windows[h,j].double()
            bad_window+=(blocks.sum(0).float()!=windows[h,3]).sum()
        assert int(bad)==0
        errors=t.zeros(3,device='cuda',dtype=t.int32)
        def audit():
            errors.zero_()
            rc=check(*[z.data_ptr() for z in (x[2:1000],w,s[2:1000],sw,trace,native)],None,
                     errors.data_ptr(),998,1024,-1,t.cuda.current_stream().cuda_stream)
            if rc: raise RuntimeError(rc)
        audit()
        costs=[timed(audit) for _ in range(5)]
        # Local projection of the exact integer matrix relation. Fixed seed for reproducibility only.
        gen=t.Generator(device='cuda').manual_seed(998+side)
        signs=t.randint(0,2,(1024,),generator=gen,device='cuda',dtype=t.int64)*2-1
        left=((exact*262144).long()*signs).sum(1)
        right=((X*512).long()*((W*512).long()*signs[:,None]).sum(0)).sum(1)
        assert t.equal(left,right)
        results.append(dict(projection='KV'[side],reference_bad=errors.tolist(),audit_ms=statistics.median(costs),integer_projection_match=True,native_vs_trace=diff(native,orig),
            exact_vs_native=diff(native,ideal),reverse_vs_native=diff(native,reverse),
            post_rope=diff(rotate(native),rotate(ideal)) if not side else None,
            fp32_merge_bad=int(bad),step32_bad=int(bad_steps),window128_bad=int(bad_window),
            trace_bytes=trace.nbytes,median_ms=[statistics.median(times[i]) for i in (4,5)]))
    return results
for i,ids in enumerate(json.loads(Path('inputs.json').read_text())):
    print(json.dumps(dict(gpu=t.cuda.get_device_name(dev),dev=dev,case=i,results=test(ids))),flush=True)
