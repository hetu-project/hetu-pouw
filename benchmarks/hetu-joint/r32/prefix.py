"""Controls for feedback from greedy decoding. First step always uses original default path."""
from pathlib import Path
import os,sys,time,gc,json,subprocess,contextlib
import nvenergy as nv
alias=sys.argv[1];root=Path('raw')/sys.argv[2];gpu=int(sys.argv[3])
assert int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(gpu)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,ops,dense
from torch.nn.attention import sdpa_kernel,SDPBackend
import torch.nn.functional as F
assert nv.physical_index(0)==gpu
@contextlib.contextmanager
def mode(name):
    if name=='DETERMINISTIC':
        with torch.backends.cudnn.flags(enabled=True,deterministic=True):
            torch.use_deterministic_algorithms(True)
            try:yield
            finally:torch.use_deterministic_algorithms(False)
    elif name=='DEFAULT':yield
    else:
        with sdpa_kernel(getattr(SDPBackend,name)):yield
def run(x,route,force=None):
    m.macs=m.hits=0
    t=m.net(input_ids=x,use_cache=True,past_key_values=None,logits_to_keep=1)
    scores=[t.logits[:,-1,:]]
    with mode(route):
        for j in range(15):
            assert not Path('STOP').exists()
            take=force[:,j:j+1] if force is not None else scores[-1].argmax(-1,keepdim=True)
            t=m.net(input_ids=take,past_key_values=t.past_key_values,use_cache=True,logits_to_keep=1)
            scores.append(t.logits[:,-1,:])
    v=torch.stack(scores,dim=1);assert v.isfinite().all()
    return v
def record(**d):
    print(json.dumps(d),file=file,flush=True)
def compare(x,b):
    diff=(x.argmax(-1)!=b.argmax(-1))
    return dict(score_diff=int((x!=b).sum()),token_changes=int(diff.sum()),different_sequences=int(diff.any(-1).sum()),maxdiff=(x.float()-b.float()).abs().max().item(),changes_by_step=diff.sum(0).tolist())
sdpa=F.scaled_dot_product_attention
def inspect(*args,**kw):
    global counter
    step,layer=divmod(counter,m.depth);counter+=1
    default=sdpa(*args,**kw)
    if layer in (0,m.depth//2,m.depth-1) and step in (1,5,10,15):
        with mode('FLASH_ATTENTION'):flash=sdpa(*args,**kw)
        def promote(x):return x.float() if torch.is_tensor(x) and x.is_floating_point() else x
        with mode('MATH'):
            math=sdpa(*[promote(x)for x in args],**{k:promote(v)for k,v in kw.items()})
        record(kind='operator',alias=alias,batch=batch,layer=layer,step=step,numel=default.numel(),
            sumsq_math=float(math.square().sum()),auto_sse=float((default.float()-math).square().sum()),
            flash_sse=float((flash.float()-math).square().sum()),diff=int((flash!=default).sum()))
    return default
root.mkdir()
with torch.inference_mode(),(root/'prefix.jsonl').open('x')as file:
    torch.manual_seed(18470);ops.start()
    try:
        m=dense.Model(alias);m.patch();m.configure('D')
        for batch in (8,32):
            for offset in (5100,9021,9612):
                print(batch,offset,flush=True)
                x,_,_=m.inputs(batch,512,offset)
                if offset==5100:
                    counter=0;F.scaled_dot_product_attention=inspect
                try:base=run(x,'DEFAULT')
                finally:F.scaled_dot_product_attention=sdpa
                true=base.argmax(-1)
                reference=run(x,'MATH',true)
                for k in ('DEFAULT','FLASH_ATTENTION','DETERMINISTIC','MATH'):
                    try:
                        if k=='MATH':v=reference
                        else:v=run(x,k,true)
                        w=run(x,k,true)
                        z=run(x,k)
                        assert torch.equal(v[:,0],base[:,0]) and torch.equal(z[:,0],base[:,0])
                        record(kind='pred',alias=alias,backend=k,batch=batch,offset=offset,positions=batch*15,
                          fixed=compare(v,base),repeat=compare(v,w),feedback=compare(z,base),vs_math=compare(v,reference))
                        del v,w,z
                    except RuntimeError as exc:
                        record(kind='error',alias=alias,backend=k,batch=batch,offset=offset,message=str(exc)[:300])
                del base,reference,true
        (root/'pass').write_text('ok')
    finally:ops.finish()
