"""Repeated SDPA calls with tensors held fixed, no projection changes."""
import os,sys,subprocess,json,gc,contextlib
from pathlib import Path
import nvenergy as nv
i=3
assert int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(i)
import torch, torch.nn.functional as F, ops,dense
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.profiler import profile,ProfilerActivity
p=Path('raw')/sys.argv[1];p.mkdir()
source=F.scaled_dot_product_attention
def ctx(name):return contextlib.nullcontext() if name=='AUTO' else sdpa_kernel(getattr(SDPBackend,name))
def wrapper(*t,**kw):
    global layer,step
    y=source(*t,**kw)
    if layer==0 and step in [0,1]:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            _=source(*t,**kw)
        print(alias,step,[e.key for e in prof.key_averages()if 'scaled_dot_product' in e.key])
        record(dict(kind='op',model=alias,step=step,names=[e.key for e in prof.key_averages()if 'scaled_dot_product' in e.key]))
    if (step==0 and layer==0) or step in (1,4,6,7,12,14):
        for backend in ['AUTO','FLASH_ATTENTION','CUDNN_ATTENTION']:
            with ctx(backend):
                try:
                    base=source(*t,**kw)
                    count=[(base!=source(*t,**kw)).sum() for it in range(4)]
                    row=dict(kind='check',backend=backend,model=alias,step=step,layer=layer,numel=base.numel(),repeats=torch.stack(count).tolist())
                except RuntimeError as e:row=dict(kind='error',backend=backend,model=alias,step=step,layer=layer,error=str(e)[:120])
                record(row)
    layer+=1
    if layer==m.depth:layer=0;step+=1
    return y
with torch.inference_mode(),(p/'probe.jsonl').open('x')as f:
    def record(r):f.write(json.dumps(r)+'\n')
    ops.start()
    try:
        for alias in 'dq':
            m=dense.Model(alias);m.patch();m.configure('D')
            x,_,_=m.inputs(8,512,5100)
            layer=step=0
            F.scaled_dot_product_attention=wrapper
            z=m.step(x,16)
            assert step==16 and layer==0
            del m,x,z;gc.collect();torch.cuda.empty_cache();f.flush()
        (p/'pass').write_text('ok')
    finally:
        F.scaled_dot_product_attention=source
        ops.finish()
