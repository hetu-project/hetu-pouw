"""One-variable changes to attention backends; no protocol changes."""
import os, sys, json, gc, subprocess, time, contextlib
from pathlib import Path
import nvenergy as nv
gpu=int(sys.argv[1])
assert int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(gpu)
import torch,ops,dense
from torch.nn.attention import sdpa_kernel, SDPBackend
assert nv.physical_index(0)==gpu
def context(backend):
    return contextlib.nullcontext() if backend=='AUTO' else sdpa_kernel(getattr(SDPBackend,backend))
def log(**d):
    print(d,flush=True);out.write(json.dumps(d)+'\n');out.flush()
def compare(z,ref):
    d=(z!=ref).flatten(2).sum(-1)
    idx=d.nonzero()
    return {'positions':int((d!=0).sum()),'changed':int(d.sum()),'different_tokens':int((z.argmax(-1)!=ref.argmax(-1)).sum()),'max':(z.float()-ref.float()).abs().max().item(),'first':int(idx[:,1].min()) if len(idx) else -1}
p=Path('raw')/sys.argv[2];p.mkdir()
with torch.inference_mode(),(p/'test.jsonl').open('x') as out:
    torch.manual_seed(83204);ops.start()
    try:
        for alias in 'dq':
            m=dense.Model(alias);m.patch()
            ids,_,_=m.inputs(8,512,5100)
            m.configure('D')
            baseline=m.step(ids,16)
            for kind in ['AUTO','FLASH_ATTENTION','MATH','EFFICIENT_ATTENTION','AUTO']:
                with context(kind):
                    for arm in ['D','H'] if kind in ['AUTO','FLASH_ATTENTION'] else ['D']:
                        m.configure(arm)
                        try:
                            z=m.step(ids,16)
                            assert z.isfinite().all()
                            if arm=='D':reference=z
                            ref=compare(z,reference);base=compare(z,baseline)
                            v=[]
                            torch.cuda.synchronize()
                            start=time.perf_counter()
                            for j in range(5):
                                assert not Path('STOP').exists() and nv.temp_c(gpu)<83
                                x=m.step(ids,16)
                                v.append(compare(x,reference))
                            log(alias=alias,arm=arm,backend=kind,seconds=time.perf_counter()-start,base=base,ref=ref,repeats=v)
                        except RuntimeError as exc:
                            log(alias=alias,arm=arm,backend=kind,error=str(exc)[:140])
            del baseline,m,ids,z,x,reference
            gc.collect();torch.cuda.empty_cache()
        (p/'pass').write_text('ok')
    finally:ops.finish()
