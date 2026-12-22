"""Crossover of ordinary and selected-layer generation. No energy claims from this check."""
import os,sys,json,time,gc,subprocess
import nvenergy as nv
from pathlib import Path
slot=int(sys.argv[1]);i=int(sys.argv[3]) if len(sys.argv)>3 else slot;root=Path('raw')/sys.argv[2]
assert int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(i)
import torch,dense,stable,ops
assert nv.physical_index(0)==i
torch.manual_seed(2026+slot)
alias='qd'[slot%2]
batch=[8,8,32,32][slot]
gates=['G8','G5','G21','G14'][slot]
with torch.inference_mode(), (root/f'r{slot}.jsonl').open('x')as f:
    ops.start()
    try:
        m=stable.Model(alias);m.patch()
        for cycle,offset in enumerate([5100,9021,9612]):
            ids,_,_=m.inputs(batch,512,offset)
            m.configure('D')
            prev=dense.Model.step(m,ids,16)
            ref=m.step(ids,16)
            assert bool((ref[:,0]==prev[:,0]).all())
            for path,k in [('default','D'),('fixed','D'),('fixed',gates)]:
                m.configure(k)
                fn=dense.Model.step if path=='default' else stable.Model.step
                target=prev if path=='default' else ref
                print(alias,batch,offset,path,k,flush=True)
                for trial in range(4):
                    assert not Path('STOP').exists() and nv.temp_c(i)<83
                    torch.cuda.synchronize()
                    start=time.perf_counter();out=fn(m,ids,16)
                    torch.cuda.synchronize();seconds=time.perf_counter()-start
                    assert m.macs==m.count(batch,512)
                    assert bool(out.isfinite().all())
                    z=(out!=target).flatten(2).sum(-1)
                    def td(a,b):return int((a.argmax(-1)!=b.argmax(-1)).sum())
                    item=dict(gpu=i,model=alias,batch=batch,offset=offset,path=path,arm=k,trial=trial,seconds=seconds,
                              changed=int(z.sum()),prefill=int((out[:,0]!=prev[:,0]).sum()),topdiff=td(out,target),vs_original=td(out,prev),
                              maxdiff=float((out-target).abs().max()),sequences=batch,positions=16*batch,
                              logits=out.numel(),mac=m.macs,calls=m.hits)
                    f.write(json.dumps(item)+'\n');f.flush()
        (root/f'ok{slot}').write_text('ok')
    finally:ops.finish()
