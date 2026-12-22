"""A small follow-up numerical check, not a timed run. No mining credit assigned to padded rows."""
import os,subprocess
import nvenergy as nv
i=2
assert int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(i)
import torch,dense,ops,json,gc
from pathlib import Path
assert nv.physical_index(0)==i
orig=dense.Fused.linear
def expand(self,x):
    # Only ordinary decode calls are padded. Eligibility is unchanged.
    rows=x.numel()//self.k
    if rows>=128:return orig(self,x)
    assert rows==8 and not ops.config.should_use_noisy_gemm(128,self.n,self.k)
    padded=torch.nn.functional.pad(x.view(rows,self.k),(0,0,0,128-rows))
    return orig(self,padded)[:rows].contiguous().view(*x.shape[:-1],self.n)
root=Path('raw/DC');root.mkdir()
with torch.inference_mode(),(root/'validation.jsonl').open('x') as file:
    ops.start()
    try:
        torch.manual_seed(83204)
        for a in 'qd':
            m=dense.Model(a);m.patch()
            ids,gold,_=m.inputs(8,512,5100)
            for route in ['original','pad128']:
                dense.Fused.linear=orig if route=='original' else expand
                m.configure('D');target=m.step(ids,16)
                if route=='original':stock=target
                for k in ['D','H','G']:
                    m.configure(k)
                    for j in range(3):
                        z=m.step(ids,16)
                        assert m.macs==m.count(8,512)
                        out=dict(model=a,route=route,arm=k,trial=j,mac=m.macs,stock_topdiff=int((stock.argmax(-1)!=z.argmax(-1)).sum()),**m.stats(z,target,gold))
                        file.write(json.dumps(out)+'\n');file.flush()
                print(a,route,'ok',flush=True)
            del z,stock,target,m;gc.collect();torch.cuda.empty_cache()
        (root/'pass').write_text('complete')
    finally:
        dense.Fused.linear=orig
        ops.finish()
