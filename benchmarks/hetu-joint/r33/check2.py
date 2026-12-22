"""Boundary test: split the very same IDs, compare against the full 128. No credit."""
import os,subprocess,sys
from pathlib import Path
idx=int(sys.argv[1]); name=sys.argv[2]
p=Path('raw')/name
assert name.isalnum() and not (p/'pass').exists()
mem=int(subprocess.check_output(['nvidia-smi','-i',str(idx),'--query-gpu=memory.used','--format=csv,noheader,nounits']))
assert mem < 768
import nvenergy as nv
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(idx)
import torch,json,ops,fuse2 as fuse
p.mkdir()
with torch.inference_mode(),(p/'check.jsonl').open('x') as out:
    def log(**row):
        out.write(json.dumps(row)+'\n');out.flush();print(row)
    nv.init();assert nv.physical_index(0)==idx
    torch.manual_seed(33114);ops.start()
    try:
        model=fuse.Model('d');model.patch()
        for seed in [22000,33422]:
            ids,gold,_=model.inputs(128,512,seed)
            model.configure('R')
            ref=torch.cat([model.step(t) for t in ids.split(32)])
            for a in ['R','RG','D','G','UP']:
                free,total=torch.cuda.mem_get_info()
                assert total-free-torch.cuda.memory_reserved()<3600*1024**2 and not Path('STOP').exists()
                model.configure(a);z=model.step(ids)
                st=model.stats(z,ref,gold)
                log(seed=seed,gpu=idx,arm=a,**{k:st[k]for k in ('digest','changed','maxdiff','topdiff','correct','logits')})
        n=18944
        g,u=torch.randn((8192,n*2),device='cuda',dtype=torch.bfloat16).chunk(2,dim=-1)
        ref=ops.q7(torch.nn.functional.silu(g)*u)
        for route in [True,False]:
            from fuse import sq; q,s=sq(g,u,model.lut,route)
            log(lut=route,n=q.numel(),changed=int((q!=ref[0]).sum()),scales=int((s!=ref[1]).sum()))
    finally:
        ops.finish()
(p/'pass').write_text('complete')
