"""Isolated timing screen of GPU tile order. Never used as scored work."""
import time,os,sys,subprocess,json,random
from pathlib import Path
import nvenergy as nv
card=int(sys.argv[1]);batch=int(sys.argv[2]);name=sys.argv[3]
assert name.isalnum() and batch<=208
if int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.used','--format=csv,noheader,nounits']))>760:raise RuntimeError('busy')
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(card)
import torch,ops
from vllm_miner import gemm_operators as go
from functools import partial
def main():
    nv.init();assert nv.physical_index(0)==card
    ops.start()
    original=go.noisy_gemm
    torch.manual_seed(89104+card)
    m,n,k=512*batch,37888,3584
    h=Path('raw')/name;h.mkdir()
    def guard():
        free,total=torch.cuda.mem_get_info()
        assert total-free-torch.cuda.memory_reserved()<3600*1024**2 and not Path('STOP').exists() and nv.temp_c(card)<83
    try:
        a=torch.randint(-21,22,(m,k),device='cuda',dtype=torch.int8);b=torch.randint(-21,22,(n,k),device='cuda',dtype=torch.int8)
        sa=torch.full((m,),.002,device='cuda');sb=torch.full((n,),.003,device='cuda')
        def call(act):return ops.mat(act,a,b,sa,sb)
        ref=call(False);y=call(True);assert torch.equal(y,ref)
        choices=['D','J']+['N'+str(i) for i in [8,12,16,20,24,28,32,36,37,40,48,56,64,74,96,148]]+['M'+str(i) for i in [16,24,32,40,48,56,64,72,80,96,112,128,160,192,256,384]]
        rng=random.Random(97121+card)
        with (h/'tile.jsonl').open('x') as out:
            for rnd in range(2):
                rng.shuffle(choices)
                for arm in choices:
                    guard()
                    go.noisy_gemm=original if arm in ('D','J') else partial(original,swizzle=int(arm[1:]),swizzle_n_maj=arm[0]=='N')
                    active=arm!='D'
                    y=call(active);same=torch.equal(y,ref)
                    for _ in range(4):call(active)
                    torch.cuda.synchronize()
                    j=nv.energy_mj(card);t=time.perf_counter()
                    for _ in range(28):call(active)
                    torch.cuda.synchronize()
                    s=time.perf_counter()-t;e=(nv.energy_mj(card)-j)/1000
                    z=dict(card=card,batch=batch,arm=arm,cycle=rnd,ms=s*1000/28,J=e/28,exact=same,temp=nv.temp_c(card))
                    out.write(json.dumps(z)+'\n');out.flush()
        (h/'pass').write_text('complete')
    finally:
        go.noisy_gemm=original
        ops.finish()
if __name__=='__main__':
    with torch.inference_mode():main()
