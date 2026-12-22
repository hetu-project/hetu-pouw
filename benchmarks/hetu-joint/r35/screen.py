"""Randomized timing sweep. Standard operators only, reference outputs required."""
import os,sys,subprocess,random,json,time,statistics
from pathlib import Path
import nvenergy as nv
card=int(sys.argv[1]); name=sys.argv[2]; stage_set=list(map(int,sys.argv[3]))
path=Path('raw')/name
nv.init()
assert int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(card)
sys.path.insert(0,str(Path('r34').resolve()))
import torch,ops,compare,route
from functools import partial
def guard():
    assert nv.temp_c(card)<83 and not Path('STOP').exists()
    free,total=torch.cuda.mem_get_info()
    assert total-free-torch.cuda.memory_reserved()<3600*1024**2
def trial():
    path.mkdir()
    assert nv.physical_index(0)==card
    if stage_set!=[3]:assert '/r35/pipes/' in sys.modules['pearl_gemm'].__file__
    ops.start()
    torch.manual_seed(35103+card)
    r=random.Random(35103+card)
    m=65536;k=3584;n=37888
    a=torch.randint(-16,17,(m,k),device='cuda',dtype=torch.int8)
    b=torch.randint(-16,17,(n,k),device='cuda',dtype=torch.int8)
    sa=torch.full((m,),.001,dtype=torch.float32,device='cuda')
    sb=torch.full((n,),.001,dtype=torch.float32,device='cuda')
    ref=ops.mat(False,a,b,sa,sb)
    ops.joint=compare.alternate['pearl_gemm_noisy']
    def measure(f,iterations):
        for _ in range(4):f()
        torch.cuda.synchronize()
        e=nv.energy_mj(card);t=time.monotonic()
        for _ in range(iterations):f()
        torch.cuda.synchronize()
        ms=(time.monotonic()-t)*1000/iterations
        en=(nv.energy_mj(card)-e)/1000/iterations
        compare.queue.flush()
        return ms,en
    with (path/'screen.jsonl').open('x') as out:
        def log(lbl,tag,cy,ms,en,exact):
            out.write(json.dumps(dict(card=card,group=lbl,tag=tag,r=cy,ms=ms,j=en,exact=exact))+'\n');out.flush()
        if card in [0,2]:
            for data in [a,b]:
                key=torch.randint(0,256,(32,),dtype=torch.uint8,device='cuda')
                x=data.view(torch.uint8)
                buf=torch.empty(route.go.get_required_scratchpad_bytes(x.numel()),dtype=torch.uint8,device='cuda')
                v=torch.empty_like(key);target=torch.empty_like(key)
                route.go.tensor_hash(x,key,target,buf)
                schemes=[(th,st)for th in [128,256]for st in [2,3,4]]
                for cy in range(3):
                    r.shuffle(schemes)
                    for th,st in schemes:
                        guard()
                        f=partial(route.go.tensor_hash,x,key,v,buf,threads_per_block=th,num_stages=st)
                        f();same=torch.equal(v,target)
                        ms,en=measure(f,100)
                        log('transfer'+str(len(x)),f'T{th}S{st}',cy,ms,en,same and torch.equal(v,target))
        schemes=[(stage,w)for stage in stage_set for w in [12,14,16,18,19,20,22,24,26,28,32]]
        for cy in range(3):
            r.shuffle(schemes)
            for stage,w in schemes:
                guard()
                compare.alternate['noisy_gemm']=partial(route.original,pipeline_stages=stage,swizzle=w,swizzle_n_maj=False)
                f=lambda:ops.mat(True,a,b,sa,sb)
                z=f()
                same=torch.equal(z,ref)
                del z
                ms,en=measure(f,18)
                log('matrix',f'S{stage}M{w}',cy,ms,en,same)
            print('completed',card,cy,flush=True)
    ops.finish();(path/'pass').write_text('complete')
with torch.inference_mode():trial()
