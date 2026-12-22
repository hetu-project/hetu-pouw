"""One-card resident profiler. Timings from CUDA events. Never used for scoring."""
import sys,os,json,time,subprocess,collections,random
from pathlib import Path
sys.path.insert(0,str(Path('r34').resolve()))
import nvenergy as nv
device=int(sys.argv[1]);name=sys.argv[2]
path=Path('raw')/name
nv.init()
assert int(subprocess.check_output(['nvidia-smi','-i',str(device),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(device)
import torch,ops,compare,route
torch.manual_seed(35041)
def test():
    path.mkdir()
    assert nv.physical_index(0)==device
    ops.start()
    model=compare.Model('d');model.patch()
    ids,lab,_=model.inputs(128,512,350001)
    calls=[]
    def mark(fn,name):
        def action(*a,**kw):
            tag=name
            if name=='read':tag='read'+str(a[0].shape[0])+'x'+str(a[0].shape[1])
            if name in ('joint','plain'):
                tag+=str(kw['B'].size(0))+'x'+str(kw['B'].size(1))
            t,u=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            t.record()
            z=fn(*a,**kw)
            u.record()
            calls.append((tag,t,u))
            return z
        return action
    modes=['AVM24D','AVM24U4']
    def profile(m):
        model.configure(m)
        if m.endswith('D'):route.go.gemm=mark(route.go.gemm,'plain')
        else:compare.alternate['noisy_gemm']=mark(compare.alternate['noisy_gemm'],'joint')
    model.configure(modes[0]);ref=model.step(ids)
    for mode in modes:
        model.configure(mode)
        for _ in range(3):out=model.step(ids)
        assert torch.equal(out,ref)
    for fn,label in [('tensor_hash','read'),('generate_noise_factors','prep'),('commitment_hash_from_merkle_roots','combine'),('make_pow_target_tensor','upload')]:
        compare.alternate[fn]=mark(compare.alternate[fn],label)
    with (path/'events.jsonl').open('x') as f:
        for r in range(7):
            for mode in modes[::1 if r%2==0 else -1]:
                assert not Path('STOP').exists() and nv.temp_c(device)<83
                profile(mode)
                calls.clear()
                t,u=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                t.record()
                z=model.step(ids)
                u.record()
                torch.cuda.synchronize();compare.queue.flush()
                assert torch.equal(z,ref)
                items=collections.defaultdict(list)
                for tag,start,end in calls:items[tag].append(start.elapsed_time(end))
                print(r,mode,round(t.elapsed_time(u),3),{k:(len(v),round(sum(v),2))for k,v in items.items()},flush=True)
                f.write(json.dumps(dict(gpu=device,round=r,mode=mode,batch_ms=t.elapsed_time(u),events=items,changed=0,mac=model.macs,calls=model.hits))+'\n')
    ops.finish();(path/'pass').write_text('complete')
if __name__=='__main__':
    with torch.inference_mode():test()
