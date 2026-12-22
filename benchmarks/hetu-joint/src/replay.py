"""Replay only the selected H matrices independently in the same measurement harness.
No activations, prompts or weights written to disk. No external jobs or submissions."""
import os,time,sys,subprocess,traceback,multiprocessing as mp,gc,json,math
from pathlib import Path
import nvenergy as nv
import experiment as exp
def execute(rank,total,b):
    os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(rank)
    import torch,ops,dense
    exp.torch=torch
    assert nv.physical_index(0)==rank
    torch.set_num_threads(2)
    torch.manual_seed(85204+rank)
    d=Path('raw')/'R4'
    with torch.inference_mode(),(d/('r'+str(rank)+'.jsonl')).open('x') as log:
        state=ops.start()
        exp.write(log,dict(rank=rank,state=state,kind='session'))
        try:
            for a in ('q','d'):
                m=dense.Model(a);m.patch();m.configure('H')
                args=[];original=ops.mat
                def record(active,x,y,sx,sy):
                    if active:args.append((x,y,sx,sy))
                    return original(active,x,y,sx,sy)
                ops.mat=record
                try:
                    for c in [0,1]:
                        ids,_,_=m.inputs(32,512,500+rank*113+c)
                        m.step(ids)
                finally:ops.mat=original
                assert len(args)==2*{'q':13,'d':8}[a]
                assert 2*m.macs==sum(x.shape[0]*x.shape[1]*y.shape[0]for x,y,_,_ in args)
                amount=2*m.macs
                del m,ids;gc.collect();torch.cuda.empty_cache()
                mismatches=[]
                for pack in args:
                    o=original(False,*pack);u=original(True,*pack)
                    mismatches.append(int((o!=u).sum()))
                    del o,u
                exp.write(log,dict(kind='check',model=a,diff=sum(mismatches),calls=len(args),mac=amount))
                def f(t):
                    for pack in args:out=original(True,*pack)
                    return out
                # Each iteration replays two full H-layer sets. Every rank uses the matching S4 inputs.
                n=math.ceil(2*410e12/amount)
                for j in range(4):
                    out,obs=exp.measure(rank,b,f,n,max(2,n//6))
                    exp.write(log,dict(kind='measure',model=a,round=j,calls=len(args)*n,mac=n*amount,**obs))
                    if rank==0:print(a,j,n,obs['s'],obs['j'])
                    del out
                del record,pack,f,args;gc.collect();torch.cuda.empty_cache()
            exp.write(log,dict(kind='complete'))
        finally:ops.finish()
def worker(i,total,b):
    try:execute(i,total,b)
    except BaseException:b.abort();traceback.print_exc();raise
if __name__=='__main__':
    total=4
    for g in range(total):
        assert int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
    ctx=mp.get_context('spawn')
    root=Path('raw/R4');root.mkdir()
    b=ctx.Barrier(total,timeout=210)
    w=[ctx.Process(target=worker,args=(i,total,b))for i in range(total)]
    for p in w:p.start()
    for p in w:p.join()
    assert all(p.exitcode==0 for p in w)
    (root/'pass').write_text('complete')
