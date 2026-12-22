"""A holdout energy reference: repeat the actual selected matrices with no inference model."""
import os,sys,gc,json,subprocess,math
from pathlib import Path
import nvenergy as nv
import experiment as e
from threading import Barrier
a=sys.argv[1];i={'q':2,'d':3}[a];arm={'q':'G20','d':'G12'}[a]
assert int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(i)
import torch,ops,dense
assert nv.physical_index(0)==i
e.torch=torch
root=Path('raw')/sys.argv[2];root.mkdir()
with torch.inference_mode(),(root/'replay.jsonl').open('x') as f:
    torch.manual_seed(96598);ops.start()
    try:
        m=dense.Model(a);m.patch();m.configure(arm)
        actual=[];orig=ops.mat
        def collect(use,x,w,sa,sw):
            if use:actual.append((x,w,sa,sw))
            return orig(use,x,w,sa,sw)
        ops.mat=collect
        x,_,_=m.inputs(96,512,6048)
        m.step(x)
        ops.mat=orig
        assert len(actual)==int(arm[1:])
        mac=m.macs;assert mac==sum(u.shape[0]*w.shape[0]*w.shape[1]for u,w,_,_ in actual)
        del m,x;gc.collect();torch.cuda.empty_cache()
        bad=[]
        for q in actual:
            u=orig(True,*q);w=orig(False,*q)
            bad.append(int((u!=w).sum()));del u,w
        e.write(f,dict(kind='check',model=a,gpu=i,mac=mac,calls=len(actual),arm=arm,changed=sum(bad)))
        def step(_):
            for par in actual:y=orig(True,*par)
            return y
        n=math.ceil(2.6*430e12/mac)
        for j in range(6):
            y,t=e.measure(i,Barrier(1),step,n,max(2,n//5))
            e.write(f,dict(kind='solo',model=a,round=j,mac=n*mac,**t))
            print(j,t['s'],t['j'])
            del y
        (root/'pass').write_text('ok')
    finally:ops.finish()
