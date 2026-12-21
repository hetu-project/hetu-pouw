"""Offline paired ablation; compare every 32-result chunk to the frozen reference."""
import time,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch as t
import engine as e
import fast
import nvenergy as nv
from inputs import load

def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()

def read(name):
    return json.loads(Path(name).read_text())

gpu=1
t.cuda.set_device(gpu)
assert nv.physical_index(gpu)==gpu
rows=np.fromfile('prompts.u32','<u4').reshape(1536,2000).astype(np.int64)
assert hashlib.sha256(Path('prompts.u32').read_bytes()).hexdigest()=='ce906f7acd67c0a7eaba356898a317eee67b50c30fab0b2557bcb932f2eadac2'
ref=list(map(json.loads,Path('fpfull.jsonl').read_text().splitlines()))
expected=read('expected.json')
_,decode,_=load(Path('weights'))
def grade(row,target):
    i=next((j for j,x in enumerate(row) if x in (128001,128008,128009)),64)
    try:return json.loads(decode(row[:i]))==target
    except ValueError:return False

def log(**kw):
    print(json.dumps(kw),flush=True)

def select(variant):
    e.quant=fast.quant if 'Q' in variant else fast.original_quant
    e.rotate=fast.rotate if 'R' in variant else fast.original_rope
    e.B=64 if '64' in variant else 32

def run(variant,offset,size,kind,profile=False):
    select(variant)
    record='plain' not in variant
    overlap='async' in variant
    trace=[]
    step=m.step
    def track(x,start,*args,**kw):
        a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        a.record()
        y=step(x,start,*args,**kw)
        b.record()
        trace.append((start==0,a,b))
        return y
    if profile: m.step=track
    assert size%e.B==0 and offset%32==0
    cps=[]; ys=[]; batches=[]
    e.sync()
    start_unix=time.time()
    joules=nv.energy_mj(gpu)
    begin=prev=time.perf_counter()
    for j in range(offset,offset+size,e.B):
        y,c,_=m.original(rows[j:j+e.B],record,False,overlap=overlap)
        ys.extend(y)
        if record:cps.append(c)
        now=time.perf_counter()
        batches.append(now-prev)
        prev=now
    traces=[a for c in cps for a in (c.result() if overlap else c)]
    e.sync()
    sec=time.perf_counter()-begin
    joules=(nv.energy_mj(gpu)-joules)/1000
    if profile:m.step=step
    hits=[]; hashes=[]
    for j in range(0,size,32):
        idx=(j+offset)//32
        a=ref[idx]
        yy=ys[j:j+32]
        good=[grade(z,v) for z,v in zip(yy,expected[idx*32:(idx+1)*32])]
        got=digest(yy)
        cp=digest(traces[j:j+32]) if record else None
        if got!=a['digest'] or good!=a['passed'] or (record and cp!=a['cp']):
            raise RuntimeError((variant,idx,'token',got==a['digest'],'grade',good==a['passed'],'checkpoint',cp==a['cp']))
        hits.extend(good)
        hashes.append([got,cp])
    log(kind=kind,start=start_unix,end=start_unix+sec,variant=variant,offset=offset,n=size,seconds=sec,joules=joules,
        prefill_ms=sum(a.elapsed_time(b) for p,a,b in trace if p),
        decode_step_ms=sum(a.elapsed_time(b) for p,a,b in trace if not p),
        good=sum(hits),hashes=hashes,times=batches)
    return sec,joules

with t.inference_mode():
    m=e.Model(gpu)
    log(kind='env',gpu=gpu,model=t.cuda.get_device_name(),torch=t.__version__,cuda=t.version.cuda,scale_mul=fast.check())
    run('32',0,64,'warm')
    run('64asyncQR',0,64,'warm')
    if 'profile' in sys.argv:
        for v in ['32','64asyncQR']:
            run(v,64,64,'profile',True)
    if 'pilot' in sys.argv:
        variants=['32','32plain','32async','64','64async','64asyncQ','64asyncQR','32asyncQR']
        for start,vs in [(128,variants),(896,variants[::-1])]:
            for v in vs:run(v,start,64,'pilot')
    if 'all' in sys.argv:
        for v in ['64asyncQR','32','64async']:
            run(v,0,1536,'all')
