import torch as t,numpy as np,time,json,hashlib,sys
from pathlib import Path
import engine as e
from inputs import load
import nvenergy as nv
_,decode,_=load(Path('weights'))
expected=json.loads(Path('../expected.json').read_text())
data=np.fromfile('../prompts.u32','<u4').reshape(1536,2000).astype(np.int64)
def check(row,target):
    i=next((j for j,x in enumerate(row) if x in (128001,128008,128009)),64)
    try:return json.loads(decode(row[:i]))==target
    except ValueError:return False
e.B=32
m=e.Model(1)
assert nv.physical_index(1)==1
m.original(data[:32],True)
for b in range(48):
    d=data[b*32:b*32+32]
    st=nv.energy_mj(1);a=time.perf_counter()
    y,cp,_=m.original(d,True)
    e.sync();elapsed=time.perf_counter()-a
    energy=nv.energy_mj(1)-st
    print(json.dumps(dict(batch=b,sec=elapsed,mJ=energy,passed=[check(z,expected[b*32+j]) for j,z in enumerate(y)],digest=hashlib.sha256(json.dumps(y).encode()).hexdigest(),cp=hashlib.sha256(json.dumps(cp).encode()).hexdigest())),flush=True)
