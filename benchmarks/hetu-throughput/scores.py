import json,hashlib
from pathlib import Path
import torch as t
import engine as e
import fast

def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()

with t.inference_mode():
    net=e.Model(0)
    fast.check()
    e.quant=fast.quant
    e.rotate=fast.rotate
    refs=list(map(json.loads,Path('gpu0.jsonl').read_text().splitlines()))
    for i,c in enumerate(json.loads(Path('cases.json').read_text())):
        recorded=next(r for r in refs if r['epoch']==c['epoch'] and r['count']==25)
        for e.B in (32,64):
            y,cp,st=net.original(c['inputs'],True,True)
            seq=[[y[j][-1]]+z for j,z in zip(c['ids'],c['seq'])]
            br,loss=net.score(c['ids'],seq)
            got={'outputs':digest(y),'checkpoints':digest(cp),'branches':digest(br),
                 'loss':hashlib.sha256(loss.tobytes()).hexdigest()}
            assert got==c['targets']==recorded['hashes'] and digest(st)==recorded['state'],(i,e.B,got)
            print(json.dumps(dict(epoch=c['epoch'],batch=e.B,state=digest(st),hashes=got,matched=True)),flush=True)
