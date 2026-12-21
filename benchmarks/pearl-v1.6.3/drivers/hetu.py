import torch as t,time,json,hashlib,sys
from pathlib import Path
import engine as e
def digest(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
dev=int(sys.argv[1])
net=e.Model(dev)
for i,c in enumerate(json.loads(Path('../cases.json').read_text())):
    e.B=[64,32][i]
    for n in (1,25):
        for r in range(3):
            e.sync();start=time.perf_counter()
            y,cp,st=net.original(c['inputs'][:n],True,True)
            e.sync();tm=time.perf_counter()
            got={'outputs':digest(y),'checkpoints':digest(cp)}
            if n==25:
                seq=[[y[j][-1]]+z for j,z in zip(c['ids'],c['seq'])]
                br,loss=net.score(c['ids'],seq)
                got.update(branches=digest(br),loss=hashlib.sha256(loss.tobytes()).hexdigest())
            e.sync();end=time.perf_counter()
            passed=[]
            for a,b in zip(y,c['expected']):
                stop=next((j for j,x in enumerate(a) if x in (128001,128008,128009)),64)
                passed.append(int(list(a[:stop]) in b))
            print(json.dumps(dict(epoch=c['epoch'],gpu=dev,count=n,rep=r,sec=tm-start,score=end-tm,matched=got==c['targets'] if n==25 else None,grades=passed,first=digest(y[0]),state=digest(st),hashes=got)),flush=True)
