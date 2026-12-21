"""Untimed component fixture, independent of throughput measurements."""
import json, torch as t
from pathlib import Path
import observed as e
from table import rows

@t.inference_mode()
def collect():
    model=e.Model(2)
    case=json.loads(Path('cases.json').read_text())[0]
    assert case['ids'].count(4)==5
    seen=[]
    def capture(l,offset,start,end,k,v,a,u):
        if l: return
        if start==0: slots=[0] if offset==4 else []
        elif start<2063: slots=[4]
        else: slots=[i for i,x in enumerate(case['ids']) if x==4]
        for j in slots:
            seen.append(rows(a[j,2:1000],u[j,2:1000]))
    e.observer=capture
    y,_,_=model.original(case['inputs'])
    model.score(case['ids'],[[y[j][-1]]+z for j,z in zip(case['ids'],case['seq'])])
    assert len(seen)==69 and all(x==seen[0] for x in seen)
    assert seen[0]==json.loads(Path('table.json').read_text())[4]
    Path('reads.json').write_text(json.dumps(seen))
    print('69 matching reads')
if __name__=='__main__': collect()
