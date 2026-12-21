"""Fixed public test corpus only. Register before choosing the private request."""
from pathlib import Path
import hashlib, json, torch as t
import observed as e

def rows(k,v):
    data=t.cat((k,v),dim=1).contiguous().view(t.uint8).cpu().numpy()
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in data]

@t.inference_mode()
def main():
    model=e.Model(2)
    cases=json.loads(Path('cases.json').read_text())
    ids=[x for c in cases for x in c['inputs']]
    table=[]
    nw,_,kw,vw=model.blocks[0][:4]
    for i in range(0,50,4):
        group=ids[i:i+4]
        x=t.tensor(group+[group[0]]*(4-len(group)),device='cuda')
        z=e.quant(e.rms(model.embed[x],nw))
        k=e.rotate(e.mm(z,kw).view(4,2000,8,128),tuple(a[:2000] for a in model.cs))
        v=e.mm(z,vw).view_as(k)
        for j in range(len(group)):
            table.append(rows(k[j,2:1000],v[j,2:1000]))
    Path('table.json').write_text(json.dumps(table))
    # Separate single-pass run. Only the first prefill batch is required for this component.
    def capture(l,offset,start,end,k,v,a,u):
        if l==0:
            Path('live.json').write_text(json.dumps(rows(a[0,2:1000],u[0,2:1000])))
    e.observer=capture
    model.step(model.embed[t.tensor(ids[:4],device='cuda')],0)
    assert json.loads(Path('live.json').read_text())==table[0]
    print('registered 50 x 998, first live segment matched')
if __name__=='__main__': main()
