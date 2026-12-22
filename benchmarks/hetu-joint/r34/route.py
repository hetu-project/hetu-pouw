"""R34. Only the tile traversal/CTA cluster of the dense gate/up GEMM can change.
No network. MAC, tensor shapes, coverage, precision and all joint semantics unchanged.
"""
import os,sys,functools,hashlib,random,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r33'))
import torch,ops,task
from fuse2 import Model as Parent
from vllm_miner import gemm_operators as go
import json
original=go.noisy_gemm
plain=go.gemm
def options(tag):
    if tag=='':return {}
    m=re.fullmatch(r'(?:C([12])([12]))?(?:([NM])([1-9][0-9]*))?',tag)
    assert m,tag
    d={}
    if m[1]:d.update(cluster_size_m=int(m[1]),cluster_size_n=int(m[2]))
    if m[3]:d.update(swizzle=int(m[4]),swizzle_n_maj=m[3]=='N')
    return d
def apply_to_gate(fn,kw):
    if not kw:return fn
    @functools.wraps(fn)
    def route(*args,**kwargs):
        if tuple(kwargs['B'].shape)==(37888,3584):kwargs.update(kw)
        return fn(*args,**kwargs)
    return route
class Model(Parent):
    def inputs(self,batch,length,s):
        ids,gold,names=task.make(self.tok,batch,length,s)
        if os.environ.get('FRESH34','0')=='1':
            # Each new context gets a distinct reference string before the last question.
            import csv
            src=Path(task.__file__).parent
            texts=[json.loads(t) for t in (src/'prompts.jsonl').read_text().splitlines()]
            tails={r['id']:self.tok.encode(r['text'],add_special_tokens=False) for r in texts}
            for i,row in enumerate(ids):
                tail=tails[names[i]]
                prefix=self.tok.encode('\nTicket reference '+str(s)+'-'+str(i)+'\n',add_special_tokens=False)
                assert row[-len(tail):]==tail and len(prefix)+len(tail)<length
                row[-len(tail)-len(prefix):-len(tail)]=prefix
        self.input_ids=[hashlib.sha256(','.join(map(str,r)).encode()).hexdigest() for r in ids]
        assert len(set(self.input_ids))==batch
        return torch.tensor(ids,device='cuda'),gold,names
    def configure(self,mode):
        match=re.fullmatch(r'(.*?)(U[0-9]+|G|D)',mode)
        assert match,mode
        prefix,name=match.groups()
        super().configure(name)
        kw=options(prefix)
        if 'cluster_size_m' in kw: assert '/r34/cluster/' in sys.modules['pearl_gemm'].__file__
        go.noisy_gemm=apply_to_gate(original,kw if name!='D' else {})
        go.gemm=apply_to_gate(plain,kw if name=='D' else {})
    def step(self,ids,steps=1):
        try:return super().step(ids,steps)
        finally:pass
