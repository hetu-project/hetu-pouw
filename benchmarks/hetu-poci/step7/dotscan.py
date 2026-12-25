"""内积误差全扫 (全部行 x 全部通道): |声称-精确| - |声称|/256 - 2^-F 与 s*sw*L1 之比, 对照电路的 γ/2^20。用法: dotscan.py F 数据目录..."""
import sys,json,numpy as np,torch as t
import os;os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import ops
from safetensors import safe_open
from pathlib import Path
import engine as E
F=t.float64;H=4096;N=512;fx=2.**-int(sys.argv[1]);wd=[4096,4096,14336,14336,4096,4096,4096,4096,1024,1024];at=np.cumsum([0]+wd);E.B=4;E.P=512;E.C=640;E.DMA=lambda:None;t.set_grad_enabled(False);M=E.Model(0);w7={}
for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            q=k.split('.')
            if '.mlp.' in k and q[4][0] in 'gu':w7[int(q[2]),q[4][0]]=ops.q7(f.get_tensor(k).cuda())
res={}
for d in sys.argv[2:]:
    tr=np.memmap(d+'/trace.bin','<u2','r').reshape(32,N,-1);zz=np.memmap(d+'/z7.bin','u1','r').reshape(32,N,-1);R={}
    g=lambda l,i:t.from_numpy(np.array(tr[l,:,at[i]:at[i+1]])).cuda().view(t.bfloat16)
    def add(k,l,z,s,w,sw,claim):
        z,w,s,sw,c=z.to(F),w.to(F),s.to(F).view(-1,1),sw.to(F).view(1,-1),claim.to(F);r=(z@w.T)*s*sw;l1=(z.abs()@w.abs().T)*s*sw
        e=((c-r).abs()-c.abs()/256-fx).clamp_min(0)/l1;R.setdefault(k,[]).append((e.amax(-1),e.argmax(-1),(e>0).sum()))
    for l in range(32):
        b=M.blocks[l];z=t.from_numpy(np.array(zz[l,:,:H]).view('i1')).cuda();s=t.from_numpy(np.array(zz[l,:,H:]).copy().view('<f4')).cuda()
        for i,k in ((2,'g'),(3,'u')):add('gate' if k=='g' else 'up',l,z,s,*w7[l,k],g(l,i))
        a,s=E.quant(t.nn.functional.silu(g(l,2))*g(l,3));add('down',l,a,s,*b[8],g(l,4));a,s=E.quant(g(l,6));add('o',l,a,s,*b[4],g(l,5))
    o={}
    for k,r in R.items():
        m=t.stack([i[0] for i in r]);c=t.stack([i[1] for i in r]);v,i=m.flatten().topk(4);o[k]=dict(over_2pow20=float(m.max())*2**20,worst=[(int(j)//N,int(j)%N,int(c.flatten()[j]),round(float(x)*2**20,1)) for x,j in zip(v,i)],nonzero=int(sum(i[2] for i in r)),row_max_q999=float(m.flatten().quantile(.999))*2**20)
    res[d.split('hetu-poci/')[-1]]=o
print(json.dumps(res))
