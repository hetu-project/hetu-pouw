"""量化取整区间全扫: 每行每个码需要的相对放宽量 (电路允许 5/1024=0.00488)。四处量化: 注意力前归一化(FP8) / MLP 前归一化(7位, 设备码) / silu*u (FP8) / y (FP8)。
用法: cellscan.py 数据目录..."""
import sys,json,numpy as np,torch as t
sys.path.append('/tmp/hetu-segments.TPAZa9Tz')
from safetensors import safe_open
from pathlib import Path
F=t.float64;H=4096;N=512;wd=[4096,4096,14336,14336,4096,4096,4096,4096,1024,1024];at=np.cumsum([0]+wd);nw={}
for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            if 'layernorm' in k:nw[int(k.split('.')[2]),'post' in k]=f.get_tensor(k).cuda().to(t.bfloat16).to(F)
dec=t.arange(127,dtype=t.uint8,device='cuda').view(t.float8_e4m3fn).to(F)
def need8(p,S,f,s):                                  # p 精确值, S 精确尺度, f 设备 BF16 值, s 设备尺度(f32)
    c=(f.float()/s).to(t.float8_e4m3fn).view(t.uint8).long()&127;v=(p/S).abs();hi=(dec[c]+dec[(c+1).clamp_max(126)])/2;lo=t.where(c>0,(dec[c]+dec[(c-1).clamp_min(0)])/2,0.)
    n=t.maximum(v/hi-1,t.where(c>0,1-v/lo.clamp_min(1e-300),0.));return n.amax(-1).clamp_min(0),((v.amax(-1)/448-1).abs())
res={}
for d in sys.argv[1:]:
    tr=np.memmap(d+'/trace.bin','<u2','r').reshape(32,N,-1);zz=np.memmap(d+'/z7.bin','u1','r').reshape(32,N,-1);emb=np.fromfile(d+'/embed.bin','<u2').reshape(-1,H)[:N];R={}
    g=lambda l,i:t.from_numpy(np.array(tr[l,:,at[i]:at[i+1]])).cuda().view(t.bfloat16)
    def add(k,l,r):R.setdefault(k,[]).append(t.stack(r))
    for l in range(32):
        x=t.from_numpy(emb).cuda().view(t.bfloat16) if l==0 else g(l-1,0);mid=g(l,1)
        for k,(a,w) in dict(norm_attn=(x,nw[l,False]),norm_mlp=(mid,nw[l,True])).items():
            X=a.to(F);rms=(X.square().mean(-1,keepdim=True)+1e-5).sqrt();p=X*w
            if k=='norm_attn':
                f=t.nn.functional.rms_norm(a,(H,),w.to(t.bfloat16),eps=1e-5);s=f.float().abs().amax(-1,keepdim=True)/448;add(k,l,need8(p,s.to(F)*rms,f,s))
            else:
                z=t.from_numpy(np.array(zz[l,:,:H]).view('i1')).cuda().to(F);s=t.from_numpy(np.array(zz[l,:,H:]).copy().view('<f4')).cuda().to(F);v=p/(s*rms);sg=t.where(z==0,1.,z.sign());v=v*sg;m=z.abs()
                n=t.where(m>0,t.maximum(v/(m+.5)-1,1-v/(m-.5).clamp_min(.5)),v.abs()/.5-1).amax(-1).clamp_min(0);add(k,l,(n,(v.abs().amax(-1)/63-1).abs()))
        a,u=t.nn.functional.silu(g(l,2)),g(l,3);f=a*u;s=f.float().abs().amax(-1,keepdim=True)/448;add('silu_u',l,need8(a.to(F)*u.to(F),s.to(F),f,s))
        y=g(l,6);s=y.float().abs().amax(-1,keepdim=True)/448;add('y',l,need8(y.to(F),s.to(F),y,s))
    o={}
    for k,r in R.items():
        r=t.stack(r);W=5/1024;bad=(r[:,0]>W)|(r[:,1]>W);o[k]=dict(rows=bad.numel(),max_cell=float(r[:,0].max()),max_top=float(r[:,1].max()),reject=int(bad.sum()),where=[(int(l),int(T)) for l,T in bad.nonzero()[:12].tolist()],reject_at={f'{w}/1024':int((r.amax(1)>w/1024).sum()) for w in (5,6,7,8)})
    res[d.split('hetu-poci/')[-1]]=o
print(json.dumps(res,indent=1))
