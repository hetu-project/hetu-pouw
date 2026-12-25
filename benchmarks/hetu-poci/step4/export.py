"""导出一条真实推理 (512 token, 原生 FP8) 的全部中间张量与逐行 FP8 权重; 标定 Gate/Up/Down 容差。
trace.bin: [层][token] 依次 out,mid,g,u,d,o,y,q,k,v (BF16 位)。用法: export.py 输出目录"""
import sys,os,json
OUT=os.path.abspath(sys.argv[1]);os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,numpy as np,task,ops,engine as E
S7=len(sys.argv)>2                     # 第二个参数: Gate/Up 用 7 位
from tokenizers import Tokenizer
t.set_grad_enabled(False);E.B=4;E.P=512;E.C=640;E.DMA=lambda:None
M=E.Model(0);H=E.H;N=512;F=t.float64
tok=Tokenizer.from_file('weights/tokenizer.json')
class Tok:
    def encode(self,s,add_special_tokens=False):return tok.encode(s,add_special_tokens=False).ids
ids=t.tensor(task.make(Tok(),128,512,0)[0],device='cuda');cs=(M.cs[0][:N],M.cs[1][:N])
raw=lambda x:x.contiguous().view(t.uint8 if x.dtype in (t.float8_e4m3fn,t.int8) else t.uint16).cpu().numpy()
def layer(x,l):
    B=x.shape[0];nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];a=E.quant(E.rms(x,nw));q,k,v=E.mm(a,qw),E.mm(a,kw),E.mm(a,vw)
    y=E.attn(E.rotate(q.view(B,N,E.R,E.D),cs),E.rotate(k.view(B,N,E.K,E.D),cs),v.view(B,N,E.K,E.D)).reshape(-1,H)
    o=E.mm(E.quant(y),ow);mid=x+o.view(B,N,H);n=E.rms(mid,pw);z=ops.q7(n.reshape(-1,H)) if S7 else E.quant(n);z=(z[0],z[1].view(-1,1));g,u=[(t._int_mm(z[0],w[0].T).float()*(z[1]*w[1].view(1,-1))).to(t.bfloat16) if S7 else E.mm(z,w) for w in (gw,uw)]
    p=E.quant(E.nn.functional.silu(g)*u);d=E.mm(p,dw);return dict(out=mid+d.view(B,N,H),mid=mid,g=g,u=u,d=d,o=o,y=y,q=q,k=k,v=v,z=z,p=p)
def ratio(claim,pair,wt):
    (a,s),(w,u)=pair,wt;e=a.to(F)@w.to(F).T;l1=a.to(F).abs()@w.to(F).abs().T;c=s.to(F)*u.to(F).T
    return ((claim.to(F)-e*c).abs()-claim.to(F).abs()/256).clamp_min(0)/(l1*c).clamp_min(1e-300)
if S7:
    from safetensors import safe_open
    from pathlib import Path
    for p in Path('weights').glob('*.safetensors'):
        with safe_open(p,framework='pt',device='cpu') as f:
            for k in f.keys():
                q=k.split('.')
                if '.mlp.' in k and q[4][0] in 'gu':a,b=ops.q7(f.get_tensor(k).cuda());M.blocks[int(q[2])]=[(a,b.view(-1,1)) if i=={'g':6,'u':7}[q[4][0]] else v for i,v in enumerate(M.blocks[int(q[2])])]
res={}
for name,sel in (('calib',[0,1]),('heldout',[64,65,66,67])):
    x=M.embed[ids[sel]];m={k:0. for k in 'gud'};n=0;rnd=dict.fromkeys('gud',0.);ck={k:[] for k in 'gud'}
    for l in range(32):
        c=layer(x,l);x=c['out'];pick=t.arange(l%8,len(c['g']),8,device='cuda')
        for k,a,w in (('g','z',6),('u','z',7),('d','p',8)):
            r=ratio(c[k][pick],(c[a][0][pick],c[a][1][pick]),M.blocks[l][w]);m[k]=max(m[k],float(r.max()))
            sh=ratio(c[k][pick].roll(1,1),(c[a][0][pick],c[a][1][pick]),M.blocks[l][w])      # 错位通道 = 分布完全正确的假值
            ck[k].append([float((sh<=q).double().mean()) for q in (2e-4,4e-4,8e-4,1.6e-3)])
        n+=len(pick)
    res[name]=dict(max_gamma=m,rows=n,fake_pass_at_2e4_4e4_8e4_16e4={k:np.mean(v,0).tolist() for k,v in ck.items()})
os.makedirs(OUT,exist_ok=True)
x=M.embed[ids[[64]]];raw(x[0]).tofile(OUT+'/embed.bin')
zf=open(OUT+'/z7.bin','wb') if S7 else None        # 硬件实际用的 7 位码和系数: 精确校验时证明者必须用这一份, 不能事后重算
with open(OUT+'/trace.bin','wb') as f:
    for l in range(32):
        c=layer(x,l);x=c['out'];np.concatenate([raw(c[k].reshape(N,-1)) for k in ('out','mid','g','u','d','o','y','q','k','v')],1).tofile(f)
        if S7:np.concatenate([c['z'][0].cpu().numpy().view('u1').reshape(N,-1),c['z'][1].float().cpu().numpy().reshape(N,1).view('u1')],1).tofile(zf)
        for i,k in ((1,'q'),(2,'k'),(3,'v'),(4,'o'),(6,'g'),(7,'u'),(8,'d')):
            w,s=M.blocks[l][i];raw(w).tofile(f'{OUT}/w{l}.{k}');s.double().cpu().numpy().ravel().tofile(f'{OUT}/s{l}.{k}')
        for i,k in ((0,'n1'),(5,'n2')):raw(M.blocks[l][i]).tofile(f'{OUT}/w{l}.{k}')
if S7:zf.close()
codes=t.arange(65536,dtype=t.int32).to(t.uint16).view(t.bfloat16).cuda();raw(E.nn.functional.silu(codes)).tofile(OUT+'/silu.bin')
json.dump(res,open(OUT+'/calib.json','w'),indent=1);print(json.dumps(res,indent=1))
