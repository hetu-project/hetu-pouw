"""注意力容差标定: 用承诺的 (旋转后 BF16) q,k 与 v, 以 float64 重算每个头的 y, 与显卡实际 y 比较。
残差 r = max(0,|y-ref|-|y|/256) / 该头 max|y|。一次抽查 = 一个 KV 组的 4 个头 x 128 维全部要过。"""
import sys,os,json,math
OUT=os.path.abspath(sys.argv[1]);os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,task,engine as E
from tokenizers import Tokenizer
t.set_grad_enabled(False);E.B=4;E.P=512;E.C=640;E.DMA=lambda:None
M=E.Model(0);H=E.H;N=512;F=t.float64
tok=Tokenizer.from_file('weights/tokenizer.json')
class Tok:
    def encode(self,s,add_special_tokens=False):return tok.encode(s,add_special_tokens=False).ids
ids=t.tensor(task.make(Tok(),128,512,0)[0],device='cuda');cs=(M.cs[0][:N],M.cs[1][:N])
causal=t.ones(N,N,dtype=t.bool,device='cuda').tril()
def ref(q,k,v,mask=causal):                       # q[32,N,128] k,v[8,N,128]
    k=k.repeat_interleave(4,0);v=v.repeat_interleave(4,0)
    s=(q@k.transpose(1,2)/math.sqrt(128)).masked_fill(~mask,-math.inf);w=s.softmax(-1);return w@v,w,s
def resid(y,r):return ((y-r).abs()-y.abs()/256).clamp_min(0)/y.abs().amax(-1,keepdim=True).clamp_min(1e-30)
TH=[2**-i for i in range(5,13)]
grp=lambda r:r.amax(-1).view(8,4,N).amax(1)       # 每组每 token 的最大残差
res={}
for name,sel in (('calib',[0,1]),('heldout',[64,65,66,67])):
    x=M.embed[ids[sel]];B=len(sel);mx=[];smax=0;lay=[];fk={}
    for l in range(32):
        nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];a=E.quant(E.rms(x,nw))
        q=E.rotate(E.mm(a,qw).view(B,N,32,128),cs);k=E.rotate(E.mm(a,kw).view(B,N,8,128),cs);v=E.mm(a,vw).view(B,N,8,128)
        y=E.attn(q,k,v)
        for b in range(B):
            Q,K,V,Y=[z[b].transpose(0,1).to(F) for z in (q,k,v,y)]
            r,w,s=ref(Q,K,V);g=grp(resid(Y,r));mx.append(g.flatten());lay.append((l,float(g.max())));smax=max(smax,float(s[:,causal].abs().max()))
            if name=='heldout' and b==0:
                i=t.arange(N,device='cuda');win=lambda n:causal&((i[:,None]-i[None])<n)
                top=lambda n:t.where(w>=w.topk(n,-1)[0][...,-1:],w,0.)
                Vr=V.repeat_interleave(4,0)
                cand={'上一token的y':Y.roll(1,1),'均匀平均':(causal.to(F)/causal.sum(1,keepdim=True))@Vr,'只看最近128':ref(Q,K,V,win(128))[0],'只看最近256':ref(Q,K,V,win(256))[0],
                      '只留权重前16':(lambda z:z@Vr/z.sum(-1,keepdim=True))(top(16)),'只留权重前64':(lambda z:z@Vr/z.sum(-1,keepdim=True))(top(64)),
                      '加1%噪声':Y+t.randn_like(Y)*.01*Y.abs().amax(-1,keepdim=True)}
                for n,c in cand.items():
                    c=c.to(t.bfloat16).to(F);gg=grp(resid(c,r))[:,256:]   # 只统计后半段, 避免短历史下与真值相同
                    fk.setdefault(n,[]).append([float((gg<=h).double().mean()) for h in TH])
        o=E.mm(E.quant(y.reshape(-1,H)),ow).view(B,N,H);x=x+o;z=E.quant(E.rms(x,pw));x=x+E.mm(E.quant(E.nn.functional.silu(E.mm(z,gw))*E.mm(z,uw)),dw).view(B,N,H)
    m=t.cat(mx);res[name]=dict(groups=len(m),max=float(m.max()),q=[float(m[:2**24].quantile(p)) if len(m)<2**24 else 0 for p in (.5,.99,.9999)],score_abs_max=smax,worst_layers=sorted(lay,key=lambda z:-z[1])[:4],honest_reject={f'2^-{i}':int((m>2**-i).sum()) for i in range(5,13)},fake_pass={n:t.tensor(c).mean(0).tolist() for n,c in fk.items()})
json.dump(res,open(OUT,'w'),indent=1,ensure_ascii=False);print(json.dumps(res,indent=1,ensure_ascii=False))
