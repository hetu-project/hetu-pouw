"""随机前缀能否挡住旧记录复用: 同一段提示, 前面换 k 个随机词。作弊者只重算这 k 个词, 其余 token 照抄旧记录。
检查与 ATN 电路相同: |y-ref|-|y|/256 <= max|y|/64, 一个 KV 组 4 个头 x 128 维全过才算过。"""
import sys,os,json,math
OUT=os.path.abspath(sys.argv[1]);os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,task,engine as E
from tokenizers import Tokenizer
t.set_grad_enabled(False);SEL=list(range(64,72));N=512;E.B=8;E.P=N;E.C=640;E.DMA=lambda:None
M=E.Model(0);H=E.H;F=t.float64;TH=1/64
tok=Tokenizer.from_file('weights/tokenizer.json')
class Tok:
    def encode(self,s,add_special_tokens=False):return tok.encode(s,add_special_tokens=False).ids
base=t.tensor(task.make(Tok(),128,N,0)[0],device='cuda')[SEL];cs=(M.cs[0][:N],M.cs[1][:N]);B=len(SEL)
mask=t.ones(N,N,dtype=t.bool,device='cuda').tril()
def run(ids):
    x=M.embed[ids];rec=[]
    for l in range(32):
        nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];a=E.quant(E.rms(x,nw))
        q=E.rotate(E.mm(a,qw).view(B,N,32,128),cs);k=E.rotate(E.mm(a,kw).view(B,N,8,128),cs);v=E.mm(a,vw).view(B,N,8,128);y=E.attn(q,k,v);rec.append((q,k,v,y))
        x=x+E.mm(E.quant(y.reshape(-1,H)),ow).view(B,N,H);z=E.quant(E.rms(x,pw));x=x+E.mm(E.quant(E.nn.functional.silu(E.mm(z,gw))*E.mm(z,uw)),dw).view(B,N,H)
    return rec
def ok(q,k,v,y):                                    # -> [8 组, N]
    q,k,v,y=[z.transpose(0,1).to(F) for z in (q,k,v,y)];k=k.repeat_interleave(4,0);v=v.repeat_interleave(4,0)
    r=(q@k.transpose(1,2)/math.sqrt(128)).masked_fill(~mask,-math.inf).softmax(-1)@v
    return ((((y-r).abs()-y.abs()/256)/y.abs().amax(-1,keepdim=True).clamp_min(1e-30)).amax(-1)<=TH).view(8,4,N).all(1)
g=t.Generator(device='cuda').manual_seed(7);rnd=lambda k:t.randint(1000,100000,(B,k),device='cuda',generator=g);res={}
def pref(k,ins):
    a=base.clone();a[:,1:1+k]=ins;return a
# 混合攻击: 每个 token 从第 0 层起照抄旧记录 h 层, 之后照实重算。层间没有接缝, 只有照抄的注意力可能对不上。
# 上限估计: 假设作弊者免费知道每一格的通过率 p, 然后替每个 token 选最赚的 h。被抓损失 = 审计次数 x (质押+奖励)
k=16;old,new=run(pref(k,rnd(k))),run(pref(k,rnd(k)));P=[]
for l in range(32):
    for b in range(B):
        o,n=[[z[b] for z in r[l]] for r in (old,new)];P.append(ok(*[t.cat((n[i][:k+1],o[i][k+1:])) for i in range(4)])[:,k+1:].double().mean(0))
P=t.stack(P).view(32,B,-1)                                  # 每格 8 组里通过的比例
cum0=lambda x:t.cat((t.zeros_like(x[:1]),x.cumsum(0)))
res=dict(cells=P.numel(),pass_mean=float(P.mean()),undetectable_saving=float((P==1).double().cumprod(0).sum(0).mean()/32))
for audits in (8,16,32):
    for stake in (5,15,50):
        lam=audits*(stake+1);g=cum0(1-lam*(1-P)*1.);h=g.argmax(0);save=float(h.double().mean()/32)
        miss=float(cum0(1-P).gather(0,h[None])[0].sum()/P.numel());res[f'audits{audits}_stake{stake}']=dict(saved=round(save,4),caught=round(1-(1-miss)**audits,4))
for f in (1,2,4,8,16,32):                                      # 简单做法: 所有 token 都照抄前 f 层
    m=float((1-P[:f]).sum()/P.numel());res[f'copy_first_{f}_layers']=dict(saved=f/32,caught8=round(1-(1-m)**8,4),caught16=round(1-(1-m)**16,4))
json.dump(res,open(OUT,'w'),indent=1);print(json.dumps(res,indent=1))
