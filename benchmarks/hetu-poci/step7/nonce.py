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
def pref(k,ins):                                     # 位置 0 不动, 位置 1..k 换随机词
    a=base.clone();a[:,1:1+k]=ins;return a
for k in (1,4,16,64):
    old,new=run(pref(k,rnd(k))),run(pref(k,rnd(k)));P=[];Hn=[]
    for l in range(32):
        for b in range(B):
            o,n=[[z[b] for z in r[l]] for r in (old,new)]
            mix=[t.cat((n[i][:k+1],o[i][k+1:])) for i in range(4)];P.append(ok(*mix)[:,k+1:]);Hn.append(ok(*n)[:,k+1:])
    P=t.stack(P).view(32,B,8,-1);s=P.double();T=s.size(-1);col=s.mean(2)        # 每层随机抽 1 组
    res[k]=dict(honest=float(t.stack(Hn).double().mean()),reuse_pass_one_group=float(s.mean()),by_layer=[round(float(v),3) for v in s.mean((1,2,3))],
      by_position={f'{a}-{b}':float(s[...,max(0,a-k-1):b-k-1].mean()) for a,b in ((k+1,128),(128,256),(256,384),(384,512))},
      eight_random_audits=float(s.mean())**8,win_column_one_group_per_layer=float(col.prod(0).mean()),win_column_max=float(col.prod(0).max()),win_column_all_groups=float(P.all(2).all(0).double().mean()))
json.dump(res,open(OUT,'w'),indent=1);print(json.dumps(res))
