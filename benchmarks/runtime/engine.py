"""Hopper Llama 3.1 8B Instruct. Row E4M3 FP8 projections, BF16 attention/residuals/head.
Greedy 64 with fixed B at decode. Separate, read-only KV branches. No sampler or logits processors.
"""
import time,hashlib,math,json,os,sys
from pathlib import Path
import torch
import numpy as np
from torch import nn
from dma import DMA
from safetensors import safe_open
from concurrent.futures import ThreadPoolExecutor

H,I,P,G,L,V,D,R,K=4096,14336,2000,64,32,128256,128,32,8
C=P+G-1
B=64
PANEL=4
dtype=torch.bfloat16
fp8=torch.float8_e4m3fn
def now():return time.perf_counter_ns()
def sync():torch.cuda.synchronize()
def sha(x):return hashlib.sha256(memoryview(x).cast('B')).hexdigest()
def cpu(x):return x.contiguous().view(torch.uint16).cpu().numpy()
def quant(x):
    u=x.reshape(-1,x.size(-1))
    scale=u.abs().amax(1,keepdim=True).float().clamp_min_(1.e-12).div_(448.)
    return (u.float()/scale).clamp_(-448.,448.).to(fp8),scale
def mm(pair,weights):
    x,s=pair; w,t=weights
    return torch._scaled_mm(x,w.T,scale_a=s,scale_b=t.T,out_dtype=dtype,use_fast_accum=False)
def rms(x,w):
    return torch.nn.functional.rms_norm(x,(H,),w,eps=1e-5)
def rotate(x,cs):
    c,s=cs
    a,b=x.float().chunk(2,-1)
    return torch.cat((a*c-b*s,b*c+a*s),dim=-1).to(dtype)
def attn(q,k,v):
    # Native low-level flash attention uses lower-right causal alignment for rectangular queries.
    return torch.ops.aten._flash_attention_forward(q,k,v,None,None,q.size(1),k.size(1),0.,True,False)[0]
def maskcheck():
    g=torch.Generator(device='cuda').manual_seed(122)
    errors=[]
    for m,n in [(33,33),(1,2063),(512,2575)]:
        q,k,v=[torch.randn(1,s,h,D,generator=g,dtype=dtype,device='cuda') for s,h in ((m,R),(n,K),(n,K))]
        out=attn(q,k,v)
        choose=[0,m//2,m-1] if m>1 else [0]
        for u in choose:
            end=n-m+u+1
            q0=q[:,u:u+1].transpose(1,2).float()
            ks=k[:,:end].repeat_interleave(4,2).transpose(1,2).float()
            vs=v[:,:end].repeat_interleave(4,2).transpose(1,2).float()
            ref=((q0@ks.transpose(-1,-2)/math.sqrt(D)).softmax(-1)@vs).transpose(1,2)
            errors.append((out[:,u:u+1]-ref).abs().max().item())
    assert max(errors)<.02,errors
    return errors

class Model:
    def __init__(self,device):
        torch.cuda.set_device(device)
        self.gpu=device
        torch.backends.cuda.matmul.allow_tf32=False
        self.attention_errors=maskcheck()
        self.pool=ThreadPoolExecutor(16)
        self.tx=DMA()
        data={}
        for path in sorted(Path('weights').glob('*.safetensors')):
            with safe_open(path,framework='pt',device='cpu') as f:
                for key in f.keys():
                    v=f.get_tensor(key).cuda()
                    assert v.dtype==dtype
                    data[key]=quant(v) if key.endswith('_proj.weight') else v
        assert len(data)==L*9+3
        self.embed=data['model.embed_tokens.weight'];self.last=data['model.norm.weight'];self.head=data['lm_head.weight']
        self.blocks=[]
        for l in range(L):
            self.blocks.append([data[f'model.layers.{l}.{s}.weight'] for s in
                ('input_layernorm','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
                'post_attention_layernorm','mlp.gate_proj','mlp.up_proj','mlp.down_proj')])
        inv=1./(500000.**(torch.arange(0,D,2,dtype=torch.float32)/D))
        blend=((8192*inv/(2*math.pi)-1.)/3.).clamp_(0.,1.)
        freq=inv*(blend+(1-blend)/8.)
        phase=(torch.arange(C+512)[:,None]*freq).cuda()[:,None,:]
        self.cs=(phase.cos(),phase.sin())
        self.kv=torch.empty((L,2,B,C,K,D),device='cuda',dtype=dtype)
        sync()
    def step(self,x,start,offset=0,sources=None,track=None):
        b,t=x.shape[:2];end=start+t
        cs=(self.cs[0][start:end],self.cs[1][start:end])
        for l,(nw,qw,kw,vw,ow,pw,gw,uw,dw) in enumerate(self.blocks):
            z=quant(rms(x,nw))
            q=rotate(mm(z,qw).view(b,t,R,D),cs)
            k=rotate(mm(z,kw).view(b,t,K,D),cs)
            v=mm(z,vw).view(b,t,K,D)
            if sources is None:
                a=self.kv[l,0,offset:offset+b,:end]
                u=self.kv[l,1,offset:offset+b,:end]
                a[:,start:].copy_(k);u[:,start:].copy_(v)
            else:
                a=torch.cat([self.kv[l,0].index_select(0,sources),k],1)
                u=torch.cat([self.kv[l,1].index_select(0,sources),v],1)
            y=attn(q,a,u)
            x=x+mm(quant(y.reshape(-1,H)),ow).view(b,t,H)
            z=quant(rms(x,pw))
            g=nn.functional.silu(mm(z,gw))*mm(z,uw)
            x=x+mm(quant(g),dw).view(b,t,H)
            if track is not None:
                track[l].copy_(x if sources is not None else x[:,-1,:])
        return x
    def original(self,ids,record=False,review=False,overlap=False):
        n=len(ids)
        assert 1<=n<=B
        self.valid=n
        device=self.embed.device
        data=torch.as_tensor(ids,dtype=torch.long,device=device)
        assert data.shape==(n,P)
        extra=(-n)%PANEL
        if extra:data=torch.cat([data,data[:1].expand(extra,-1)])
        out=torch.empty((B,G),device=device,dtype=torch.long)
        tail=torch.zeros((B,H),device=device,dtype=dtype)
        check=torch.empty((L,B,G,H),device=device,dtype=dtype) if record else None
        hidden=torch.empty((n,G,H),device=device,dtype=dtype) if review else None
        logs=torch.empty((G,n,V),device=device,dtype=dtype) if review else None
        for j in range(0,n,PANEL):
            x=self.embed[data[j:j+PANEL]]
            t=check[:,j:j+PANEL,0] if record else None
            tail[j:j+PANEL]=self.step(x,0,j,track=t)[:,-1]
        if n<B:
            # Dummy rows have their own zero prefixes. They do not participate in real attention.
            self.kv[:,:,n:].zero_()
        for i in range(G):
            if i:
                tail=self.step(self.embed[out[:,i-1]].view(B,1,H),P+i-1,track=check[:,:,i] if record else None)[:,0]
            h=rms(tail,self.last)
            scores=h@self.head.T
            if review:
                hidden[:,i]=h[:n];logs[i]=scores[:n]
            out[:,i]=scores.argmax(-1)
        tokens=out[:n].cpu().tolist()
        cp=None;state=None
        if record:
            # Exact raw BF16 bytes, grouped by ticket. SHA-256 hashes the final prefill row and 63 decode rows.

            def pairs(row):return tuple((sha(layer[:1]),sha(layer[1:])) for layer in row)
            pending=self.tx.send(check[:,:n].transpose(0,1),lambda host:tuple(self.pool.map(pairs,host)))
            cp=pending if overlap else pending.result()
        if review:
            a=self.tx.send(hidden,lambda host:tuple(self.pool.map(sha,host)))
            c=self.tx.send(logs.transpose(0,1),lambda host:tuple(self.pool.map(sha,host)))
            state=tuple(zip(a.result(),c.result()))
        return tuple(map(tuple,tokens)),cp,state
    def score(self,source,seq):
        assert len(source)==len(seq)==35 and max(source)<self.valid
        device=self.embed.device
        x=torch.as_tensor(seq,dtype=torch.long,device=device)
        assert x.shape==(35,513)
        w=torch.as_tensor(source,dtype=torch.long,device=device)
        tracks=torch.empty((L,35,512,H),device=device,dtype=dtype)
        z=rms(self.step(self.embed[x[:,:-1]],C,sources=w,track=tracks),self.last)
        # All vocabulary entries contribute to each of the 512 losses. Chunk for memory only.
        layers=self.tx.layers(tracks.transpose(0,1),lambda host:tuple(self.pool.map(sha,host)))
        final=self.tx.send(z,lambda host:tuple(self.pool.map(sha,host)))
        loss=[]
        for row,goal in zip(z.reshape(-1,H).split(512),x[:,1:].reshape(-1).split(512)):
            logits=(row@self.head.T).float()
            loss.append(torch.logsumexp(logits,1)-logits.gather(1,goal[:,None])[:,0])
        per=torch.stack(loss).cpu().numpy()
        assert per.shape==(35,512) and np.isfinite(per).all()
        return tuple(zip(layers.result(),final.result(),map(sha,per))),per

def demo():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('weights/tokenizer.json')
    t=now();model=Model(0)
    print('ready',(now()-t)/1e9,model.attention_errors,flush=True)
    xs=np.fromfile('prompts.u32','<u4').reshape(-1,P).astype(np.int64)
    def work(x,rec,audit):
        sync();t=now();y,c,h=model.original(x,rec,audit);sync()
        print('original',len(x),rec,audit,(now()-t)/1e9,round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)
        return y,c,h
    old=json.load(open('old25.json'))
    case=[x for i,x in old]
    a,_,_=work(case,False,False)
    b,c,h=work(case,True,True)
    assert a==b
    Path('old_result.json').write_text(json.dumps(b))
    print('old25 identical GPU',flush=True)
    y,p,_=work(xs[:B],True,False)
    o=[tok.decode(list(v[:next((i for i,k in enumerate(v) if k in (128001,128008,128009)),64)]),skip_special_tokens=False) for v in y]
    r=json.load(open('roster.json'))
    def good(j):
        try:return json.loads(o[j])==r[j]['expected']
        except ValueError:return False
    print('pilot only',sum(map(good,range(B))),repr(o[:4]),flush=True)
    idx=list(range(0,50,2))
    a,c,h=work(xs[idx],True,True)
    print('matched',sum(a[i]==y[j] for i,j in enumerate(idx)),sum(c[i]==p[j] for i,j in enumerate(idx)),flush=True)
    tags=[[a[j][-1]]+xs[j*5+k,:512].tolist() for j in range(7) for k in range(5)]
    t=now();s,l=model.score([j//5 for j in range(35)],tags)
    print('score',(now()-t)/1e9,len(set(s)),round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)
    assert all(c[i]==p[j] for i,j in enumerate(idx))
if __name__=='__main__':
    with torch.inference_mode():demo()
