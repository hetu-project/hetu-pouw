"""整模型 (32 层) 预填充: 原生 FP8 与 Pearl FP8 挖矿 (Gate/Up/Down) 的成对测速、重跑、容差、偏移。用法: model.py cost|tol OUT"""
import sys,json,time,pp,math,torch as t,numpy as np
from safetensors import safe_open
from pathlib import Path
MODE,OUT=sys.argv[1:3];t.set_grad_enabled(False);fp8,bf=t.float8_e4m3fn,t.bfloat16;H,L,B,N=4096,32,32,512;F=t.float64
W={}
for p in sorted(Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors')):
    with safe_open(p,framework='pt',device='cuda') as f:
        for k in f.keys():W[k]=f.get_tensor(k)
def q(x):
    u=x.reshape(-1,x.size(-1));s=u.abs().amax(1,keepdim=True).float().clamp_min(1e-12)/448;return (u.float()/s).clamp(-448,448).to(fp8),s
def mm(a,w):return t._scaled_mm(a[0],w[0].T,scale_a=a[1],scale_b=w[1].T,out_dtype=bf,use_fast_accum=False)
nm=lambda l,n:W[f'model.layers.{l}.{n}.weight']
att=[[q(nm(l,'self_attn.%s_proj'%c)) for c in 'qkvo'] for l in range(L)];mlp=[[q(nm(l,'mlp.%s_proj'%c)) for c in ('gate','up','down')] for l in range(L)]
KR=256;GU=[(t.cat((a[0],b[0])),t.cat((a[1],b[1]))) for a,b,_ in mlp]
norm=[(nm(l,'input_layernorm'),nm(l,'post_attention_layernorm')) for l in range(L)];emb,last,head=W['model.embed_tokens.weight'],W['model.norm.weight'],W['lm_head.weight']
MI=pp.Mine()
def build(h):
    t0=time.time();c=[(pp.ctx_of(t.cat((nm(l,'mlp.gate_proj'),nm(l,'mlp.up_proj'))),h),pp.ctx_of(nm(l,'mlp.down_proj'),h)) for l in range(L)];t.cuda.synchronize();b=time.time()-t0
    return [tuple(MI.pipe(x,B*N) for x in y) for y in c],b
P0,b0=build(pp.header());P1,b1=build(pp.header(1_700_000_777));print('B 侧预处理 64 个矩阵 s: 首次 %.1f 再次 %.2f'%(b0,b1),flush=True)
inv=1/(500000.**(t.arange(0,128,2).float()/128));bl=((8192*inv/(2*math.pi)-1)/3).clamp(0,1);ph=(t.arange(N)[:,None]*inv*(bl+(1-bl)/8)).cuda()[:,None];C,S=ph.cos(),ph.sin()
def rot(x):a,b=x.float().chunk(2,-1);return t.cat((a*C-b*S,b*C+a*S),-1).to(bf)
rms=lambda x,w:t.nn.functional.rms_norm(x,(H,),w,eps=1e-5)
def fwd(ids,P=None,tap=None):
    x=emb[ids]
    for l in range(L):
        z=q(rms(x,norm[l][0]));Q,K,V,O=att[l]
        y=t.ops.aten._flash_attention_forward(rot(mm(z,Q).view(B,N,32,128)),rot(mm(z,K).view(B,N,8,128)),mm(z,V).view(B,N,8,128),None,None,N,N,0.,True,False)[0].reshape(-1,H);x=x+mm(q(y),O).view(B,N,H);z=rms(x,norm[l][1]).view(-1,H).contiguous()
        if P is None:a=q(z);p=t.nn.functional.silu(mm(a,mlp[l][0]))*mm(a,mlp[l][1]);d=mm(q(p),mlp[l][2])
        else:
            c=pp.guarded(P[l][0],z,lambda r:mm(q(r),GU[l]),KR);p=(t.nn.functional.silu(c[:,:14336])*c[:,14336:]).contiguous()
            if tap:tap(l,'gu',z,c)
            d=pp.guarded(P[l][1],p,lambda r:mm(q(r),mlp[l][2]),KR)
            if tap:tap(l,'d',p,d)
        x=x+d.view(B,N,H)
    return rms(x,last)
raw=t.from_numpy(np.load('ids.npy').astype(np.int64)).cuda();ids,ids2=raw[:32],raw[32:64];res={}
def spikes():
    v=t.stack(pp.over).view(-1,2).tolist();pp.over.clear();return v
top=lambda h:(h.view(-1,H)@head.T).argmax(-1);eq=lambda a,b:float((a.view(t.uint16)==b.view(t.uint16)).double().mean())
if MODE=='cost':
    base,pw=fwd(ids),fwd(ids,P0);v=spikes();res['尖峰行数 每层(Gate/Up,Down) 共16384行']=v;assert bool(pw.isfinite().all()),'NaN';assert max(map(max,v))<=KR;res['重跑逐位相同']=eq(fwd(ids,P0),pw);res['换区块头逐位相同比例']=eq(fwd(ids,P1),pw)
    mix=ids.clone();mix[1:]=ids2[1:];res['同批其他31条换掉后第0条逐位相同比例']=eq(fwd(mix,P0)[0].contiguous(),pw[0].contiguous())
    a,b,c=top(base),top(pw),top(fwd(ids,P1));res['每位置首选词与原生FP8一致率']=float((a==b).double().mean());res['换区块头后首选词一致率']=float((b==c).double().mean())
    def tm(P):t.cuda.synchronize();s=time.time();fwd(ids,P);t.cuda.synchronize();return (time.time()-s)*1e3
    for _ in range(3):tm(None),tm(P0)
    r=[(tm(None),tm(P0)) if i%2 else tuple(reversed((tm(P0),tm(None)))) for i in range(24)];A,Bb=map(np.array,zip(*r));d=(Bb/A-1)*100
    res.update(native_ms=float(np.median(A)),pow_ms=float(np.median(Bb)),paired_overhead_pct=float(np.median(d)),overhead_p10_p90=[float(x) for x in np.percentile(d,[10,90])],b_prep_s=[b0,b1],peak_gb=t.cuda.max_memory_allocated()/1e9)
else:                                                              # 带噪输出与精确乘积的偏差, 以及同一容差下逼真假值的通过率
    # 归一化偏差 u = |c-精确值| / (|a|2 |b|2 / sqrt(k) * f), f=峰值修正。n 个随机通道取均方根后与门槛比。标定批与留出批的文本和区块头都不同
    st={};PH=[None];FR=(1.,.3,.1)
    pk=lambda x:x.abs().amax(1)/x.pow(2).mean(1).sqrt()
    def tap(l,k,a,c):
        i=t.arange(l,B*N,64,device='cuda');w=t.cat((nm(l,'mlp.gate_proj'),nm(l,'mlp.up_proj'))) if k=='gu' else nm(l,'mlp.down_proj');A=a[i].to(F);w=w.to(F);kk=A.shape[1]
        e=A@w.T;n=(A.pow(2).sum(1,keepdim=True)*w.pow(2).sum(1)[None]).sqrt()/kk**.5*(((pk(A)+5.66)[:,None]/20).pow(2)+((pk(w)+5.66)[None]/20).pow(2)).sqrt()
        c=c[i].to(F);u=(c-e).abs()/n;gen=t.Generator(device='cuda').manual_seed(l)
        # 三种偷工: 真实值错位(整行/30%/10% 通道), 全零, 丢掉每行幅值最小的一半输入
        half=A*(A.abs()>=A.abs().median(1,keepdim=True)[0]);alt={'错位':c.roll(1,1),'填零':t.zeros_like(c),'只算最大一半输入':half@w.T}
        for g in (8,16,32,64):
            j=t.randint(0,u.shape[1],(len(i),64,g),device='cuda',generator=gen);r=lambda z:z.gather(1,j.view(len(i),-1)).view(len(i),64,g).pow(2).mean(2).sqrt().flatten().float().cpu()
            s=st.setdefault((k,g),{}).setdefault(PH[0],{});s.setdefault('诚实',[]).append(r(u))
            for nme,z in alt.items():
                v=(z-e).abs()/n
                for fr in (FR if nme=='错位' else (1.,)):
                    s.setdefault(f'{nme}{int(fr*100)}%',[]).append(r(t.where(t.rand(u.shape,device='cuda',generator=gen)<fr,v,u)))
    PH[0]='标定';assert bool(fwd(ids,P0,tap).isfinite().all());PH[0]='留出';assert bool(fwd(ids2,P1,tap).isfinite().all())
    for (k,g),s in st.items():
        T=float(t.cat(s['标定']['诚实']).max());h=t.cat(s['留出']['诚实'])
        res[f'{k} {g}通道']={'标定最大':T,'留出最大':float(h.max()),'门槛':1.25*T,'留出样本数':len(h),'诚实误拒数':int((h>1.25*T).sum()),'通过率':{m:float((t.cat(z)<=1.25*T).double().mean()) for m,z in s['留出'].items() if m!='诚实'}}
json.dump(res,open(OUT,'w'),indent=1,ensure_ascii=False);print(json.dumps(res,ensure_ascii=False))
