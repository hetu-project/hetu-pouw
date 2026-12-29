"""Hetu 引擎 (融合 FP8 量化与 RoPE) + 可选挖矿内核。每批 64 条, 输入 2,000 词 (带前缀时 2,016), 输出 64 词, 贪心。
挖矿只发生在处理输入时; 逐字生成每步只有 64 行, 低于 Pearl 默认的 1,024 行门槛, P 组也一样不挖。
用法: heng.py mixed|fp8 OUT.jsonl 组,组,... [批数]     组: H0 | H1 (混合内核) | H2 (FP8 内核), 加 p 表示带 16 词前缀和登记哈希"""
import sys,os,json,time,hashlib
KIND,OUT,ARMS=sys.argv[1],os.path.abspath(sys.argv[2]),sys.argv[3].split(',');NB=int(sys.argv[4]) if len(sys.argv)>4 else 24
HERE=os.path.dirname(os.path.abspath(__file__));SEG='/tmp/hetu-segments.TPAZa9Tz';sys.path[:0]=[HERE,'/workspace/hetu-r31/src'];sys.path.append(SEG)
if KIND=='fp8':sys.path.insert(0,'/workspace/hetu-poci-claude/fp8/run');import pp
else:import ops
import torch as t,numpy as np,nvenergy as nv,engine as E
from tokenizers import Tokenizer
os.chdir(HERE);import fast,act
t.set_grad_enabled(False);nv.init();G=nv.physical_index(0);H=E.H;PANEL=int(os.environ.get('PANEL','8'))
os.chdir(SEG);E.B=64;E.C=2016+64;E.DMA=lambda:None;M=E.Model(0);os.chdir(HERE);scale_mul=fast.check();ACT=act.check();assert ACT['silu_all_bf16_diff']==ACT['rand_diff']==0 and max(ACT['ratio_rel_err'],ACT['ratio2'])<1e-4,ACT;E.quant,E.rotate=fast.quant,fast.rotate;silu=E.nn.functional.silu
rows=np.fromfile('prompts.u32','<u4').reshape(1536,2000).astype(np.int64);exp=json.load(open('expected.json'));tok=Tokenizer.from_file(SEG+'/weights/tokenizer.json')
info={}
if KIND=='mixed':
    import inspect;from pathlib import Path;from safetensors import safe_open;from vllm_miner import gemm_operators as go
    assert '/r37/marked/' in sys.modules['pearl_gemm'].__file__;info['client']=ops.start();w7={}
    for p in Path(SEG+'/weights').glob('*.safetensors'):
        with safe_open(p,framework='pt',device='cpu') as f:
            for k in f.keys():
                q=k.split('.')
                if '.mlp.' in k and q[4][0] in 'gu':w7[int(q[2]),q[4][0]]=ops.q7(f.get_tensor(k).cuda())
    raw=go.noisy_gemm
    def exact(**kw):
        m,n=len(kw['A']),len(kw['B']);kw.update(AxEBL_int32=t.zeros(m,128,dtype=t.int32,device='cuda'),EARxBpEB_int32=t.zeros(n,128,dtype=t.int32,device='cuda'),pipeline_stages=6,swizzle_n_maj=False,swizzle=8);return raw(**kw)
    go.noisy_gemm=exact;src=inspect.getsource(go.pearl_gemm_noisy)
    ob='''    tensor_hash(
        B.to(torch.uint8),
        key_tensor,
        B_tensor_hash,
        tensor_hash_scratchpad,
    )
''';assert src.count(ob)==1;cache={}
    def cached(B,key,h,s,kb):
        if (B.data_ptr(),kb) not in cache:go.tensor_hash(B.to(t.uint8),key,h,s);cache[B.data_ptr(),kb]=h.clone()
        return cache[B.data_ptr(),kb]
    ns=dict(go.__dict__,cached=cached);exec(src.replace(ob,'    B_tensor_hash = cached(B,key_tensor,B_tensor_hash,tensor_hash_scratchpad,bytes(hash_key))\n'),ns);noisy=ns['pearl_gemm_noisy'];mined=[0]
    def mm7(a,s,w):                                              # 处理输入: 挖矿; 逐字生成: 同一公式的普通 7 位乘法
        n=len(a)
        if n>=1024:assert n%128==0;mined[0]+=1;return noisy(a,w[0],s,w[1],t.bfloat16,submit_block=False)
        return (t._int_mm(a,w[0].T).float()*(s[:,None]*w[1][None])).bfloat16()
    def mlp1(l,z,b):
        a,s=ops.q7(z);return E.mm(E.quant(act.act(mm7(a,s,w7[l,'g']),mm7(a,s,w7[l,'u']))),b[8])
else:
    MI=pp.Mine();KR=256;built={};c=time.time();ctx=[]
    raww={}
    from pathlib import Path;from safetensors import safe_open
    for p in Path(SEG+'/weights').glob('*.safetensors'):
        with safe_open(p,framework='pt',device='cuda') as f:
            for k in f.keys():
                q=k.split('.')
                if '.mlp.' in k:raww[int(q[2]),q[4][0]]=f.get_tensor(k)
    hd=pp.header();GU=[tuple(t.cat((M.blocks[l][6][i],M.blocks[l][7][i])) for i in (0,1)) for l in range(32)]
    for l in range(32):ctx.append((pp.ctx_of(t.cat((raww[l,'g'],raww[l,'u'])),hd),pp.ctx_of(raww[l,'d'],hd)))
    raww.clear();t.cuda.synchronize();info['b_prep_s']=time.time()-c;mined=[0]
    def pipes(m):
        if m not in built:MI.shared.clear();built.clear();t.cuda.empty_cache();built[m]=[tuple(MI.pipe(x,m) for x in y) for y in ctx]
        return built[m]
    def mlp2(l,z,b):
        if len(z)<1024:a=E.quant(z);return E.mm(E.quant(act.act(E.mm(a,b[6]),E.mm(a,b[7]))),b[8])
        P=pipes(len(z))[l];mined[0]+=2;c=guard(P[0],z,act.ratio(z),GU[l]);p,r=act.act(c[:,:14336],c[:,14336:],True)
        return guard(P[1],p,r,b[8])
    def guard(pipe,x,r,w):                                       # 最尖的 256 行用原生 FP8 重算, 只替换超过门槛的行
        c=pipe.run(x).c;v,i=r.topk(KR);bad=v>pp.LIMIT;pp.over.append(bad.sum());c[i]=t.where(bad[:,None],E.mm(fast.original_quant(x[i]),w),c[i]);return c
def mlp0(l,z,b):a=E.quant(z);return E.mm(E.quant(act.act(E.mm(a,b[6]),E.mm(a,b[7]))),b[8])
def step(x,start,off,mlp):
    b,n=x.shape[:2];end=start+n;cs=(M.cs[0][start:end],M.cs[1][start:end]);mm,quant,rms=E.mm,E.quant,E.rms
    for l,w in enumerate(M.blocks):
        z=quant(rms(x,w[0]));q=E.rotate(mm(z,w[1]).view(b,n,32,128),cs);k=E.rotate(mm(z,w[2]).view(b,n,8,128),cs);v=mm(z,w[3]).view(b,n,8,128)
        a=M.kv[l,0,off:off+b,:end];u=M.kv[l,1,off:off+b,:end];a[:,start:].copy_(k);u[:,start:].copy_(v)
        x=x+mm(quant(E.attn(q,a,u).reshape(-1,H).contiguous()),w[4]).view(b,n,H);x=x+mlp(l,rms(x,w[5]).reshape(-1,H).contiguous(),w).view(b,n,H)
    return x
def gen(ids,mlp,ev):
    data=t.as_tensor(ids,device='cuda');n,P=data.shape;out=t.empty((n,64),device='cuda',dtype=t.long);tail=t.empty((n,H),device='cuda',dtype=t.bfloat16);ev.append(t.cuda.Event(enable_timing=True));ev[-1].record()
    for j in range(0,n,PANEL):tail[j:j+PANEL]=step(M.embed[data[j:j+PANEL]],0,j,mlp)[:,-1]
    ev.append(t.cuda.Event(enable_timing=True));ev[-1].record()
    for i in range(64):
        if i:tail=step(M.embed[out[:,i-1]].view(n,1,H),P+i-1,0,mlp)[:,0]
        out[:,i]=(E.rms(tail,M.last)@M.head.T).argmax(-1)
    ev.append(t.cuda.Event(enable_timing=True));ev[-1].record();return out.cpu().numpy()
def register(ids,out,o):                                         # 每条: 加盐哈希; 64 条合成一个根
    L=[hashlib.sha256(b'%d'%(o+i)+a.astype('<u4').tobytes()+b.astype('<u4').tobytes()).digest() for i,(a,b) in enumerate(zip(ids,out))]
    while len(L)>1:L=[hashlib.sha256(L[i]+L[i+1]).digest() for i in range(0,len(L),2)]
    return L[0]
pre=np.random.default_rng(7).integers(1000,100000,(1536,16));withp=np.concatenate([rows[:,:1],pre,rows[:,1:]],1)
def grade(y,g):
    e=next((j for j,x in enumerate(y) if x in(128001,128008,128009)),64)
    try:return json.loads(tok.decode(list(map(int,y[:e]))))==g
    except ValueError:return False
def run(arm,nb,off=0):
    mlp={'0':mlp0,'1':globals().get('mlp1'),'2':globals().get('mlp2')}[arm[1]];src=withp if 'p' in arm else rows;ys,ts,ev=[],[],[];mined[0]=0;t.cuda.synchronize();t.cuda.reset_peak_memory_stats();e=nv.energy_mj(G);u=time.time();c=q=time.perf_counter()
    for j in range(off,off+nb*64,64):
        y=gen(src[j:j+64],mlp,ev);ys.append(y)
        if 'p' in arm:register(src[j:j+64],y,j)
        d=time.perf_counter();ts.append(d-q);q=d
    t.cuda.synchronize();s=time.perf_counter()-c;J=(nv.energy_mj(G)-e)/1e3;ys=np.concatenate(ys);ok=[grade(y,g) for y,g in zip(ys,exp[off:])]
    r=dict(arm=arm,kind=KIND,gpu=G,start=u,n=len(ys),seconds=s,joules=J,good=sum(ok),prefill_s=sum(ev[i].elapsed_time(ev[i+1]) for i in range(0,len(ev),3))/1e3,decode_s=sum(ev[i+1].elapsed_time(ev[i+2]) for i in range(0,len(ev),3))/1e3,mined_calls=mined[0],peak_gb=t.cuda.max_memory_allocated()/1e9,temp=nv.temp_c(G),times=ts,digest=hashlib.sha256(ys.tobytes()).hexdigest(),ok=ok)
    if KIND=='fp8' and pp.over:r['max_spike_rows']=int(t.stack(pp.over).max());pp.over.clear();assert r['max_spike_rows']<KR
    return r,ys
print(json.dumps(dict(env=1,kind=KIND,gpu=G,scale_mul=scale_mul,act=ACT,torch=t.__version__,**info)),flush=True)
with open(OUT,'a') as f:
    for a in ARMS:
        run(a,1)                                                  # 预热一批, 不计
        r,ys=run(a,NB);np.save(OUT[:-6]+f'.{a}.npy',ys);f.write(json.dumps(r)+'\n');f.flush();print(json.dumps({k:v for k,v in r.items() if k not in('ok','times')}),flush=True)
if KIND=='mixed':ops.finish()
