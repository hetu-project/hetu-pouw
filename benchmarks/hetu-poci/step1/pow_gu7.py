"""单路 PoW 推理: 注意力投影原生 FP8, Gate/Up 用 W7A7 + PoW, Down 原生 FP8 不挖, R37 精确去噪。离线 Dummy 客户端, 不提交。
用法: pow.py 输出json cost|check"""
import sys,os,json,time,hashlib,inspect,dataclasses,statistics as st
OUT=os.path.abspath(sys.argv[1]);MODE=sys.argv[2]
os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,numpy as np,ops,task,nvenergy as nv,engine as E
from vllm_miner import gemm_operators as go,mining_state as ms
from tokenizers import Tokenizer
from safetensors import safe_open
from pathlib import Path
assert '/r37/marked/' in sys.modules['pearl_gemm'].__file__
t.set_grad_enabled(False);nv.init();G=nv.physical_index(0)
E.B=16;E.P=512;E.C=640;E.DMA=lambda:None
model=E.Model(0);H=E.H;print(ops.start(),flush=True)
tok=Tokenizer.from_file('weights/tokenizer.json')
class Tok:
    def encode(self,s,add_special_tokens=False):return tok.encode(s,add_special_tokens=False).ids
rows,gold,_=task.make(Tok(),128,512,0);ids=t.tensor(rows,device='cuda');opt=task.opts(Tok());lab=t.tensor(['ABCD'.index(g) for g in gold],device='cuda')
w7={}
for path in Path('weights').glob('*.safetensors'):
    with safe_open(path,framework='pt',device='cpu') as f:
        for k in f.keys():
            if '.mlp.' in k:
                p=k.split('.');w7[int(p[2]),p[4][0]]=ops.q7(f.get_tensor(k).cuda())
# --- 精确去噪 + 可选 B 哈希缓存 (同一区块头内权重哈希不变)
raw=go.noisy_gemm
def exact(**kw):
    m,n=len(kw['A']),len(kw['B'])
    kw.update(AxEBL_int32=t.zeros(m,128,dtype=t.int32,device='cuda'),EARxBpEB_int32=t.zeros(n,128,dtype=t.int32,device='cuda'),pipeline_stages=6,swizzle_n_maj=False,swizzle=8)
    return raw(**kw)
go.noisy_gemm=exact
src=inspect.getsource(go.pearl_gemm_noisy)
old='''    tensor_hash(
        B.to(torch.uint8),
        key_tensor,
        B_tensor_hash,
        tensor_hash_scratchpad,
    )
'''
assert src.count(old)==1
cache={}
def cached(B,key,h,s,kb):
    if (B.data_ptr(),kb) not in cache:
        go.tensor_hash(B.to(t.uint8),key,h,s);cache[B.data_ptr(),kb]=h.clone()
    return cache[B.data_ptr(),kb]
ns=dict(go.__dict__,cached=cached)
exec(src.replace(old,'    B_tensor_hash = cached(B,key_tensor,B_tensor_hash,tensor_hash_scratchpad,bytes(hash_key))\n'),ns)
def mm7(kind,a,sa,b,sb):
    n=len(a)
    if kind=='w7':                                                    # 内核要求行数对齐, 不足补零行
        r=-n%128;return ops.ordinary(t.nn.functional.pad(a,(0,0,0,r)),b,t.nn.functional.pad(sa,(0,r)),sb,t.bfloat16)[:n]
    if kind[:5]=='torch':                                             # 三种尺度相乘顺序
        z=t._int_mm(t.nn.functional.pad(a,(0,0,0,max(0,32-n))),b.T)[:n].float();u,v=sa[:,None],sb[None]
        return ((z*u)*v if kind=='torch' else (z*v)*u if kind=='torchB' else z*(u*v)).bfloat16()
    if kind=='pow':return go.pearl_gemm_noisy(a,b,sa,sb,t.bfloat16,submit_block=False)
    return ns['pearl_gemm_noisy'](a,b,sa,sb,t.bfloat16,submit_block=False)
trace=None
def step(x,start,kind):
    b,n=x.shape[:2];end=start+n;m=model;cs=(m.cs[0][start:end],m.cs[1][start:end]);mm,quant,rms=E.mm,E.quant,E.rms
    for l,(nw,qw,kw,vw,ow,pw,gw,uw,dw) in enumerate(m.blocks):
        z=quant(rms(x,nw));q=E.rotate(mm(z,qw).view(b,n,E.R,E.D),cs);k=E.rotate(mm(z,kw).view(b,n,E.K,E.D),cs);v=mm(z,vw).view(b,n,E.K,E.D)
        a=m.kv[l,0,:b,:end];u=m.kv[l,1,:b,:end];a[:,start:].copy_(k);u[:,start:].copy_(v)
        x=x+mm(quant(E.attn(q,a,u).reshape(-1,H)),ow).view(b,n,H);z=rms(x,pw)
        if kind=='native':
            z=quant(z);d=mm(quant(E.nn.functional.silu(mm(z,gw))*mm(z,uw)),dw)
        else:
            a7,s7=ops.q7(z.reshape(-1,H));g=mm7(kind,a7,s7,*w7[l,'g']);u=mm7(kind,a7,s7,*w7[l,'u'])
            d=mm(quant(E.nn.functional.silu(g)*u),dw)             # Down 留原生 FP8
        x=x+d.view(b,n,H)
        if trace is not None:trace.append(x)
    return x
def logits(h):return E.rms(h[:,-1],model.last)@model.head.T
res=dict(gpu=t.cuda.get_device_name(),coverage_mac=2*4096*14336/(3*4096*14336+2*4096*4096+2*4096*1024))
def same(p,q):return dict(bit_equal=all(t.equal(a.view(t.int16),b.view(t.int16)) for a,b in zip(p,q)),
    equal_fraction=sum(int((a.view(t.int16)==b.view(t.int16)).sum()) for a,b in zip(p,q))/sum(a.numel() for a in p))
def full(kind,x=None,start=0):
    global trace
    trace=[];h=step(model.embed[ids[:16] if x is None else x],start,kind);r,trace=trace,None;return h,r
if MODE=='check':
    rng=t.Generator(device='cuda').manual_seed(5);op={}
    for name,k,n in (('gate_up',4096,14336),('down',14336,4096)):     # 满量程随机对照
        a=t.randint(-63,64,(8192,k),device='cuda',dtype=t.int8,generator=rng);b=t.randint(-63,64,(n,k),device='cuda',dtype=t.int8,generator=rng)
        sa=t.rand(8192,device='cuda',generator=rng)*1e-3+1e-4;sb=t.rand(n,device='cuda',generator=rng)*1e-3+1e-4;r=mm7('w7',a,sa,b,sb)
        op[name]={q:int((mm7(q,a,sa,b,sb).view(t.int16)!=r.view(t.int16)).sum()) for q in ('pow','cached','torch','torchB','torchC')};op[name]['n']=r.numel()
    res['op_mismatch_vs_w7_kernel']=op
    ref=full('cached')[1];res['pow_repeat']=same(ref,full('cached')[1])
    mgr=ms.get_async_manager();job=mgr._mining_job
    mgr._mining_job=dataclasses.replace(job,incomplete_header_bytes=b'\x11'*len(job.incomplete_header_bytes))
    res['pow_other_header']=same(ref,full('cached')[1]);mgr._mining_job=job
    res['replay_without_pow']=same(ref,full('w7')[1]);best=min(('torch','torchB','torchC'),key=lambda q:sum(v[q] for v in op.values()));res['formula']=best;res['replay_plain_torch']=same(ref,full(best)[1])
    res['replay_batch1_without_pow']=same([r[:1] for r in ref],full('w7',ids[:1])[1]);res['replay_other_neighbours']=same([r[:1] for r in ref],[r[:1] for r in full('cached',t.cat([ids[:1],ids[64:79]]))[1]])
    res['ref_hash']=hashlib.sha256(b''.join(hashlib.sha256(r.view(t.int16).cpu().numpy().tobytes()).digest() for r in ref)).hexdigest()
    del ref
    acc={}
    for kind in ('native','w7','cached'):
        s=t.cat([logits(step(model.embed[ids[i:i+16]],0,kind)) for i in range(0,128,16)]);acc[kind]=(s[:,opt].argmax(-1),s.argmax(-1))
    res['quality_128']={k:dict(choice_correct=int((v[0]==lab).sum()),first_token_same_as_native=int((v[1]==acc['native'][1]).sum())) for k,v in acc.items()}
    def dec(kind,first):                                              # Decode 行数不满足 128 对齐, 故无 PoW
        s=ids[:16];h=step(model.embed[s],0,first)
        for i in range(64):
            nx=logits(h).argmax(-1)[:,None];s=t.cat([s,nx],1);h=step(model.embed[nx],512+i,kind)
        return s[:,512:]
    a,b,c=dec('native','native'),dec('w7','cached'),dec('w7','w7')
    res['decode64']=dict(pow_vs_w7_token_diff=int((b!=c).sum()),w7_vs_native_fp8_token_diff=int((a!=c).sum()),first_divergence_median=int((a!=c).int().argmax(1).median()),tokens=a.numel())
else:
    key=t.arange(32,dtype=t.uint8,device='cuda')
    def hv(x):
        v=x.contiguous().view(t.uint8).flatten();v=t.nn.functional.pad(v,(0,-len(v)%1024));z=t.empty(32,device='cuda',dtype=t.uint8)
        go.tensor_hash(v.view(-1,1024),key,z,t.empty(go.get_required_scratchpad_bytes(len(v)),device='cuda',dtype=t.uint8));return z
    arms=['native','w7','pow','cached','bound'];rec={a:[] for a in arms};mem={}
    def run(a,i):
        t.cuda.synchronize();t.cuda.reset_peak_memory_stats();e=nv.energy_mj(G);c=time.perf_counter();x=ids[i:i+16]
        h=step(model.embed[x],0,'cached' if a=='bound' else a);top=logits(h).argmax(-1)
        if a=='bound':hv(t.stack([hv(x),hv(h)]))                      # 输入 + 最终输出摘要
        t.cuda.synchronize();r=(time.perf_counter()-c)*1e3;mem[a]=t.cuda.max_memory_allocated()/2**20;return r,(nv.energy_mj(G)-e)/1e3
    for a in arms:run(a,0);run(a,0)
    for r in range(25):
        for a in arms[r%5:]+arms[:r%5]:rec[a].append(run(a,16*(r%8)))
    base=[x[0] for x in rec['native']]
    res['cost']={a:dict(ms_median=st.median(x[0] for x in v),pct_median=100*st.median(x[0]/y-1 for x,y in zip(v,base)),pct_min=100*min(x[0]/y-1 for x,y in zip(v,base)),pct_max=100*max(x[0]/y-1 for x,y in zip(v,base)),J_total=sum(x[1] for x in v),peak_MiB=mem[a]) for a,v in rec.items()}
ops.finish();json.dump(res,open(OUT,'w'),indent=1);print(json.dumps(res,indent=1))
