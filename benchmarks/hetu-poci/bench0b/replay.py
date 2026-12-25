"""原生单路 FP8, Llama 3.1 8B: (1) 重跑逐位一致性 (2) 承诺相对原生基线的开销。不启动挖矿客户端。
用法: replay.py 输出json [cost]"""
import sys,os,json,time,hashlib,statistics as st
OUT=os.path.abspath(sys.argv[1]); COST='cost' in sys.argv
os.chdir('/tmp/hetu-segments.TPAZa9Tz'); sys.path.append(os.getcwd())
import torch as t,numpy as np,ops,task,nvenergy as nv,engine as E
from tokenizers import Tokenizer
from concurrent.futures import ThreadPoolExecutor
t.set_grad_enabled(False); nv.init(); G=nv.physical_index(0)
E.B=16;E.P=512;E.C=640;E.DMA=lambda:None
model=E.Model(0); H=E.H
tok=Tokenizer.from_file('weights/tokenizer.json')
class Tok:
    def encode(self,s,add_special_tokens=False):return tok.encode(s,add_special_tokens=False).ids
ids=t.tensor(task.make(Tok(),128,512,0)[0],device='cuda')
hook=lambda tag,l,*x:None
def step(x,start):
    b,n=x.shape[:2];end=start+n;m=model
    cs=(m.cs[0][start:end],m.cs[1][start:end]);mm,quant,rms=E.mm,E.quant,E.rms
    for l,(nw,qw,kw,vw,ow,pw,gw,uw,dw) in enumerate(m.blocks):
        z=quant(rms(x,nw));q0,k0,v=mm(z,qw),mm(z,kw),mm(z,vw)
        q=E.rotate(q0.view(b,n,E.R,E.D),cs);k=E.rotate(k0.view(b,n,E.K,E.D),cs);v=v.view(b,n,E.K,E.D)
        a=m.kv[l,0,:b,:end];u=m.kv[l,1,:b,:end];a[:,start:].copy_(k);u[:,start:].copy_(v)
        y=E.attn(q,a,u);o=quant(y.reshape(-1,H));x=x+mm(o,ow).view(b,n,H)
        hook('attn',l,z[0],z[1],q0,k0,v,y,o[0],o[1]);hook('pre',l,x)
        z=quant(rms(x,pw));go,uo=mm(z,gw),mm(z,uw);p=quant(E.nn.functional.silu(go)*uo);d=mm(p,dw)
        x=x+d.view(b,n,H)
        hook('mlp',l,z[0],z[1],p[0],p[1]);hook('mlpout',l,go,uo,d);hook('post',l,x)
    return x
pool=ThreadPoolExecutor(16); res=dict(gpu=t.cuda.get_device_name(),torch=t.__version__)
sha=lambda a:hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
# ---------- 一致性
def full(inp,start=0,keep=None):
    global hook
    xs=[]
    hook=lambda tag,l,*x:xs.append(x[0].view(t.int16).cpu().numpy()) if tag=='post' else None
    h=step(model.embed[inp],start);hook=lambda *a:None
    return h,xs
def hashes(xs,n=None):return [[f.result() for f in [pool.submit(sha,x[i,:n]) for i in range(len(x))]] for x in xs]
def cmp(a,b):
    e=sum(int((p==q).sum()) for p,q in zip(a,b));n=sum(p.size for p in a)
    first=next((l for l,(p,q) in enumerate(zip(a,b)) if not np.array_equal(p,q)),None)
    return dict(bit_equal=first is None,first_diff_layer=first,equal_fraction=e/n)
ref=full(ids[:16])[1];res['ref_hash']=hashlib.sha256(json.dumps(hashes(ref)).encode()).hexdigest()
res['same_process_x3']=[cmp(ref,full(ids[:16])[1]) for _ in range(3)]
res['reversed_batch_order']=cmp(ref,[x[::-1] for x in full(ids[:16].flip(0))[1]])
other=t.cat([ids[:1],ids[64:79]]);res['same_slot_other_neighbours']=cmp([x[:1] for x in ref],[x[:1] for x in full(other)[1]])
for b in (8,4,1):res['batch_%d'%b]=cmp([x[:b] for x in ref],full(ids[:b])[1])
res['length_256_prefix']=cmp([x[:,:256] for x in ref],full(ids[:16,:256])[1])
def decode():
    h,xs=full(ids[:16]);seq=ids[:16];tr=[]
    for i in range(32):
        nxt=(E.rms(h[:,-1],model.last)@model.head.T).argmax(-1)[:,None];seq=t.cat([seq,nxt],1)
        h,ys=full(nxt,512+i);tr.append(ys)
    return seq,[np.concatenate([s[l] for s in tr],1) for l in range(32)]
s1,d1=decode();s2,d2=decode()
res['decode32_repeat']=dict(tokens_equal=bool(t.equal(s1,s2)),**cmp(d1,d2))
one=full(s1)[1];res['decode_replayed_as_single_prefill']=cmp(d1,[x[:,512:] for x in one])
res['decode_hash']=hashlib.sha256(json.dumps(hashes(d1)).encode()).hexdigest()
del ref,d1,d2,one
# ---------- 开销
if COST:
    go=ops.joint.__globals__;key=t.arange(32,dtype=t.uint8,device='cuda')
    def hv(x):
        v=x.contiguous().view(t.uint8).flatten()
        if v.numel()%1024:v=t.nn.functional.pad(v,(0,1024-v.numel()%1024))
        z=t.empty(32,device='cuda',dtype=t.uint8);ws=t.empty(go['get_required_scratchpad_bytes'](len(v)),device='cuda',dtype=t.uint8)
        go['tensor_hash'](v.view(-1,1024),key,z,ws);return z
    cached=[[(hv(w),hv(u)) for w,u in b[6:]] for b in model.blocks];parts=[];nbytes=0
    ring=t.empty((32,28694),dtype=t.uint8,pin_memory=True);stream=t.cuda.Stream()
    def leaf(x):
        global nbytes
        parts.append(hv(x));nbytes+=x.numel()*x.element_size()
    def commit(tag,l,*x):               # 与 ab/a.py 相同的叶子, 去掉五路 PoW 内部根
        if tag in('pre','post'):leaf(x[0])
        if tag=='mlp':
            for pair,c in zip((x[:2],x[:2],x[2:]),cached[l]):leaf(pair[0]);leaf(pair[1]);parts.extend(c)
            s=x[2].view(t.uint8).flatten()[:28694].clone();stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):ring[l].copy_(s,non_blocking=True);s.record_stream(stream)
    def dedup(tag,l,*x):                # 相同内容只哈希一次
        if tag in('pre','post','mlp'):
            for a in x:leaf(a)
    def every(tag,l,*x):                # 所有算子的输入输出, 含 Attention
        for a in x:leaf(a)
    arms=dict(native=lambda *a:None,old_commit=commit,dedup_commit=dedup,full_trace=every);rec={k:[] for k in arms};info={}
    def run(k,i):
        global hook,nbytes
        parts.clear();nbytes=0;hook=arms[k];t.cuda.synchronize();e=nv.energy_mj(G);a=time.perf_counter()
        h=step(model.embed[ids[i:i+16]],0);top=(E.rms(h[:,-1],model.last)@model.head.T).argmax(-1)
        if parts:hv(t.stack(parts))
        t.cuda.synchronize();ms=(time.perf_counter()-a)*1e3;info[k]=dict(leaves=len(parts),hashed_GB=nbytes/1e9)
        return ms,(nv.energy_mj(G)-e)/1e3,top.tolist()
    for k in arms:run(k,0);run(k,0)
    ks=list(arms);same=True
    for r in range(24):
        tops=[]
        for k in ks[r%4:]+ks[:r%4]:
            ms,j,top=run(k,16*(r%8));rec[k].append((ms,j));tops.append(top)
        same&=all(x==tops[0] for x in tops)
    base=[x[0] for x in rec['native']]
    res['cost']={k:dict(ms_mean=st.mean(x[0] for x in v),ms_median=st.median(x[0] for x in v),paired_delta_median_ms=st.median(x[0]-y for x,y in zip(v,base)),pct_median=100*st.median(x[0]/y-1 for x,y in zip(v,base)),J_mean=st.mean(x[1] for x in v),**info[k]) for k,v in rec.items()}
    res['cost_first_tokens_equal']=same
json.dump(res,open(OUT,'w'),indent=1);print(json.dumps(res,indent=1))
