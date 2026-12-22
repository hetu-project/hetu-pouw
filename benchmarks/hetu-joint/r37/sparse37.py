"""Offline H100, one visible CUDA device. python r37/sparse37.py SAMPLEDIR OUTPUT.json
R28 03 section 4, v15 proofs/{profile,twoplus,kmask}. Integer S only.
The two common planes use exact binary64 BMM. Timings isolate integer repairs
on packed inputs, including scheduling, gathering and final combination.
"""
import json, os, sys, time, statistics
from pathlib import Path
import torch
import triton
import triton.language as tl

TASKS = [('qw',24,64,4864),('ds',28,64,8960),('q3',28,40,6144),('hold',28,40,6144)]
TASKS += [(p+'_proj',28,40,2048) for p in ['q','k','v','o','gate','up']]
REPS = int(os.environ.get('SPARSE37_REPS','7'))

def row(code,s,w):
    y=code&127
    if y==127: return [0]*7  # rejected at load
    h=(y if y<8 else (8+y%8) << (y//8-1))*(-1 if code&128 else 1)
    bad=h%(1<<s)!=0 or (w and abs(h)>28672*(1<<s))
    z=0 if bad else h//(1<<s)
    opts=[]
    for c in range(-7,8):
        a=(z+137-32640*c)%256-128
        b=(z+9-32640*c-a)//256
        f,g=a-b+c,a+b
        if -128<=f<=127 and -128<=g<=127: opts.append((a-9,b,c,f,g))
    (u,v,c,f,g),=opts
    score=2 if bad or c else int(u!=0)
    # Common set bits in the two operands mean AU, cv, xBad, wBad, oddU.
    flags=[u!=0,v!=0,h!=0,bad,u!=0] if w else [u!=0 and not c,c!=0,bad,h!=0,c%2!=0]
    meta=sum(int(bi)<<i for i,bi in enumerate(flags))
    packed=(u+256)|(((v if w else c)+256)<<9)|(code<<18)|(meta<<26)
    return [score,packed,h,f,g,-9*(z+65535*u),meta]

def lut(w):
    a=torch.tensor([[row(u,s,w) for u in range(256)] for s in range(4)],dtype=torch.int32,device='cuda')
    return a[:,:,0].T.contiguous(),a.reshape(-1,7)

def encode(raw,tables):
    costs,tab=tables
    idx=raw.long()
    s=costs[idx].sum(2,dtype=torch.int32).argmin(-1)
    z=tab[idx+256*s.unsqueeze(-1)]
    return z[...,1].contiguous(),z[...,2].double(),z[...,3].double(),z[...,4].double(),z[...,5].sum(-1),s

def mm(x,y):
    return torch.bmm(x,y.transpose(1,2)).long()

def dense(x,w,k):
    return (32640*mm(x[2],w[2])+32896*mm(x[3],w[3])+x[4][:,:,None]+w[4][:,None,:]-81*65536*k).contiguous(),(x[5][:,:,None]+w[5][:,None,:]).int().contiguous()

@triton.jit
def _compact(H,IDX,COUNT,K:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)
    t=tl.arange(0,B)
    on=tl.load(H+p*K+t,t<K,0).to(tl.int32)
    loc=tl.cumsum(on,0)-1
    tl.store(IDX+p*K+loc,t,on!=0)
    tl.store(COUNT+p,tl.sum(on,0))

@triton.jit
def _decode(z):
    c=(z>>18)&255
    b=c&127
    e=b>>3
    h=tl.where(e==0,b,(8+(b&7))<<tl.maximum(0,e-1))
    return tl.where(c>=128,-h,h)

@triton.jit
def _repair(X,W,BASE,SHIFT,IDX,COUNT,OUT,N:tl.constexpr,K:tl.constexpr,G:tl.constexpr,B:tl.constexpr):
    pid=tl.program_id(0)
    l=pid//(N*N)
    i=(pid//N)%N
    j=pid%N
    p=(l*(N//8)+i//8)*(N//8)+j//8
    if G==0:
        end=K
    else:
        end=tl.load(COUNT+p)*G
    au=tl.full((),0,tl.int32)
    cv=tl.full((),0,tl.int32)
    rest=tl.full((),0,tl.int64)
    for b in range(0,end,B):
        t=b+tl.arange(0,B)
        if G==0:
            z=t
        else:
            z=tl.load(IDX+p*(K//G)+t//G,t<end,0)*G+t%G
        x=tl.load(X+(l*N+i)*K+z,t<end,0)
        w=tl.load(W+(l*N+j)*K+z,t<end,0)
        f=(x&w)>>26
        a=(x&511)-256
        u=(w&511)-256
        c=((x>>9)&511)-256
        v=((w>>9)&511)-256
        au+=tl.sum(tl.where((f&1)!=0,a*u,0),0)
        cv+=tl.sum(tl.where((f&2)!=0,c*v,0)+tl.where((f&16)!=0,u,0),0)
        back=tl.where((f&12)!=0,_decode(x),0).to(tl.int64)*_decode(w).to(tl.int64)
        rest+=tl.sum(back,0)
    val=tl.load(BASE+pid)-au.to(tl.int64)*65535+cv.to(tl.int64)*8388480
    tl.store(OUT+pid,val*(1<<tl.load(SHIFT+pid)).to(tl.int64)+rest)

def panel(a):
    m=(a>>26).unflatten(1,(-1,8))
    return (((m[:,:,0]|m[:,:,1])|(m[:,:,2]|m[:,:,3]))|
            ((m[:,:,4]|m[:,:,5])|(m[:,:,6]|m[:,:,7])))

def reorder(x,w):
    a=panel(w)
    bits=(((a&9)!=0).int()<<torch.arange(a.shape[1],device='cuda',dtype=torch.int32)[None,:,None]).sum(1,dtype=torch.int32)
    for r in [1,2,4]: bits=bits^(bits>>r)
    order=bits.argsort(dim=-1,stable=True)[:,None,:].expand_as(w)
    return x.gather(2,order),w.gather(2,order)

def masks(x,w):
    return panel(x)[:,:,None,:]&panel(w)[:,None,:,:]

def schedule(x,w,g):
    if g==0: return x,w,x,w
    h=masks(x,w)!=0  # includes odd-U additions even in tiles with no multiplication
    if g==4: h=h.unflatten(-1,(-1,4)).any(-1)
    h=h.contiguous()
    k=h.shape[-1]
    rows=h.numel()//k
    ids=torch.empty(h.shape,dtype=torch.int32,device=h.device)
    count=torch.empty(rows,dtype=torch.int32,device=h.device)
    _compact[(rows,)](h,ids,count,k,triton.next_power_of_2(k),num_warps=8)
    return x,w,ids,count

def repair(plan,base,shift,g):
    x,w,idx,count=plan
    out=torch.empty_like(base)
    _repair[(out.numel(),)](x,w,base,shift,idx,count,out,x.shape[1],x.shape[2],g,256,num_warps=4)
    return out

def measure(calls):
    for f in calls.values():
        for _ in range(2): f()
    torch.cuda.synchronize()
    results={k:[] for k in calls}
    wall={k:[] for k in calls}
    names=list(calls)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for rep in range(REPS):
        for name in names[rep%len(names):]+names[:rep%len(names)]:
            t=time.perf_counter()
            a.record()
            result=calls[name]()
            b.record()
            b.synchronize()
            wall[name].append((time.perf_counter()-t)*1000)
            results[name].append(a.elapsed_time(b))
            del result
    return {k:dict(ms=statistics.median(v),gpu_ms=v,wall_ms=wall[k]) for k,v in results.items()}

def census(x,w):
    h=masks(x,w)
    historical=((h&15)!=0).unflatten(-1,(-1,4)).any(-1)
    physical=(h!=0).unflatten(-1,(-1,4)).any(-1)
    return dict(tiles=historical.numel(),active=int(historical.sum()),incl_add=int(physical.sum()),
                coord_incl_add=int((h!=0).sum()),per_layer=historical.sum((1,2,3)).tolist())

def count_sites(x,w):
    a=x>>26
    b=w>>26
    def count(i,j):
        aa=((a>>i)&1).sum(1)
        bb=((b>>j)&1).sum(1)
        return int((aa*bb).sum())
    return dict(AU=count(0,0),cv=count(1,1),fallback=count(2,2)+count(3,3)-count(2,3),odd_add=count(4,4))

def run(root,name,l,n,k,tx,tw):
    def read(s):
        buf=bytearray((root/(name+'_'+s+'.fp8')).read_bytes())
        if len(buf)!=l*n*k: raise ValueError((name,s,len(buf)))
        t=torch.frombuffer(buf,dtype=torch.uint8).view(l,n,k).cuda()
        if ((t&127)==127).any(): raise ValueError('Nonfinite FP8')
        return t
    rx,rw=read('X'),read('W')
    x,w=encode(rx,tx),encode(rw,tw)
    # K*229376**2 < 2**53. Every partial sum of binary64 BMM is exact.
    ref=mm(x[1],w[1])
    base,shift=dense(x,w,k)
    a,b=x[0],w[0]
    ar,br=reorder(a,b)
    report=dict(name=name,layers=l,n=n,k=k,dots=l*n*n,sites=l*n*n*k,
                original=census(a,b),gray=census(ar,br),counts=count_sites(a,b),
                uncorrected_wrong=int(((base<<shift)!=ref).sum()),errors={})
    def check(key,result):
        bad=int((result!=ref).sum())
        report['errors'][key]=bad
        if bad: raise ArithmeticError((name,key,bad,int((result-ref).abs().max())))
    common={'pack':lambda:(encode(rx,tx),encode(rw,tw)),
            'two_planes':lambda:dense(x,w,k),'gray_reorder':lambda:reorder(a,b)}
    report['common']=measure(common)
    routes={}
    for key,g,gray in [('scan',0,False),('tile4',4,False),('gray4',4,True),('coord',1,False)]:
        u,v=(ar,br) if gray else (a,b)
        ready=schedule(u,v,g)
        def execute():
            return repair(ready,base,shift,g)
        def total():
            p,q=reorder(a,b) if gray else (a,b)
            return repair(schedule(p,q,g),base,shift,g)
        check(key,execute())
        check(key+'_inclusive',total())
        calls={'repair':execute,'inclusive':total}
        if g: calls['compact']=lambda:schedule(u,v,g)
        routes[key]=measure(calls)
        check(key+'_after',total())
    report['timing']=routes
    return report

@torch.inference_mode()
def main():
    root,out=map(Path,sys.argv[1:])
    assert REPS>0 and torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    doc=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             triton=triton.__version__,reps=REPS,groups=[],description=
             'All layers of a group batched; ms per group. inclusive starts with the common packed inputs and two precomputed planes, ends with exact int64 S. gray4 includes key, stable sort, gather, compact and repair. coord compacts individual K per 8x8 panel. Slot arithmetic is vector-predicated. No external powers or model timing.')
    tx,tw=lut(False),lut(True)
    for args in TASKS:
        r=run(root,*args,tx,tw)
        doc['groups'].append(r)
        print(r['name'],r['counts'],{k:round(v['inclusive']['ms'],4) for k,v in r['timing'].items()},flush=True)
        out.write_text(json.dumps(doc,indent=2)+'\n')
    rs=doc['groups']
    totals={key:sum(r[key] for r in rs) for key in ('layers','dots','sites','uncorrected_wrong')}
    totals.update({key:sum(r['counts'][key] for r in rs) for key in rs[0]['counts']})
    totals['tiles']=sum(r['original']['tiles'] for r in rs)
    totals['active']=sum(r['original']['active'] for r in rs)
    totals['gray']=sum(r['gray']['active'] for r in rs)
    totals['inclusive_ms_sum_of_medians']={key:sum(r['timing'][key]['inclusive']['ms'] for r in rs) for key in rs[0]['timing']}
    expected=dict(layers=276,dots=571392,sites=2606759936,AU=105498597,cv=27626816,fallback=16132449,
                  tiles=10182656,active=9874557,gray=7064904)
    doc['totals']=totals
    doc['passed']=all(totals[key]==val for key,val in expected.items())
    out.write_text(json.dumps(doc,indent=2)+'\n')
    print(totals,flush=True)
    if not doc['passed']: raise ValueError((expected,totals))

if __name__=='__main__': main()
