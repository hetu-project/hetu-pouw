"""Finite E4M3FN integer dot product S of paper 03, sections 3/4.
python r37/fp37.py SAMPLEDIR OUTPUT.json
Expects v17 ds_X.fp8 ds_W.fp8 qw_X.fp8 qw_W.fp8, 64 rows per layer.
Fixed data on device, one graph per method when available. No outer FP scaling.
"""
import sys, json, os, statistics, base64, random
from pathlib import Path
import numpy as np

# v17 baseline/bench/codebook.csv, all 256 byte rows (NaN rows padded with zeros).
LUT5='AA4cKtHf7fsJFyUz2uj2BBIu4/8b0OwIJPUt/s8H2BDh6vP8BQ4XICnU5vgKHC7Z6w8z8BTR9RnWHv/gKAnqMhPV/ifpEtT9JhH859IkD/rlIvjOC+Ee9DHd8AMWKdXo+yHgBizrEdD22ycM8dYiB+wd5xjiE90O2Do1MCsmIQAA8uTWLyETBffp280mGAr87tIdAeUwFPjcC9MCMfko8B8WDQT78ung1ywaCPbk0icV8c0Q7C8L5yriASDY9xbO7SsC2RfuLAPa7wQZLtzxBhveCDL1H+IMzyMQ/erXKxgF3yD61BXvMAol2fQPKt75FOMZ6B7tI/IoxsvQ1drfAAASJAfq/N/xAxUnCu3/EfQGKvAUCc/zFwz2D/nj/Ob/6ezv8vX4+/4w2N7kGR8l/AIOGvcD4Oz41RwF7gbvBx8I2goL3Q3fDxASFOfpGhzv8ST5zgHWCQ0R6vL6Agrj6/MD5PQE5fXW5tf36NnKGQr7DO7/4fLU5cfpC/7x5NcAAO7c+RYEIQ/969n2EwHvDPrWEOz3MQ3p9ArxBx0EGgEXFBEOCwgFAtAoIhzn4dsE/vLmCf0gFAgr5PsS+hH54fgm9vUj8yHx8O7sGRfm5BEP3Acy/yr38+8WDgb+9h0VDf0cDPwbCyoaKQkYJzbn9gX0EgEfDiwbORf1Ag8cKQAAFSrq/xTU6f4TKOj9Eifn/Cb7JfrP+SP49/b19PPy8fDu7Oro5uTiNdzY1CUhHRkVDQX99e3l3dUaCvrq2h8P/98U9NQJ6R7+Eyjo/RIn5/wm+9D6z/kj+Pf29fTz8vHw7uzq6Obk4uDc2NTQzB0ZFQ0F/fXt5d3VxQr66trKAADr1hYB7CwXAu3YGAPu2RkE2gXbBjEH3QgJCgsMDQ4PEBIUFhgaHB7LJCgs29/j5+vz+wMLExsjK+b2BhYm4fEBIewMLPcX4gLt2BgD7tkZBNoFMAYxB90ICQoLDA0ODxASFBYYGhweICQoLDA04+fr8/sDCxMbIys79gYWJjYAABcu0xAnzOP6ESjNCiE43fQiBDLu0P4s6Pji8gLs/Ob28Ork3tjSzDjg1MguIhYwJAz0Aur44MjWGA4E1MoyAvjkHOLOBvIq8BQ46g4MMOIGKP7U9szuNuYE/PTs5AL68uL46Nju3vTk6srQ1twuNDogLBIeBBD2As4yJBYI+gAA6dIt8Nk0HQbv2DP238gjDN78zhIwAtQYCB4O/hQEGgoQFhwiKC40yCAsONLe6tDc9Az+FgggOCro8vwsNs7+CBzkHjL6DtYQ7MgW8vTQHvrYAiwKNBLKGvwEDBQc/gYOHggYKBIiDBwWNjAqJNLMxuDU7uL88Ar+Ms7c6vgGAAD//gb8+wMCAQD/B/38+wMCAP78AwH//QQABQH9Av4D/wABAgMEBQb+AAIE/f8B+vwABP8D/gIGAQD//gYF+wMCAP4FAwH//QQA/AH9Av4D/wABAgMEBf0HAAIEBggBAwUJBAgMBwsGCgkREA8ODQwLEhAXFRwaIR8tKS4zOD0AAAEC+gQF/f7/AAH5AwQF/f4AAgT9/wED/AD7/wP+Av0BAP/+/fz7+gIA/vwDAf8GBAD8Af0C/vr/AAEC+vsF/f4AAvv9/wED/AAE/wP+Av0BAP/+/fz7A/kA/vz6+P/9+/f8+PT59fr29+/w8fLz9PXu8Onr5Obf4dPX0s3IwwA='
C5=(-910860,2994210,-3311244,1234455,15636430)
C3=(127*256,129*256,-127*129)

def decode(c):
    a=c&127
    if a==127: return 0
    v=a if a<8 else (8+a%8) << (a//8-1)
    return -v if c&128 else v

def make_tables():
    h=np.array([decode(i) for i in range(256)],dtype=np.int32)
    five=np.frombuffer(base64.b64decode(LUT5),dtype=np.int8).reshape(5,256).copy()
    check=five.astype(np.int64)
    assert np.array_equal((check.T*np.array(C5))@check,np.outer(h.astype(np.int64),h))
    three=np.zeros((3,4,256),np.int8)
    for s in range(4):
        for b in range(256):
            z=int(h[b])
            m=z//(1<<s) if z%(1<<s)==0 and abs(z)<(32768<<s) else 0
            d=(127*m+128)%256-128
            v=(m-127*d)//256
            u=v+d
            assert 127*u+129*v==m and -128<=u<=127 and -128<=v<=127
            three[:,s,b]=(u,v,d)
    return h,five,three

def numpy3(b,h,t):
    x=h[b].astype(np.int64)
    bad=np.stack([((x%(1<<s))!=0)|(np.abs(x)>=(32768<<s)) for s in range(4)])
    sh=3-bad.sum(2)[::-1].argmin(0)
    keep=~bad[sh,np.arange(len(x))]
    digits=t[:,sh[:,None],b].astype(np.int64)
    return x,sh,x*keep,digits

def cpu_test():
    h,five,t=make_tables()
    rng=np.random.default_rng(37701)
    cases=[('stress',rng.integers(0,127,(2,64,512),dtype=np.uint8))]
    if len(sys.argv)>2:
        cases.extend((f'{tag}/{layer}',(x,w)) for tag,layer,x,w in samples(Path(sys.argv[2])))
    for name,(a,b) in cases:
        x,s,x0,p=numpy3(a,h,t)
        w,l,w0,q=numpy3(b,h,t)
        ref=x@w.T
        via5=sum(c*(d[a].astype(np.int64)@d[b].astype(np.int64).T)for c,d in zip(C5,five))
        via3=sum(c*(u@v.T) for c,u,v in zip(C3,p,q))*(1<<(s[:,None]+l[None,:]))
        out=via3+(x-x0)@w.T+x0@(w-w0).T
        assert np.array_equal(via5,ref) and np.array_equal(out,ref)
        print(name,'CPU exact S',ref.size,'exceptions',np.count_nonzero(x-x0),np.count_nonzero(w-w0))

def samples(path):
    for tag,k,d in (('qw',4864,24),('ds',8960,28)):
        x,w=[np.memmap(path/f'{tag}_{side}.fp8',dtype=np.uint8,mode='r',shape=(d,64,k)) for side in ('X','W')]
        for layer in ([0,d//2,d-1] if not os.environ.get('FP37_ALL') else range(d)):
            a,b=x[layer].copy(),w[layer].copy()
            if ((a&127)==127).any() or ((b&127)==127).any():raise ValueError('E4M3FN NaN')
            yield tag,layer,a,b

if __name__=='__main__' and sys.argv[1:2]==['--cpu-test']:
    cpu_test()
    raise SystemExit

import torch
import triton
import triton.language as tl

@triton.jit
def _pick(Z,H,S,K:tl.constexpr,P:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,P)
    b=tl.load(Z+i*K+j,mask=j<K,other=0).to(tl.int32)
    z=tl.load(H+b)
    best=tl.full((),2147483647,tl.int32)
    win=tl.full((),0,tl.int32)
    for t in tl.static_range(4):
        lost=((z & ((1<<t)-1))!=0)|(tl.abs(z)>=(32768<<t))
        count=tl.sum(lost.to(tl.int32),0)
        win=tl.where(count<=best,t,win)
        best=tl.minimum(best,count)
    tl.store(S+i,win)

@triton.jit
def _pack3(Z,H,T,S,D,C,I,V,Wide,K:tl.constexpr,XR:tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)*256+tl.arange(0,256)
    r=row*K+j
    s=tl.load(S+row)
    b=tl.load(Z+r).to(tl.int32)
    z=tl.load(H+b)
    index=s*256+b
    for lane in tl.static_range(3):
        tl.store(D+lane*64*K+r,tl.load(T+lane*1024+index))
    bad=(((z & ((1<<s)-1))!=0)|(tl.abs(z)>=(32768<<s))).to(tl.int32)
    # Store X0 and full W. Exceptions at the same coordinate count only once.
    if XR:
        tl.store(Wide+j*64+row,tl.where(bad!=0,0,z))
    else:
        tl.store(Wide+j*64+row,z)
    nz=tl.sum(bad,0)
    if nz>0:
        base=tl.atomic_add(C+row,nz)
        dst=row*K+base+tl.cumsum(bad,0)-1
        tl.store(I+dst,j,mask=bad!=0)
        tl.store(V+dst,z,mask=bad!=0)

@triton.jit
def _pack5(Z,T,D,K:tl.constexpr):
    r=tl.program_id(0)*256+tl.arange(0,256)
    b=tl.load(Z+r).to(tl.int32)
    for lane in tl.static_range(5):
        tl.store(D+lane*64*K+r,tl.load(T+lane*256+b))

@triton.jit
def _sparse(C,I,V,Other,Out,K:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*16+tl.arange(0,16)
    m=tl.load(C+row)
    acc=tl.full((16,),0,tl.int64)
    for off in range(0,m,16):
        p=off+tl.arange(0,16)
        loc=tl.load(I+row*K+p,mask=p<m,other=0)
        v=tl.load(V+row*K+p,mask=p<m,other=0).to(tl.int64)
        z=tl.load(Other+loc[:,None]*64+col[None,:]).to(tl.int64)
        acc+=tl.sum(v[:,None]*z,0)
    tl.store(Out+row*64+col,acc)

@triton.jit
def _sum3(A,B,D,Xs,Ws,Rx,Rw,Out):
    k=tl.program_id(0)*128+tl.arange(0,128)
    a=tl.load(A+k).to(tl.int64)
    b=tl.load(B+k).to(tl.int64)
    d=tl.load(D+k).to(tl.int64)
    shift=tl.load(Xs+k//64)+tl.load(Ws+k%64)
    core=(32512*a+33024*b-16383*d)*(1<<shift)
    tail=tl.load(Rx+k)+tl.load(Rw+(k%64)*64+k//64)
    tl.store(Out+k,core+tail)

@triton.jit
def _sum5(A,B,C,D,E,Out):
    k=tl.program_id(0)*128+tl.arange(0,128)
    a=tl.load(A+k).to(tl.int64)
    b=tl.load(B+k).to(tl.int64)
    c=tl.load(C+k).to(tl.int64)
    d=tl.load(D+k).to(tl.int64)
    e=tl.load(E+k).to(tl.int64)
    tl.store(Out+k,-910860*a+2994210*b-3311244*c+1234455*d+15636430*e)

def build_devices(a,b,h,five,three):
    k=a.shape[-1]
    assert a.shape==b.shape==(64,k) and k%256==0 and k<=8960
    x,w,H,T5,T3=[torch.from_numpy(z).cuda()for z in (a,b,h,five,three)]
    def buf(*size,dtype=torch.int32):
        return torch.empty(size,dtype=dtype,device='cuda')
    def pack3(data,xside,fixed=False):
        s=buf(64)
        d=buf(3,64,k,dtype=torch.int8)
        cnt=buf(64).zero_()
        idx=buf(64,k)
        val=buf(64,k)
        wide=buf(k,64)
        if fixed:
            s.fill_(0 if xside else 3)
        else:
            _pick[(64,)](data,H,s,k,triton.next_power_of_2(k),num_warps=8)
        _pack3[(64,k//256)](data,H,T3,s,d,cnt,idx,val,wide,k,xside)
        return d,s,(cnt,idx,val),wide
    def pack5(data):
        d=buf(5,64,k,dtype=torch.int8)
        _pack5[(64*k//256,)](data,T5,d,k)
        return d
    def dot(d,q):
        return [torch._int_mm(u,v.T) for u,v in zip(d.unbind(),q.unbind())]
    def fix(source,other):
        dst=buf(64,64,dtype=torch.int64)
        _sparse[(64,4)](*source[2],other[3],dst,k,num_warps=1)
        return dst
    def three_mm(l,r):
        ps=dot(l[0],r[0])
        rx,rw=fix(l,r),fix(r,l)
        ans=buf(64,64,dtype=torch.int64)
        _sum3[(32,)](*ps,l[1],r[1],rx,rw,ans)
        return ans
    def five_mm(l,r):
        ans=buf(64,64,dtype=torch.int64)
        _sum5[(32,)](*dot(l,r),ans)
        return ans
    l,r=pack3(x,True),pack3(w,False)
    fa,fb=pack3(x,True,True),pack3(w,False,True)
    a5,b5=pack5(x),pack5(w)
    details={}
    for label,raw,pack in [('x',a,l),('w',b,r)]:
        z,sh,keep,dig=numpy3(raw,h,three)
        assert np.array_equal(sh,pack[1].cpu().numpy())
        assert np.array_equal(dig,pack[0].cpu().numpy())
        cnt=pack[2][0].cpu().numpy()
        assert np.array_equal(cnt,(z!=keep).sum(1))
        details[label+'_shift_hist']=np.bincount(sh,minlength=4).tolist()
        details[label+'_exceptions']=int(cnt.sum())
        details[label+'_max_per_row']=int(cnt.max())
    details['fixed_x_exceptions']=int(fa[2][0].sum())
    details['fixed_w_exceptions']=int(fb[2][0].sum())
    details['fixed_visit_pct']=100*(details['fixed_x_exceptions']+details['fixed_w_exceptions'])/(64*k)
    details['visit_pct']=100*(details['x_exceptions']+details['w_exceptions'])/(64*k)
    core=sum(c*v.long()for c,v in zip(C3,dot(l[0],r[0])))*(1<<(l[1][:,None]+r[1][None,:]))
    functions={
        'fixed_prepacked':lambda:three_mm(fa,fb),
        'fixed_packX':lambda:three_mm(pack3(x,True,True),fb),
        'fixed_packXW':lambda:three_mm(pack3(x,True,True),pack3(w,False,True)),
        'three_prepacked':lambda:three_mm(l,r),
        'five_prepacked':lambda:five_mm(a5,b5),
        'three_packX':lambda:three_mm(pack3(x,True),r),
        'five_packX':lambda:five_mm(pack5(x),b5),
        'three_packXW':lambda:three_mm(pack3(x,True),pack3(w,False)),
        'five_packXW':lambda:five_mm(pack5(x),pack5(w))}
    return functions,details,core

def graph_for(fn):
    for i in range(4): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        out=fn()
    # Keep operand storage and lookup tables referenced throughout graph replay.
    def apply(_keep=fn):
        graph.replay()
        return out
    return apply

def measure(tag,layer,x,w,tables,rounds,iters,graph):
    # All reference ops are signed int64 including multiply; performed on host.
    h=tables[0]
    ref=h[x].astype(np.int64)@h[w].astype(np.int64).T
    f,counts,core=build_devices(x,w,*tables)
    result=dict(tag=tag,layer=layer,M=64,N=64,K=x.shape[1],
                checks_per_output=ref.size,reference_maxabs=int(np.abs(ref).max()),
                unrepaired_errors=int((core.cpu().numpy()!=ref).sum()),**counts)
    def err(v):
        assert v.dtype==torch.int64 and v.shape==(64,64)
        return int((v.cpu().numpy()!=ref).sum())
    for key,fn in f.items():
        assert err(fn())==0,('mismatch before benchmark',tag,layer,key)
    if graph:
        f={key:graph_for(fn) for key,fn in f.items()}
    for key,fn in f.items():
        assert err(fn())==0,('mismatch after setup',tag,layer,key)
    # Shuffle complete rounds. Record before replay and after execution.
    # Keep each event alive until synchronization. No CPU reference in timing.
    rng=random.Random(3761+layer)
    events=[]
    order=[]
    for r in range(rounds):
        row=list(f);rng.shuffle(row)
        order.append(row)
        for key in row:
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            events.append((key,start,end))
    for key,start,end in events:
        start.record()
        for _ in range(iters): y=f[key]()
        end.record()
    torch.cuda.synchronize()
    times={key:[]for key in f}
    for key,start,end in events:
        t=start.elapsed_time(end)*1e3/iters
        assert t>0
        times[key].append(t)
    result.update(order=order,arms={})
    for key,fn in f.items():
        dif=err(fn())
        assert not dif,('mismatch final',tag,layer,key,dif)
        us=times[key]
        result['arms'][key]=dict(mismatches=dif,us=us,median_us=statistics.median(us),
                                 p95_round_mean_us=float(np.percentile(us,95)))
    result['paired_time_ratio']={}
    for regime in ('prepacked','packX','packXW'):
        for kind in ('three','fixed'):
            val=statistics.median(a/b for a,b in zip(times[kind+'_'+regime],times['five_'+regime]))
            result['paired_time_ratio'][kind+'_over_five_'+regime]=val
    print(tag,layer,'before',result['unrepaired_errors'],'after 0',
          {k:round(v['median_us'],3)for k,v in result['arms'].items()},flush=True)
    return result

@torch.inference_mode()
def main():
    if not __debug__: raise RuntimeError('assertions required')
    source=Path(sys.argv[1]);target=Path(sys.argv[2])
    assert not target.exists(),str(target)
    tables=make_tables()
    rounds=int(os.environ.get('FP37_ROUNDS','11'))
    iters=int(os.environ.get('FP37_ITERS','40'))
    graph=not bool(os.environ.get('FP37_EAGER'))
    device=torch.cuda.get_device_name(0)
    assert torch.cuda.is_available()
    report=dict(device=device,torch=str(torch.__version__),cuda=str(torch.version.cuda),
                triton=triton.__version__,cuda_graphs=graph,rounds=rounds,iterations=iters,
                reference='CPU INT64 h(X) @ h(W).T where h=512*finite E4M3FN; integer S only',
                input='v17 captured slices, each repeatedly evaluated; no external scale',
                arms={'five':'v17 codebook 94/9, five INT8 products',
                      'three':'paper section 4 adaptive b=8 per-row best shift, exact two-sided sparse repair',
                      'fixed':'b=8 shift 0 on X, 3 on W, exact two-sided sparse repair'},
                regimes={'prepacked':'prepack both operands; time all GEMMs, correction and merging',
                         'packX':'pack activation each call, reuse packed weight; include correction/merge',
                         'packXW':'pack both each call; include correction/merge'},
                timing='CUDA event microseconds per call. Excludes file I/O, initial upload, LUT, compilation, graph creation, checks. Includes replay dispatch gaps.',
                unit='microseconds',cases=[])
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for tag,layer,x,w in samples(source):
            record=measure(tag,layer,x,w,tables,rounds,iters,graph)
            report['cases'].append(record)
        # A separate double-exception test (both signs, every finite code).
        rng=np.random.default_rng(377137)
        alphabet=np.array([b for b in range(256)if (b&127)!=127],np.uint8)
        x,w=rng.choice(alphabet,size=(2,64,512))
        report['stress']=measure('stress',-1,x,w,tables,2,3,graph)
    torch.cuda.synchronize()
    report['all_equal']=True
    with target.open('x') as out:json.dump(report,out,indent=2,allow_nan=False)
    print('FP37 completed',len(report['cases']),target,flush=True)
if __name__=='__main__':main()
