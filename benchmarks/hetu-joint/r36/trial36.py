"""Timed repeated resident inference and standalone offline operator load. Single card or data parallelism."""
import os,time,sys,gc,json,math,subprocess,argparse,random,statistics,traceback,multiprocessing as mp
from pathlib import Path
from design import design,audit
import nvenergy as nv
def write(f,row):
    f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
def guard(i):
    assert not Path('STOP').exists()
    if (nv.temp_c(i) or 0)>83:raise RuntimeError('thermal limit')
    # Approximate other device footprint after accounting for this process' cache.
    free,tot=torch.cuda.mem_get_info()
    used=(tot-free-torch.cuda.memory_reserved())/1024**2
    if used>3600:raise RuntimeError(f'other device memory {used:.0f} MiB')
    return int(used)

def measure(i,b,fn,iters,priming):
    guard(i)
    for q in range(priming):v=fn(q)
    torch.cuda.synchronize()
    b.wait()
    t0=nv.temp_c(i);pow0=nv.power_mw(i)
    b.wait()
    en0=nv.energy_mj(i);a=time.perf_counter_ns()
    for q in range(iters):v=fn(q)
    torch.cuda.synchronize()
    dense.queue.flush()
    # Include completion waits of all replicas in both energy and makespan.
    b.wait()
    c=time.perf_counter_ns();en1=nv.energy_mj(i)
    assert en1>en0 and c>a
    mem=guard(i)
    return v,dict(start=a,end=c,s=(c-a)/1e9,em0=en0,em1=en1,j=(en1-en0)/1000,temp0=t0,temp1=nv.temp_c(i),
                  mw0=pow0,mw1=nv.power_mw(i),otherMB=mem,iterations=iters,prime=priming)
def solo(i,b,log,opts,before):
    dense.go.noisy_gemm=dense.route.original;dense.go.gemm=dense.route.plain;ops.joint=dense.go.pearl_gemm_noisy
    # Common simulator, same unchanged joint operator, no model and no client.
    # Dimensions are multiples of the complete tiles. Only an on-device proxy.
    shapes=[(4096,24576,4096),(4096,37888,3584),(8192,8192,8192),(16384,16384,8192)]
    if before=='after':shapes.reverse()
    for m,n,k in shapes:
        a=torch.randint(-63,64,(4,m,k),dtype=torch.int8,device='cuda')
        w=torch.randint(-63,64,(n,k),dtype=torch.int8,device='cuda')
        sa=torch.full((m,),.003,dtype=torch.float32,device='cuda')
        sw=torch.full((n,),.002,dtype=torch.float32,device='cuda')
        def f(q):return ops.mat(True,a[q%4],w,sa,sw)
        y=f(0);z=ops.mat(False,a[0],w,sa,sw)
        diff=float((y.float()-z.float()).abs().max())
        changed=int((y!=z).sum())
        assert torch.isfinite(y).all()
        iters=max(15,math.ceil(opts.solo_s*170e12/(m*n*k)))
        ret,obs=measure(i,b,f,iters,max(5,iters//6))
        write(log,dict(kind='solo',phase=before,m=m,n=n,k=k,mac=m*n*k*iters,diff=diff,changed=changed,**obs))
        del y,z,ret,a,w,sa,sw
    gc.collect();torch.cuda.empty_cache()
def handle(phys,rank,b,opts,log):
    nv.init();i=nv.physical_index(0);assert i==phys
    torch.manual_seed(opts.seed+rank)
    torch.set_num_threads(2)
    state=ops.start()
    try:
        write(log,dict(kind='session',i=i,rank=rank,state=state,device=torch.cuda.get_device_name(),nvml=nv.snapshot(i),
          torch=torch.__version__,cuda=torch.version.cuda,seed=opts.seed,world=len(opts.indices),minrank=ops.config.settings.noise_rank,package=sys.modules['pearl_gemm'].__file__,fresh=os.environ.get('FRESH34','0')))
        if opts.solo_s:solo(i,b,log,opts,'before')
        for which,alias in enumerate(opts.models):
            model=dense.Model(alias)
            model.patch()
            write(log,dict(kind='model',alias=alias,layers=model.depth,layout=model.info()))
            for length,batch,steps in opts.sizes:
                key=f'{alias}.{length}.{batch}.{steps}';print('profile',i,key,time.time(),flush=True)
                modes=list(opts.modes)
                rows=design(modes,opts.seed+which+batch)
                if opts.pilot:rows=rows[:1]
                else:audit(rows)
                pools=[model.inputs(batch,length,opts.offset+rank*113+x) for x in range(opts.pool)]
                # Warm-up in every mode. Use a block length fixed before comparison.
                ids,gold,_=pools[0]
                model.configure('D');ref=model.step(ids,steps)
                for k in modes:
                    model.configure(k)
                    model.checking=True;v=model.step(ids,steps);model.checking=False
                    assert model.count(batch,length)==model.macs and bool(torch.isfinite(v).all())
                    write(log,dict(kind='check',key=key,arm=k,traced=model.traced,layers_tested=model.compared,factor_ranges=model.ranges,read_matches=model.checked_reads,copy_matches=model.checked_words,hashes=model.input_ids,mac=model.macs,calls=model.hits,**model.stats(v,ref,gold)))
                    if not k.startswith('Z'):
                        assert torch.equal(v.view(torch.int32),ref.view(torch.int32)) and all(x[-1]==0 for x in model.compared), (k,model.compared)
                del v,ref
                model.configure('D')
                for _ in range(2):model.step(ids,steps)
                torch.cuda.synchronize();start=time.monotonic()
                for _ in range(5):model.step(ids,steps)
                torch.cuda.synchronize()
                measured=(time.monotonic()-start)/5
                # Calculate an equal number of forward passes, common to every mode and replica.
                folder=Path('raw')/opts.run
                if rank==0:(folder/(key+'.iters')).write_text(str(max(opts.pool,math.ceil(opts.aim/measured/opts.pool)*opts.pool)))
                b.wait()
                iters=int((folder/(key+'.iters')).read_text())
                prime=max(2,math.ceil(opts.warm/measured))
                passes=0
                for cycle in range(opts.cycles):
                    if cycle and not opts.pilot:rows=design(modes,opts.seed+which+batch+cycle*151)
                    for row in rows:
                        if rank==0:print('run',key,passes,','.join(row),iters,flush=True)
                        reference=[];model.configure('D')
                        for ids0,gold0,_ in pools:reference.append(model.step(ids0,steps))
                        for pos,k in enumerate(row):
                            model.configure(k);mac=model.count(batch,length)
                            # Evaluate each of the actual prompts against the equal-precision control.
                            checks=[]
                            for j,(x,labels,names) in enumerate(pools):
                                z=model.step(x,steps);assert model.macs==mac
                                checks.append(model.stats(z,reference[j],labels))
                                del z
                            timed=[]
                            def f(q):
                                z=model.step(pools[q%len(pools)][0],steps)
                                timed.append(z)
                                return z
                            v,obs=measure(i,b,f,iters,prime)
                            assert model.macs==mac
                            g=model.stats(v,reference[-1],pools[-1][1])
                            assert g['digest']==checks[-1]['digest']
                            assert len(pools)==1 and len(timed)==iters+prime
                            timed_diff=sum(int((v.view(torch.int32)!=z.view(torch.int32)).sum()) for z in timed[-iters:])
                            assert timed_diff==0
                            timed.clear()
                            write(log,dict(kind='test',route_verified=iters,timed_changed=timed_diff,key=key,arm=k,round=passes,slot=pos,mac=mac*iters,calls=model.hits*iters,
                                changed=sum(r['changed'] for r in checks),topdiff=sum(r['topdiff'] for r in checks),
                                maxdiff=max(r['maxdiff'] for r in checks),correct=sum(r['correct'] for r in checks),cases=batch*len(pools),
                                tags=[t['digest'] for t in checks],tokens=batch*length*iters,generated=batch*steps*iters,**obs))
                            del v
                        dense.queue.flush()
                        del reference;passes+=1
                del pools
            del model;gc.collect();torch.cuda.empty_cache()
        if opts.solo_s:solo(i,b,log,opts,'after')
        write(log,dict(kind='complete',i=i))
    finally:ops.finish()

def worker(slot,rank,b,opts):
    global torch,ops,dense
    try:
        os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(slot)
        import torch,ops,model36 as dense
        with torch.inference_mode(),(Path('raw')/opts.run/('r'+str(rank)+'.jsonl')).open('x') as log:
            handle(slot,rank,b,opts,log)
    except BaseException:
        b.abort();traceback.print_exc();raise
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run');ap.add_argument('--gpu',default='0')
    ap.add_argument('--models',default='qd');ap.add_argument('--sizes',default='512x8x1')
    ap.add_argument('--modes',default='F,D,P,G1,G4,G,DN,FF')
    ap.add_argument('--cycles',type=int,default=1);ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--aim',type=float,default=1.2);ap.add_argument('--warm',type=float,default=.25)
    ap.add_argument('--solo-s',type=float,default=1.5);ap.add_argument('--pool',type=int,default=2)
    ap.add_argument('--seed',type=int,default=75610);ap.add_argument('--offset',type=int,default=0)
    o=ap.parse_args()
    assert __debug__ and o.run.isalnum()
    o.indices=[int(x) for x in o.gpu.split(',')]
    o.modes=o.modes.split(',')
    o.sizes=[tuple(map(int,s.split('x'))) for s in o.sizes.split(',')]
    assert len(set(o.indices))==len(o.indices) and 'D' in o.modes
    assert 0<o.aim<12 and 0<=o.solo_s<12 and 1<=o.cycles<=5
    for g in o.indices:
        m=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.used','--format=csv,noheader,nounits']))
        if m>=768:raise RuntimeError(f'GPU {g} busy: {m} MiB')
    dest=Path('raw')/o.run;dest.mkdir(exist_ok=False)
    (dest/'args.json').write_text(json.dumps(vars(o),indent=1))
    ctx=mp.get_context('spawn');b=ctx.Barrier(len(o.indices),timeout=240)
    children=[ctx.Process(target=worker,args=(g,j,b,o)) for j,g in enumerate(o.indices)]
    for p in children:p.start()
    for p in children:p.join()
    assert all(p.exitcode==0 for p in children)
    (dest/'pass').write_text('complete')
if __name__=='__main__':main()
