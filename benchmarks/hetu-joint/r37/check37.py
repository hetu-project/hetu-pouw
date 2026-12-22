"""First compare the unmodified numerical tail, INT32->FP16 tail, and three byte recovery.
Inputs are synthetic, all use the same full GEMM including its ordinary work checks.
"""
import os,sys,math,json,statistics,random
from pathlib import Path
import nvenergy as nv
slot=int(sys.argv[1]); nv.init()
assert nv.snapshot(slot)['temp_c']<78
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(slot)
import torch,ops
sys.path.insert(0,str(Path('r34').resolve()))
import compare,route
from compare import queue
go=route.go
from functools import partial
def packed(value,device='cuda'):
    assert queue.active is not None
    h=go.make_pow_target_tensor(value,device='cpu').pin_memory()
    queue.active.append(h)
    return h.to(device,non_blocking=True)
def select(kw,arm,buf=None):
    assert not kw['skip_denoising'] and not kw['skip_reduction'] and kw['run_noising_A'] and kw['run_noising_B']
    if arm not in ['ref','early']:
        for tag,sz in [('AxEBL',kw['A'].shape[0]),('EARxBpEB',kw['B'].shape[0])]:
            kw[tag+'_int32']=torch.zeros((sz,128),device='cuda',dtype=torch.int32)
        if arm!='i32':
            # Dedicated per-call scratch. Inputs EAL,EBR remain intact.
            kw['pipeline_stages']=4 if arm=='fixed' else 5
            kw.update(swizzle_n_maj=False,swizzle=8)
            if arm.startswith(('M','N')):
                kw.update(swizzle_n_maj=arm[0]=='N',swizzle=int(arm[1:]))
            if arm=='single':kw.update(k_blocks_per_split_noising_A=0,k_blocks_per_split_noising_B=0)
    if arm=='early':kw['pipeline_stages']=2
    if buf!=None:buf.update(kw)
    return route.original(**kw)
def run():
    assert '/r37/integer/'in sys.modules['pearl_gemm'].__file__
    assert nv.physical_index(0)==slot
    free,total=torch.cuda.mem_get_info()
    assert free > 48000*2**20
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.manual_seed(36017+slot)
    print(ops.start(),torch.cuda.get_device_name())
    ops.joint=compare.alternate['pearl_gemm_noisy']
    compare.alternate.update(tensor_hash=partial(go.tensor_hash,threads_per_block=256,num_stages=2),make_pow_target_tensor=packed)
    dst=Path('raw')/sys.argv[2];dst.mkdir(exist_ok=False)
    w=(dst/'test.jsonl').open('x')
    def write(**d):
        print(d);w.write(json.dumps(d)+'\n');w.flush()
    try:
        for tag in ['random','upper','cancel','small','slices' ]:
            m,n,k=(65536,3584,18944)if tag=='realshape' else (1024,3584,18944)
            if tag=='small':k=3584
            a=torch.randint(-63,64,(m,k),device='cuda',dtype=torch.int8)
            b=torch.randint(-63,64,(n,k),device='cuda',dtype=torch.int8)
            x=torch.rand(m,device='cuda')*.004;y=torch.rand(n,device='cuda')*.005
            if tag=='upper':
                a.fill_(63);b.fill_(63);b[::2,:]=-63
            if tag=='cancel':
                b.fill_(63);a[:,:k//2]=63;a[:,k//2:]=-63
                a[:,0]=62
            if tag=='slices':
                a.zero_();b.zero_()
                a[:,:3]=torch.tensor([63,39,1],dtype=torch.int8,device='cuda')
                b[:,:3]=torch.tensor([63,63,-1],dtype=torch.int8,device='cuda')
                x.fill_(0.1);y.fill_(0.1)
            def f(mode,buf=None):
                def cb(**kw):return select(kw,mode,buf)
                compare.alternate.update(noisy_gemm=cb)
                return ops.mat(mode!='D',a,b,x,y)
            v=f('D')
            if tag!='realshape':
                z=torch._int_mm(a,b.T)
                oracle=(z.float()*(x[:,None]*y[None,:])).bfloat16()
                write(tag=tag,arm='D',oracle_diff=int((v.view(torch.int16)!=oracle.view(torch.int16)).sum()))
            modes=['fixed','exact'] if tag!='realshape' else ['D','fixed','exact','M4','M16','N7','N14','single']
            for mode in modes:
                buf={};q=f(mode,buf);queue.flush()
                changes=int((v.view(torch.int16)!=q.view(torch.int16)).sum())
                d=dict(tag=tag,arm=mode,changed=changes,elements=v.numel(),maxdiff=float((v.float()-q.float()).abs().max()))
                if mode!='D':
                    for key in ['AxEBL','EARxBpEB']:
                        var=buf[key+'_int32']
                        d[key+'_loss']=int((var.half().int()!=var).sum())
                        d[key+'_max']=int(var.abs().max())
                        d[key+'_third']=int(((var< -32896)|(var>32639)).sum())
                if mode=='exact' and tag!='realshape':
                    ua=buf['AxEBL_int32'];ub=buf['EARxBpEB_int32']
                    for name,ref0,multi in [('AxEBL',ua,'EAL'),('EARxBpEB',ub,'EBR')]:
                        lm=buf[name+'_fp16'].view(torch.int8)
                        fh=buf[multi+'_fp16'].view(torch.int8)
                        decoded=lm[:,:128].int()+256*(lm[:,128:].int()+256*fh[:,128:].int())
                        assert torch.equal(decoded,ref0) and torch.equal(fh[:,:128],buf[multi])
                    # independent PyTorch integer-domain correction on sampled rows/columns
                    test0=torch._int_mm(buf['ApEA'],buf['BpEB'].T)
                    correction=ua.double()@buf['EBR'].double().T+buf['EAL'].double()@ub.double().T
                    d['int_diff']=int(((test0.double()-correction)!=z.double()).sum())
                write(**d)
                del buf,q
                if mode not in ('ref','i32') and changes:raise ValueError(d)
            if tag=='realshape':
                for r in range(8):
                    random.Random(r).shuffle(modes)
                    for arm in modes:
                        assert nv.temp_c(slot)<82
                        for _ in range(3):q=f(arm)
                        st=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        st.record()
                        for _ in range(14):q=f(arm)
                        end.record();end.synchronize();queue.flush()
                        write(tag='time',arm=arm,ms=st.elapsed_time(end)/14,r=r)
        (dst/'pass').write_text('complete\n')
    finally:
        w.close();queue.flush();ops.finish()
if __name__=='__main__':
    with torch.inference_mode():run()
