"""Isolated numeric CUDA unit test. Artificial matrix factors to force carry.
Never used in timed runs, never counted towards any work or inference.
"""
import os,sys,json
from pathlib import Path
import nvenergy as nv
gpu=int(sys.argv[1]);nv.init()
assert nv.temp_c(gpu)<77 and not Path('STOP').exists()
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(gpu)
import torch,ops
sys.path.insert(0,str(Path('r34').resolve()))
import compare,route
from compare import queue
from functools import partial
go=route.go
def packed(value,device='cuda'):
    assert queue.active is not None
    h=go.make_pow_target_tensor(value,device='cpu').pin_memory()
    queue.active.append(h)
    return h.to(device,non_blocking=True)
@torch.inference_mode()
def run():
    assert '/r37/marked/' in sys.modules['pearl_gemm'].__file__
    assert nv.physical_index(0)==gpu and torch.cuda.mem_get_info()[0] > 48000*2**20
    torch.cuda.set_per_process_memory_fraction(.10)
    dst=Path('raw')/sys.argv[2];dst.mkdir(exist_ok=False)
    print(ops.start(),torch.cuda.get_device_name())
    ops.joint=compare.alternate['pearl_gemm_noisy']
    compare.alternate.update(tensor_hash=partial(go.tensor_hash,threads_per_block=256,num_stages=2),make_pow_target_tensor=packed)
    m,n,k=1024,3584,18944
    a=torch.zeros((m,k),device='cuda',dtype=torch.int8);b=torch.zeros((n,k),device='cuda',dtype=torch.int8)
    x=torch.full((m,),.004,device='cuda');y=torch.full((n,),.005,device='cuda')
    with (dst/'test.jsonl').open('x') as f:
        for tag,cx,cy in [('row',1,0),('col',0,1),('cross',1,1),('all',8,14),('reset',0,0)]:
            a.zero_();b.zero_()
            if cx:a[:(m if cx>1 else 1),:]=3
            if cy:
                sl=b[-(n if cy>1 else 1):];sl[:,::2]=3;sl[:,1::2]=-3
            ref=ops.mat(False,a,b,x,y)
            z=torch._int_mm(a,b.T)
            assert torch.equal(ref,(z.float()*(x[:,None]*y[None,:])).bfloat16())
            for stage in (4,5,6):
                buf={}
                def cb(**kw):
                    assert kw['run_noising_A'] and kw['run_noising_B'] and not kw['skip_denoising'] and not kw['skip_reduction']
                    for name in ['EBL','EAR']:
                        v=kw[name+'_R_major'].zero_()
                        v[:,0]=1;v[:,1]=-1
                        if name=='EAR':v[1::2].neg_()
                        kw[name+'_K_major'].copy_(v.T)
                    kw.update(AxEBL_int32=torch.zeros((m,128),device='cuda',dtype=torch.int32),
                              EARxBpEB_int32=torch.zeros((n,128),device='cuda',dtype=torch.int32),
                              pipeline_stages=stage,swizzle_n_maj=False,swizzle=8)
                    buf.update(kw)
                    return route.original(**kw)
                compare.alternate.update(noisy_gemm=cb)
                q=ops.mat(True,a,b,x,y);queue.flush()
                def count(v,sz):return int(((v< -32896)|(v>32639)).view(-1,sz*128).any(1).sum())
                u,v=buf['AxEBL_int32'],buf['EARxBpEB_int32']
                rx,ry=count(u,128),count(v,256)
                dif=int((q.view(torch.int16)!=ref.view(torch.int16)).sum())
                corr=u.double()@buf['EBR'].double().T+buf['EAL'].double()@v.double().T
                resid=int(((torch._int_mm(buf['ApEA'],buf['BpEB'].T).double()-corr)!=z.double()).sum())
                row=dict(gpu=gpu,stage=stage,case=tag,x=rx,y=ry,wide=rx*14+ry*8-rx*ry,tiles=112,changed=dif,intdiff=resid,total=q.numel())
                print(row,flush=True);f.write(json.dumps(row)+'\n');f.flush()
                assert (rx,ry)==(cx,cy) and dif==resid==0
    (dst/'pass').write_text('complete')
try:run()
finally:queue.flush();ops.finish()
