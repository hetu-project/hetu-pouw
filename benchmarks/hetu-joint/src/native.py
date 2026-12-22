"""Native Pearl serving path. Only synthetic jobs, local models, no gateway. No changes to the CUDA operators."""
import sys,os,json,time,subprocess,argparse,statistics
from pathlib import Path
import nvenergy as nv
import task
def control(worker,mode,probe):
    import torch
    from vllm_miner.config import config
    from vllm_miner.mining_state import get_async_manager
    import vllm_miner.vllm_kernels as kernels
    import vllm_miner.pearl_moe_experts as moe
    import nvenergy as nv
    from collections import Counter
    m=get_async_manager()
    assert type(m._client).__name__=='DummyMiningClient'
    for s in (config.settings,m._conf):
        assert s.no_gateway and s.skip_block_submission
        s.no_mining=mode=='D'
    # Only the eligibility rule is restricted. Restore the stock selector for D/P.
    config.__dict__.pop('should_use_noisy_gemm',None)
    if mode in ('Q','A'):
        stock=config.should_use_noisy_gemm
        shapes={(5120,2048)} if mode=='Q' else {(5120,2048),(2048,4096)}
        def selected(m,n,k):
            return (n,k) in shapes and stock(m,n,k)
        config.should_use_noisy_gemm=selected
    if not hasattr(kernels,'_lab_hits'):
        kernels._lab_hits=Counter()
        kernels._orig_joint=kernels.pearl_gemm_noisy
        kernels._orig_expert=moe.PearlMoEExperts._apply_per_expert_gemm1
    old=dict(kernels._lab_hits);kernels._lab_hits.clear()
    def dense(*args,**kw):
        x=args[0] if args else kw['a']
        w=args[1] if args else kw['b']
        kernels._lab_hits['dense '+str((int(x.shape[0]),int(w.shape[0]),int(w.shape[1])))]+=1
        return kernels._orig_joint(*args,**kw)
    def experts(obj,*args,**kw):
        kernels._lab_hits['expert '+str(tuple(int(kw[k]) for k in ('num_tokens','N','K','top_k_num')))]+=1
        return kernels._orig_expert(obj,*args,**kw)
    kernels.pearl_gemm_noisy=dense if probe else kernels._orig_joint
    moe.PearlMoEExperts._apply_per_expert_gemm1=experts if probe else kernels._orig_expert
    torch.cuda.synchronize()
    return dict(gpu=nv.physical_index(0),active=not m._conf.no_mining,previous=old,client=type(m._client).__name__)
class OfflineControl:
    def offline_mode(self,mode,probe):
        return control(self,mode,probe)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--route',action='store_true');a.add_argument('name');a.add_argument('--model',default='moe')
    a.add_argument('--gpu',type=int,default=0);a.add_argument('--batch',type=int,default=16)
    a.add_argument('--steps',type=int,default=1);a.add_argument('--iters',type=int,default=4);a.add_argument('--pairs',type=int,default=4)
    args=a.parse_args()
    i=args.gpu
    assert int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<768
    assert os.environ['MINER_NO_GATEWAY']=='true' and os.environ['MINER_SKIP_BLOCK_SUBMISSION']=='true'
    os.environ.update(CUDA_VISIBLE_DEVICES=str(i),VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ENABLE_V1_MULTIPROCESSING='1')
    import vllm
    from transformers import AutoTokenizer
    root=Path('raw')/args.name;root.mkdir()
    model=str(Path('models',args.model).resolve())
    llm=vllm.LLM(model=model,worker_extension_cls='native.OfflineControl',enforce_eager=True,max_model_len=2048,max_num_seqs=max(32,args.batch),max_num_batched_tokens=max(16384,512*args.batch),gpu_memory_utilization=.77,attention_config={'backend':'TRITON_ATTN'},enable_prefix_caching=False,disable_log_stats=True,seed=42)
    ids,gold,_=task.make(AutoTokenizer.from_pretrained(model,local_files_only=True),args.batch,512,91)
    prompts=[{'prompt_token_ids':x} for x in ids]
    param=vllm.SamplingParams(temperature=0,max_tokens=args.steps,ignore_eos=True,detokenize=False)
    def mode(k,probe=False):
        v=llm.collective_rpc('offline_mode',args=(k,probe))[0]
        assert v['gpu']==i and v['active']==(k!='D')
        return v
    def run():
        out=llm.generate(prompts,param,use_tqdm=False)
        ans=[list(o.outputs[0].token_ids) for o in out]
        assert len(ans)==args.batch and all(len(z)==args.steps for z in ans)
        return ans
    with (root/'test.jsonl').open('x') as f:
        def log(**a):
            print(a,flush=True);f.write(json.dumps(a)+'\n');f.flush()
        log(kind='info',args=vars(args),vllm=vllm.__version__)
        ref={}
        for arm in (('D','P','Q','A') if args.route else ('D','P')):
            mode(arm,True)
            ref[arm]=run()
            v=mode(arm,False)
            log(kind='validation',arm=arm,value=v,output=ref[arm])
            assert bool(v['previous'])==(arm!='D')
            if arm in ('Q','A'):
                # vLLM can dispatch more than one prefill sub-batch. Check both shape and layer count for each.
                import ast
                counts={}
                for text,count in v['previous'].items():
                    assert text.startswith('dense ') and count%48==0
                    rows,n,k=ast.literal_eval(text[6:])
                    assert 1024<=rows<=args.batch*512
                    counts[n,k]=counts.get((n,k),0)+rows*(count//48)
                assert set(counts)==({(5120,2048)} if arm=='Q' else {(5120,2048),(2048,4096)})
                assert len(set(counts.values()))==1 and 0<max(counts.values())<=args.batch*512
        if args.route:
            from design import design
            assert args.pairs==4
            order=design(['D','P','Q','A'],40563)
        else:order=['DP' if j%2==0 else 'PD' for j in range(args.pairs)]
        for j in range(args.pairs):
            for arm in order[j]:
                mode(arm)
                assert not Path('STOP').exists() and nv.temp_c(i)<83
                run();run()
                e=nv.energy_mj(i);t=time.perf_counter()
                data=[run() for _ in range(args.iters)]
                s=time.perf_counter()-t;h=nv.energy_mj(i)
                assert h>e
                log(kind='test',arm=arm,round=j,s=s,j=(h-e)/1000,em0=e,em1=h,changed=sum(a!=b for v in data for a,b in zip(v,ref['D'])),instability=sum(r!=ref[arm] for r in data))
        (root/'pass').write_text('complete')
if __name__=='__main__':main()
