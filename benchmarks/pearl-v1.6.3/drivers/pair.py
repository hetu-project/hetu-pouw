import json,time,hashlib,ast,sys
from pathlib import Path
import nvenergy as nv
from native import OfflineControl
def main():
    import vllm
    import os
    model=os.environ['PEARL_MODEL']
    cases=json.loads(Path('cases.json').read_text())
    llm=vllm.LLM(model=model,worker_extension_cls='native.OfflineControl',enforce_eager=True,max_model_len=2688,max_num_seqs=32,max_num_batched_tokens=16384,gpu_memory_utilization=.77,attention_config={'backend':'TRITON_ATTN'},enable_prefix_caching=False,disable_log_stats=True,seed=42)
    param=vllm.SamplingParams(temperature=0,max_tokens=64,ignore_eos=True,detokenize=False)
    def mode(k,p=False):
        return llm.collective_rpc('offline_mode',args=(k,p))[0]
    def run(inputs):
        out=llm.generate([dict(prompt_token_ids=x) for x in inputs],param,use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in out]
    def log(**kw):
        with open("measured.jsonl","a") as f:print(json.dumps(kw),file=f)
    def grade(y,c):
        mask=[]
        for row,opts in zip(y,c['expected'],strict=True):
            end=next((j for j,x in enumerate(row) if x in (128001,128008,128009)),64)
            mask.append(int(row[:end] in opts))
        return mask
    for k in 'DP':
        mode(k);run(cases[0]['inputs'][:2])
    for c in cases:
        for count in [1,25]:
            inp=c['inputs'][:count]
            for j,k in enumerate('DPPDDPPD'):
                stat=mode(k,j<2)
                i=stat['gpu']
                start=nv.energy_mj(i);ts=time.perf_counter()
                y=run(inp)
                elapsed=time.perf_counter()-ts
                energy=nv.energy_mj(i)-start
                ops=mode(k)['previous']
                mac=sum(a*b*d*num for key,num in ops.items() for a,b,d in [ast.literal_eval(key[6:])])
                if not j: ref=y
                assert all(len(z)==64 for z in y)
                mask=grade(y,c) if count==25 else []
                log(epoch=c['epoch'],count=count,mode=k,probe=j<2,sec=elapsed,mJ=energy,mac=mac,ops=ops,gpu=i,same=sum(a==b for a,b in zip(y,ref)),high=sum(mask),first=y[0]==ref[0],digest=hashlib.sha256(json.dumps(y).encode()).hexdigest())
        mode("D")
        params=vllm.SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False,prompt_logprobs=0)
        for rep in range(2):
            inputs=[dict(prompt_token_ids=inp[idx]+ref[idx]+seq) for idx,seq in zip(c['ids'],c['seq'])]
            ts=time.perf_counter()
            losses=[]
            for pos in range(0,35,4):
                out=llm.generate(inputs[pos:pos+4],params,use_tqdm=False)
                for row in out:
                    losses.extend([-float(pr[z].logprob) for z,pr in zip(row.prompt_token_ids[-512:],row.prompt_logprobs[-512:])])
            assert len(losses)==17920 and all(0<=v<1e6 for v in losses)
            log(epoch=c['epoch'],mode='score',rep=rep,sec=time.perf_counter()-ts,targets=len(losses),lossdigest=hashlib.sha256(json.dumps(losses).encode()).hexdigest(),grades=grade(ref,c))
if __name__=='__main__':main()
