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
        with open("full.jsonl","a") as f:print(json.dumps(kw),file=f)
    def grade(y,c):
        mask=[]
        for row,opts in zip(y,c['expected'],strict=True):
            end=next((j for j,x in enumerate(row) if x in (128001,128008,128009)),64)
            mask.append(int(row[:end] in opts))
        return mask
    for k in 'DP':
        mode(k);run(cases[0]['inputs'][:2])

    import struct
    data=list(struct.iter_unpack('<2000I',Path('prompts.u32').read_bytes()))
    expected=json.loads(Path('expected.json').read_text())
    assert len(data)==len(expected)==1536
    tokenizer=llm.get_tokenizer()
    def verify(y,idx):
        stop=next((j for j,x in enumerate(y) if x in (128001,128008,128009)),64)
        try:return json.loads(tokenizer.decode(y[:stop],clean_up_tokenization_spaces=False))==expected[idx]
        except ValueError:return False
    for b in range(48):
        inputs=[list(x) for x in data[b*32:b*32+32]]
        outs={}
        for k in ('DP' if b%2==0 else 'PD'):
            stat=mode(k,True)
            i=stat['gpu']
            start=nv.energy_mj(i);ts=time.perf_counter()
            y=run(inputs)
            elapsed=time.perf_counter()-ts
            energy=nv.energy_mj(i)-start
            ops=mode(k)['previous']
            mac=sum(a*n*d*num for key,num in ops.items() for a,n,d in [ast.literal_eval(key[6:])])
            assert len(y)==32 and all(len(z)==64 for z in y)
            outs[k]=y
            log(batch=b,mode=k,sec=elapsed,mJ=energy,mac=mac,ops=ops,gpu=i,passed=[verify(z,32*b+j) for j,z in enumerate(y)],digest=hashlib.sha256(json.dumps(y).encode()).hexdigest())
        log(batch=b,mode='check',same=sum(a==b for a,b in zip(outs['P'],outs['D'])))
if __name__=='__main__':main()
