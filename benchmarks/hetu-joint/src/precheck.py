import sys,os,torch,time,json
from pathlib import Path
import nvenergy as nv
from transformers import AutoTokenizer,AutoModelForCausalLM
import task
@torch.inference_mode()
def main():
    nv.init();i=nv.physical_index(0);print("device",i,nv.snapshot(i),torch.__version__,torch.version.cuda)
    for m in sys.argv[1:]:
        repo='models/'+m
        tok=AutoTokenizer.from_pretrained(repo,local_files_only=True)
        print(m,task.opts(tok),max(len(tok.encode(json.loads(x)['text'],add_special_tokens=False)) for x in (task.F/'prompts.jsonl').read_text().splitlines()))
        inputs,correct,names=task.make(tok,8,512)
        ids=torch.tensor(inputs,dtype=torch.long,device='cuda')
        model=AutoModelForCausalLM.from_pretrained(repo,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
        def f():return model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,-1,:]
        out=f()
        pred=['ABCD'[s] for s in out[:,task.opts(tok)].argmax(-1).tolist()]
        assert torch.isfinite(out).all()
        for t in range(2):f()
        torch.cuda.synchronize()
        e=nv.energy_mj(i);a=time.perf_counter()
        for _ in range(12):q=f()
        torch.cuda.synchronize()
        print(m,'prefill',q.shape,'seconds',time.perf_counter()-a,'J',(nv.energy_mj(i)-e)/1000,'output',pred,'gold',correct,torch.equal(out,q),nv.snapshot(i))
        del model,q,out;torch.cuda.empty_cache()
if __name__=='__main__':main()
