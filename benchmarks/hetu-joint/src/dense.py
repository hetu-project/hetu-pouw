"""Fused projections in the original HF Qwen2/3 architecture. No change to Pearl operators."""
import os,csv,json,time,math,hashlib,torch
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch import nn
import ops,task
class Part(nn.Module):
    def __init__(self,op,idx):
        super().__init__();self.op=op;self.idx=idx
    def forward(self,x):
        return self.op.take(self.idx,x)
class Fused:
    def __init__(self,router,layer,name,parts):
        self.r=router;self.l=layer;self.name=name
        self.dims=[x.weight.shape[0] for x in parts]
        self.k=parts[0].weight.shape[1];self.n=sum(self.dims)
        self.orig=torch.cat([x.weight.detach() for x in parts]).contiguous()
        self.bias=torch.cat([x.bias.detach() for x in parts]) if parts[0].bias is not None else None
        self.weight,self.scale=ops.q7(self.orig)
        assert self.n%256==0 and self.k%128==0 and self.weight.is_contiguous()
        self.pending=None
        router.items.append(self)
    def take(self,idx,x):
        if idx==0:
            assert self.pending is None
            val=self.linear(x)
            if len(self.dims)==1:return val
            self.pending=val.split(self.dims,dim=-1);self.input_addr=x.data_ptr()
        assert self.pending is not None and x.data_ptr()==self.input_addr
        v=self.pending[idx]
        if idx==len(self.dims)-1:self.pending=None
        return v
    def linear(self,x):
        a=x.reshape(-1,self.k)
        if self.r.mode=='F':return torch.nn.functional.linear(x,self.orig,self.bias)
        aq,sa=ops.q7(a)
        m=aq.shape[0]
        activate=self.active and ops.config.should_use_noisy_gemm(m,self.n,self.k)
        out=ops.mat(activate,aq,self.weight,sa,self.scale)
        if activate:
            assert m%128==0
            self.r.macs+=m*self.n*self.k;self.r.hits+=1
        if self.bias is not None:out=out+self.bias
        return out.reshape(*x.shape[:-1],self.n)

class Model:
    def __init__(self,alias):
        repo="models/"+alias
        self.tok=AutoTokenizer.from_pretrained(repo,local_files_only=True)
        self.labels=task.opts(self.tok)
        self.net=AutoModelForCausalLM.from_pretrained(repo,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
        self.items=[];self.mode='F';self.alias=alias;self.depth=len(self.net.model.layers)
        assert self.depth=={'q':36,'d':28}[alias]
    def patch(self):
        for i,block in enumerate(self.net.model.layers):
            for parent,key,names in ((block.self_attn,'q',['q_proj','k_proj','v_proj']),(block.self_attn,'o',['o_proj']),(block.mlp,'g',['gate_proj','up_proj']),(block.mlp,'d',['down_proj'])):
                f=Fused(self,i,key,[getattr(parent,name) for name in names])
                for j,name in enumerate(names):setattr(parent,name,Part(f,j))
        assert len(self.items)==4*self.depth
        self.configure('D')
    def configure(self,mode):
        self.mode=mode
        for op in self.items:
            # Work allocation is the sole difference between P and H. D gets identical fusion.
            op.active=(mode=='P' or (mode=='UP' and op.name in 'qog')
                       or (mode=='H' and op.name=='g' and op.l<{'q':13,'d':8}[self.alias])
                       or (mode=='FF' and op.name in 'gd') or (mode=='QO' and op.name in 'qo')
                       or (mode=='DN' and op.name=='d') or (mode=='G' and op.name=='g')
                       or (mode.startswith('G') and mode[1:].isdigit() and op.name=='g' and op.l<int(mode[1:]))
                       or (mode=='QD' and op.name in 'qd'))
    def inputs(self,batch,length,s):
        ids,gold,names=task.make(self.tok,batch,length,s)
        return torch.tensor(ids,device='cuda'),gold,names
    def step(self,ids,steps=1):
        self.macs=self.hits=0
        cache=None
        logits=[]
        for i in range(steps):
            a=self.net(input_ids=ids,logits_to_keep=1,past_key_values=cache,use_cache=steps>1)
            cache=a.past_key_values if steps>1 else None
            z=a.logits[:,-1,:]
            logits.append(z)
            if i+1<steps:ids=z.argmax(-1,keepdim=True)
        return torch.stack(logits,1) if steps>1 else logits[0].unsqueeze(1)
    def stats(self,z,d,gold):
        assert torch.isfinite(z).all()
        zz=z.contiguous()
        top=zz.argmax(-1)
        choices=zz[:,0,self.labels].argmax(-1).tolist()
        score=sum('ABCD'[i]==lab for i,lab in zip(choices,gold))
        return dict(digest=hashlib.sha256(zz.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
            correct=score,choices=''.join('ABCD'[i] for i in choices),answers=''.join(gold),
            maxdiff=(z.float()-d.float()).abs().max().item(),changed=int((z!=d).sum()),topdiff=int((top!=d.argmax(-1)).sum()),
            top=top.tolist(),logits=z.numel())
    def count(self,batch,length):
        units=batch*length
        p=sum(i.n*i.k*units for i in self.items if i.active and ops.config.should_use_noisy_gemm(units,i.n,i.k))
        return p
    def info(self):
        return [{'key':o.name,'n':o.n,'k':o.k,'bias':o.bias is not None} for o in self.items[:4]]

@torch.inference_mode()
def smoke():
    torch.manual_seed(7);ops.start()
    try:
        for alias in ('q','d'):
            model=Model(alias);ids,gold,names=model.inputs(8,512,0)
            orig=model.step(ids)
            model.patch();print('layout',alias,model.info())
            model.configure('F');f=model.step(ids)
            print('BF16',alias,model.stats(f,orig,gold))
            model.configure('D');d=model.step(ids);print("D-vs-original",model.stats(d,orig,gold))
            for k in ('D','P','G','G1','FF','QO','DN'):
                model.configure(k)
                z=model.step(ids)
                assert model.macs==model.count(*ids.shape)
                print(alias,k,model.hits,model.macs,model.stats(z,d,gold))
            import gc
            del model;gc.collect();torch.cuda.empty_cache()
    finally:ops.finish()
if __name__=='__main__':smoke()
