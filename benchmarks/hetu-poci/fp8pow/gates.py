"""Pearl fp8-scheme 门槛 1、2 在真实 Llama 8B 数据上的通过率 (H100: delta=1)。门槛 3、4 需逐位重放, 此处未算。"""
import torch as t,json,sys
from safetensors import safe_open
from pathlib import Path
D='/workspace/hetu-poci/step4/data/';t.set_grad_enabled(False);w=[28672//1]
off=[0,4096,8192,22528,36864]
W={}
for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            if '.mlp.' in k or 'post_attention_layernorm' in k:W[k]=f.get_tensor(k)
def rows(x):x=x.float();l2=x.pow(2).mean(1).sqrt();return (x.abs()>=8*l2[:,None]).sum(1),448*l2/(x.abs().amax(1)+32**.5*l2),x.shape[1]
def tiles(d,k,n):return d.view(-1,n).sum(1)<=k*n/64
r={}
f=open(D+'trace.bin','rb');sz=512*55296*2
for l in range(32):
    f.seek(l*sz);b=t.frombuffer(bytearray(f.read(sz)),dtype=t.bfloat16).view(512,-1).cuda();n=f'model.layers.{l}.'
    x=t.nn.functional.rms_norm(b[:,4096:8192].contiguous(),(4096,),W[n+'post_attention_layernorm.weight'].cuda(),eps=1e-5);p=t.nn.functional.silu(b[:,8192:22528])*b[:,22528:36864]
    for nm,a,wt in (('gate_up',x,t.cat((W[n+'mlp.gate_proj.weight'],W[n+'mlp.up_proj.weight']))),('down',p,W[n+'mlp.down_proj.weight'])):
        d,s,k=rows(a);A1=tiles(d,k,4);A2=(s.view(-1,4)>=4).all(1);d,s,k=rows(wt.cuda());B1=tiles(d,k,64);B2=(s.view(-1,64)>=8).all(1)
        r.setdefault(nm,[]).append([float(z.double().mean()) for z in (A1,A2,B1,B2,A1&A2,B1&B2)])
o={k:dict(zip(('A活性','A噪声下限','B活性','B噪声下限','A合计','B合计'),t.tensor(v).mean(0).tolist()),整体=float(t.tensor([a[4]*a[5] for a in v]).mean())) for k,v in r.items()}
json.dump(o,open('gates.json','w'),ensure_ascii=False,indent=1);print(json.dumps(o,ensure_ascii=False))
