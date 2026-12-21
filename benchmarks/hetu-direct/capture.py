import json,torch as t,engine as e
from pathlib import Path
from safetensors import safe_open
with safe_open('shard.safetensors',framework='pt',device=0) as f:
    embed=f.get_tensor('model.embed_tokens.weight')
    norm=f.get_tensor('model.layers.0.input_layernorm.weight')
    weights=[e.quant(f.get_tensor(f'model.layers.0.self_attn.{s}_proj.weight')) for s in 'kv']
channels=[(0,0),(0,64),(1,0)]
positions=[2,999]
def words(x): return x.view(t.int32).flatten().tolist()
w=[weights[a][0][b].view(t.uint8).tolist() for a,b in channels]
sw=[words(weights[a][1][b])[0] for a,b in channels]
cases=[]
phase=t.arange(2000,device="cuda",dtype=t.float32)[:,None,None]
cs=(phase.cos(),phase.sin())
coeff=[[int(z[i,0,0].view(t.int32)) for z in cs] for i in positions]
for ids in json.loads(Path('inputs.json').read_text()):
    x,s=e.quant(e.rms(embed[t.tensor(ids,device='cuda')],norm))
    k,v=[e.mm((x,s),z) for z in weights]
    y=[[int((k,v)[a][i,b].view(t.uint16)) for a,b in channels] for i in positions]
    rotated=e.rotate(k.view(4,2000,8,128),cs)
    r=rotated[0,positions,0][:,[0,64]].contiguous().view(t.uint16).tolist()
    cases.append(dict(R=r,X=x.view(t.uint8)[positions].tolist(),SX=words(s[positions]),Y=y))
Path('data.json').write_text(json.dumps(dict(CS=coeff,W=w,SW=sw,Cases=cases)))
print(t.cuda.get_device_name(),t.__version__,len(cases))
