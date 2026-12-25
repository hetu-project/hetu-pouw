"""导出一条真实生成记录 (448 词输入 + 逐字贪心生成 64 词, B 路线: Gate/Up 7 位 + Down FP8), 并标定输出端与逐字生成时的注意力误差。
输出与 step5 数据同格式 (trace/rot/z7/embed), 另加 ids.bin[513] u32, logits.bin[(447..511)][128256] BF16, emb.w/head.w/norm.w。用法: gen.py step5/data7 输出目录 题库.json"""
import sys,os,json,math
SRC,OUT=[os.path.abspath(p) for p in sys.argv[1:3]];QA=json.load(open(sys.argv[3]));os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,numpy as np,ops,engine as E
from tokenizers import Tokenizer
from safetensors import safe_open
from pathlib import Path
t.set_grad_enabled(False);E.B=4;E.P=512;E.C=640;E.DMA=lambda:None
M=E.Model(0);H=E.H;N,P,B=512,448,4;F=t.float64
os.makedirs(OUT,exist_ok=True)
for f in os.listdir(SRC):
    if f not in('trace.bin','rot.bin','z7.bin','embed.bin') and not os.path.exists(f'{OUT}/{f}'):os.symlink(os.path.realpath(f'{SRC}/{f}'),f'{OUT}/{f}')
for p in Path('weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            q=k.split('.')
            if '.mlp.' in k and q[4][0] in 'gu':a,b=ops.q7(f.get_tensor(k).cuda());i={'g':6,'u':7}[q[4][0]];M.blocks[int(q[2])]=[(a,b.view(-1,1)) if j==i else v for j,v in enumerate(M.blocks[int(q[2])])]
tok=Tokenizer.from_file('weights/tokenizer.json');enc=lambda s:tok.encode(s,add_special_tokens=False).ids
import hashlib
def prefix(beacon,miner,slot,k=16):return [1000+int.from_bytes(hashlib.sha256(f'hetu/prefix/{beacon}/{miner}/{slot}/{j}'.encode()).digest()[:8],'little')%99000 for j in range(k)]
head=enc('<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n');tail=enc('\n\nSolve the last problem step by step.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
ids=[]
for b in range(B):
    c=enc('\n\n'.join(r['question'] for r in QA[40*b:40*b+30]))[:P-len(head)-len(tail)-(16 if os.environ.get('PREFIX') else 0)];ids.append((head[:1]+prefix('beacon-100','miner-A',b)+head[1:]+c+tail) if os.environ.get('PREFIX') else head+c+tail)
ids=t.tensor(ids,device='cuda');assert ids.shape==(B,P)
raw=lambda x:x.contiguous().view(t.uint8 if x.dtype in (t.float8_e4m3fn,t.int8) else t.uint16).cpu().numpy()
KV=t.empty((32,2,B,N,8,128),dtype=t.bfloat16,device='cuda');rows=[[] for _ in range(32)];rots=[[] for _ in range(32)];zs=[[] for _ in range(32)];qy=[[] for _ in range(32)]
def imm(a,b):                                          # 精确整数乘法; 不足 32 行时补零行 (torch 限制), 不影响结果
    n=len(a);return t._int_mm(a if n>=32 else t.cat((a,a.new_zeros(32-n,a.shape[1]))),b)[:n]
def step(x,s):
    n=x.shape[1];e=s+n;cs=(M.cs[0][s:e],M.cs[1][s:e])
    for l in range(32):
        nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];a=E.quant(E.rms(x,nw));q,k,v=E.mm(a,qw),E.mm(a,kw),E.mm(a,vw)
        qr,kr=E.rotate(q.view(B,n,32,128),cs),E.rotate(k.view(B,n,8,128),cs);KV[l,0,:,s:e]=kr;KV[l,1,:,s:e]=v.view(B,n,8,128)
        y=E.attn(qr,KV[l,0,:,:e],KV[l,1,:,:e]).reshape(-1,H);o=E.mm(E.quant(y),ow);mid=x+o.view(B,n,H)
        z=ops.q7(E.rms(mid,pw).reshape(-1,H));z=(z[0],z[1].view(-1,1));g,u=[(imm(z[0],w[0].T).float()*(z[1]*w[1].view(1,-1))).to(t.bfloat16) for w in (gw,uw)]
        d=E.mm(E.quant(E.nn.functional.silu(g)*u),dw);x=mid+d.view(B,n,H)
        rows[l].append(np.concatenate([raw(i.reshape(B,n,-1)[0]) for i in (x,mid,g,u,d,o,y,q,k,v)],1));rots[l].append(np.concatenate([raw(qr[0].reshape(n,-1)),raw(kr[0].reshape(n,-1))],1))
        zs[l].append(np.concatenate([raw(z[0][:n]),z[1][:n].float().cpu().numpy().view('u1')],1))
        if n==1:qy[l].append((qr[:,0],y.view(B,32,128)))
    return x
res=dict(P=P,out={});lg=[];err=[];g=M.last.to(F);W=M.head.to(F)
def logits(x,tag):                                     # x[n,H]: 设备打分 vs 由残差精确重算 (不经过归一化后的 BF16 舍入)
    c=E.rms(x,M.last)@M.head.T;X=x.to(F);r=(X*g/(X.square().mean(-1,keepdim=True)+1e-5).sqrt())@W.T;C=c.to(F);m=C.amax(-1)
    e=((C-r).abs()-C.abs()/256).clamp_min(0);top=r.gather(-1,c.argmax(-1,keepdim=True))[:,0];q=res['out'].setdefault(tag,dict(rows=0,abs_err=0.,rel_err=0.,min_max_logit=1e9,argmax_gap=0.,ties=0))
    q['rows']+=len(x);q['abs_err']=max(q['abs_err'],float(e.max()));q['rel_err']=max(q['rel_err'],float((e/m[:,None]).max()));q['min_max_logit']=min(q['min_max_logit'],float(m.min()))
    q['argmax_gap']=max(q['argmax_gap'],float((r.amax(-1)-top).max()));q['ties']+=int(((C==m[:,None]).sum(-1)>1).sum());return c
x=step(M.embed[ids],0)
for b in range(B):
    for i in range(0,P,64):logits(x[b,i:i+64],'prefill')
for s in range(P,N+1):
    c=logits(x[:,-1],'decode');lg.append(raw(c[0]));ids=t.cat((ids,c.argmax(-1,keepdim=True)),1)
    if s<N:x=step(M.embed[ids[:,-1:]],s)
r8=[]
for l in range(32):                                    # 逐字生成时的注意力误差, 与 step5 同一公式
    for b in range(B):
        K,V=[KV[l,i,b].transpose(0,1).to(F).repeat_interleave(4,0) for i in (0,1)]
        Q=t.stack([q[b] for q,_ in qy[l]],1).to(F);Y=t.stack([y[b] for _,y in qy[l]],1).to(F)
        s=(Q@K.transpose(1,2)/math.sqrt(128)).masked_fill(t.arange(N,device='cuda')[None,None]>t.arange(P,N,device='cuda')[None,:,None],-math.inf);R=s.softmax(-1)@V
        r8.append((((Y-R).abs()-Y.abs()/256).clamp_min(0)/Y.abs().amax(-1,keepdim=True)).amax(-1).view(8,4,-1).amax(1).flatten())
r8=t.cat(r8);res['attn_decode']=dict(groups=len(r8),max=float(r8.max()),reject=int((r8>1/64).sum()))
with open(OUT+'/trace.bin','wb') as f:[np.concatenate(r).tofile(f) for r in rows]
with open(OUT+'/rot.bin','wb') as f:[np.concatenate(r).tofile(f) for r in rots]
with open(OUT+'/z7.bin','wb') as f:[np.concatenate(r).tofile(f) for r in zs]
raw(M.embed[ids[0,:N]]).tofile(OUT+'/embed.bin');ids[0].cpu().numpy().astype('<u4').tofile(OUT+'/ids.bin');np.concatenate([i.ravel() for i in lg]).tofile(OUT+'/logits.bin')
raw(M.embed).tofile(OUT+'/emb.w');raw(M.head).tofile(OUT+'/head.w');raw(M.last).tofile(OUT+'/norm.w')
res['text']=tok.decode(ids[0,P:].tolist());json.dump(res,open(OUT+'/calib.gen.json','w'),indent=1,ensure_ascii=False);print(json.dumps(res,indent=1,ensure_ascii=False))
