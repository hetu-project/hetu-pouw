"""导出 A 路线 (Pearl FP8 内核带噪挖矿 Gate/Up/Down) 的一条真实记录, 以及 BF16 原始权重。用法: gen_a.py 输出目录"""
import sys,json,time,pp,math,torch as t,numpy as np
from safetensors import safe_open
from pathlib import Path
OUT=sys.argv[1];t.set_grad_enabled(False);fp8,bf=t.float8_e4m3fn,t.bfloat16;H,L,B,N=4096,32,32,512;F=t.float64
W={}
for p in sorted(Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors')):
    with safe_open(p,framework='pt',device='cuda') as f:
        for k in f.keys():W[k]=f.get_tensor(k)
def q(x):
    u=x.reshape(-1,x.size(-1));s=u.abs().amax(1,keepdim=True).float().clamp_min(1e-12)/448;return (u.float()/s).clamp(-448,448).to(fp8),s
def mm(a,w):return t._scaled_mm(a[0],w[0].T,scale_a=a[1],scale_b=w[1].T,out_dtype=bf,use_fast_accum=False)
nm=lambda l,n:W[f'model.layers.{l}.{n}.weight']
att=[[q(nm(l,'self_attn.%s_proj'%c)) for c in 'qkvo'] for l in range(L)];mlp=[[q(nm(l,'mlp.%s_proj'%c)) for c in ('gate','up','down')] for l in range(L)]
KR=256;GU=[(t.cat((a[0],b[0])),t.cat((a[1],b[1]))) for a,b,_ in mlp]
norm=[(nm(l,'input_layernorm'),nm(l,'post_attention_layernorm')) for l in range(L)];emb,last,head=W['model.embed_tokens.weight'],W['model.norm.weight'],W['lm_head.weight']
MI=pp.Mine()
def build(h):
    t0=time.time();c=[(pp.ctx_of(t.cat((nm(l,'mlp.gate_proj'),nm(l,'mlp.up_proj'))),h),pp.ctx_of(nm(l,'mlp.down_proj'),h)) for l in range(L)];t.cuda.synchronize();b=time.time()-t0
    return [tuple(MI.pipe(x,B*N) for x in y) for y in c],b
P0,b0=build(pp.header());
inv=1/(500000.**(t.arange(0,128,2).float()/128));bl=((8192*inv/(2*math.pi)-1)/3).clamp(0,1);ph=(t.arange(N)[:,None]*inv*(bl+(1-bl)/8)).cuda()[:,None];C,S=ph.cos(),ph.sin()
def rot(x):a,b=x.float().chunk(2,-1);return t.cat((a*C-b*S,b*C+a*S),-1).to(bf)
rms=lambda x,w:t.nn.functional.rms_norm(x,(H,),w,eps=1e-5)
ATT={};SEQ=0
def fwd(ids,P=None,tap=None,full=None):
    x=emb[ids]
    for l in range(L):
        z=q(rms(x,norm[l][0]));Q,K,V,O=att[l]
        qq,kk,vv=mm(z,Q),mm(z,K),mm(z,V);qr,kr=rot(qq.view(B,N,32,128)),rot(kk.view(B,N,8,128));y=t.ops.aten._flash_attention_forward(qr,kr,vv.view(B,N,8,128),None,None,N,N,0.,True,False)[0].reshape(-1,H);o=mm(q(y),O);ATT[l]=[v.reshape(B,N,-1)[SEQ] for v in (o,y,qq,kk,vv,qr,kr)];x=x+o.view(B,N,H);z=rms(x,norm[l][1]).view(-1,H).contiguous()
        if P is None:a=q(z);p=t.nn.functional.silu(mm(a,mlp[l][0]))*mm(a,mlp[l][1]);d=mm(q(p),mlp[l][2])
        else:
            c=pp.guarded(P[l][0],z,lambda r:mm(q(r),GU[l]),KR);p=(t.nn.functional.silu(c[:,:14336])*c[:,14336:]).contiguous()
            if tap:tap(l,'gu',z,c)
            d=pp.guarded(P[l][1],p,lambda r:mm(q(r),mlp[l][2]),KR)
            if tap:tap(l,'d',p,d)
        x0=x;x=x+d.view(B,N,H)
        if full:full(l,x,x0,c,d)
    return rms(x,last)
import os
SRC='/workspace/hetu-poci/step5/data7';A4='/workspace/hetu-poci/step4/data';os.makedirs(OUT,exist_ok=True)
u16=lambda v:v.contiguous().view(t.uint16).cpu().numpy()
for l in range(L):
    for k in 'qkvo':
        for p in 'sw':
            f=f'{p}{l}.{k}'
            if not os.path.lexists(f'{OUT}/{f}'):os.symlink(f'{A4}/{f}',f'{OUT}/{f}')
    for j in '12':
        if not os.path.lexists(f'{OUT}/w{l}.n{j}'):os.symlink(f'{A4}/w{l}.n{j}',f'{OUT}/w{l}.n{j}')
    for k,n in zip('GUD',('gate','up','down')):u16(nm(l,f'mlp.{n}_proj')).tofile(f'{OUT}/w{l}.{k}')
for f in ('silu.bin','rope.bin'):
    if not os.path.lexists(f'{OUT}/{f}'):os.symlink(os.path.realpath(f'{SRC}/{f}'),f'{OUT}/{f}')
raw=t.from_numpy(np.load('ids.npy').astype(np.int64)).cuda();ids=raw[:32];TR=open(OUT+'/trace.bin','wb');RT=open(OUT+'/rot.bin','wb')
def full(l,x,mid,c,d):
    s=slice(SEQ*N,SEQ*N+N);o,y,a,b,v,qr,kr=ATT[l];c=c[s]
    np.concatenate([u16(i) for i in (x[SEQ],mid[SEQ],c[:,:14336],c[:,14336:],d.reshape(-1,H)[s],o,y,a,b,v)],1).tofile(TR);np.concatenate([u16(qr),u16(kr)],1).tofile(RT)
h=fwd(ids,P0,None,full);assert bool(h.isfinite().all());TR.close();RT.close();u16(emb[ids[SEQ]]).tofile(OUT+'/embed.bin')
print('ok spikes',t.stack(pp.over).max().item(),os.path.getsize(OUT+'/trace.bin'))
