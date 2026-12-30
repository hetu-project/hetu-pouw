"""FP8 中奖凭证: 用真实推理记录里的矩阵抽奖, 拼成 Pearl v4 凭证, 交给 Pearl 官方验证器 (含全部 4 个门槛), 并数中奖率是否符合公式。
同一矩阵换区块头反复抽只为统计, 不是正常挖矿。用法: fp8win.py 记录目录 输出目录 层,层 每组抽奖次数 每组送官方验证的张数"""
import sys,os,json,time,math
REC,OUT=[os.path.abspath(p) for p in sys.argv[1:3]];LS=[int(x) for x in sys.argv[3].split(',')];ND,NV=int(sys.argv[4]),int(sys.argv[5]);os.makedirs(OUT,exist_ok=True)
from v4env import pm
import torch as t,numpy as np
from miner_base.protocol import Device,commitment_keys,bits_to_target
from miner_base.commitment import commit_planes
from miner_base import block_submission as bs
import tests.helpers.preprocess as pre
from tests.helpers.pipeline import MinerPipeline
from pearl_gemm.autotune import get_tuned
from safetensors import safe_open
from pathlib import Path
t.set_grad_enabled(False);H,I,N,P=4096,14336,2048,1984;W=55296;TC=64
def compact(x):
    e=(x.bit_length()+7)//8;m=x>>(8*(e-3))
    if m&0x800000:m>>=8;e+=1
    return e<<24|m
par=pm.BlockHeader(pm.IncompleteBlockHeader(version=1,prev_block=b'\x11'*32,merkle_root=b'\x33'*32,timestamp=1_699_999_000,nbits=0x207fffff),b'\x44'*32);PB=bytes(par.to_bytes());pre.DEFAULT_PARENT_HEADER=PB
head=lambda ts,nb:pm.IncompleteBlockHeader(version=1,prev_block=bytes(par.block_hash()),merkle_root=b'\x22'*32,timestamp=1_700_000_000+ts,nbits=nb)
w={}
for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            q=k.split('.')
            if len(q)>4 and int(q[2]) in LS and (q[3]=='mlp' or q[3]=='post_attention_layernorm'):w[int(q[2]),q[4][0] if q[3]=='mlp' else 'n']=f.get_tensor(k)
def rec(l,a,n):
    f=np.memmap(REC+'/trace.bin','<u2','r');x=np.stack([f[(l*N+i)*W+a:(l*N+i)*W+a+n] for i in range(P)]);return t.from_numpy(x.astype(np.int32)).to(t.uint16).view(t.bfloat16).cuda().contiguous()
res=[]
for l in LS:
    for kind in (sys.argv[6].split(',') if len(sys.argv)>6 else ('gu','dn')):
        if kind=='gu':A=t.nn.functional.rms_norm(rec(l,H,H),(H,),w[l,'n'].cuda(),eps=1e-5).contiguous();B=t.cat((w[l,'g'],w[l,'u'])).cuda()
        else:A=(t.nn.functional.silu(rec(l,2*H,I))*rec(l,2*H+I,I)).contiguous();B=w[l,'d'].cuda().contiguous()
        n,k=B.shape;tiles=(P//4)*(n//TC);lam=.5;nb=compact(int(lam*2**256/(tiles*4*TC*k)));lam=tiles*bits_to_target(nb)*4*TC*k/2**256
        cfg=pre.default_config(k,device=Device.HOPPER,tile_cols=TC);ctx=pre.preprocess(B,head(0,nb),cfg);pipe=MinerPipeline(ctx,P,gemm_tune=dict(get_tuned('mixed_gemm',m=P,n=n,k=k),ltile_cols=TC))
        bc,bs_=pre._pre_quant_b(B);bc,bs_=bc.cpu(),bs_.cpu();kb=commitment_keys(bytes(head(0,nb).to_bytes()),PB)[1];cb=bs.PrebuiltCommitment(commit_planes((bc,bs_),kb,cfg.b_hash_id),kb)
        hits=ok=0;why={};tm=[];vt=[];first=None
        for i in range(ND):
            h=head(i,nb);ka=commitment_keys(bytes(h.to_bytes()),PB)[0];pipe.key_a.copy_(t.frombuffer(bytearray(ka),dtype=t.uint8));t.cuda.synchronize();c=time.perf_counter();r=pipe.run(A);t.cuda.synchronize();tm.append(time.perf_counter()-c);v=r.winner
            if v is None:continue
            hits+=1
            if len(vt)>=NV:continue
            rows=tuple(range(4*v.tile_row,4*v.tile_row+4));cols=tuple(range(TC*v.tile_column,TC*v.tile_column+TC));c=time.perf_counter()
            pf=bs.create_proof(bs.OpenedBlockInfo(rows,cols,pipe.codes.cpu(),pipe.scales.cpu(),None,None,cfg,b_commitment=cb),h,PB);d=time.perf_counter();g,msg=pm.verify_plain_proof_v4(h,pf,None);vt.append((d-c,time.perf_counter()-d));ok+=g
            if not g:
                why[msg]=why.get(msg,0)+1
                if len(why)==1 and why[msg]<3:print(pm.diagnose_jackpot_policy_v4(h,pf),flush=True)
            elif first is None:first=1;json.dump(dict(layer=l,kind=kind,header=bytes(h.to_bytes()).hex(),parent=PB.hex(),ticket=pf.to_base64(),rows=rows,cols=[cols[0],cols[-1]],m=P,k=k,nbits=nb),open(f'{OUT}/{l}.{kind}.json','w'));pipe.codes.cpu().numpy().tofile(f'{OUT}/{l}.{kind}.codes');pipe.scales.view(t.uint16).cpu().numpy().tofile(f'{OUT}/{l}.{kind}.scales')
        e=ND*(1-math.exp(-lam));q=dict(layer=l,kind=kind,draws=ND,hits=hits,expected=round(e,1),ratio=round(hits/e,4),sigma=round(math.sqrt(e*(1-e/ND))/e,4),official_checked=len(vt),official_ok=ok,rejected=why,draw_ms=round(sorted(tm)[ND//2]*1e3,2),build_ms=round(float(1e3*np.median([x[0] for x in vt])),1),verify_ms=round(float(1e3*np.median([x[1] for x in vt])),1),proof_bytes=len(pf.to_bytes()));res.append(q);print(q,flush=True)
        del ctx,pipe,A,B;t.cuda.empty_cache()
json.dump(res,open(OUT+'/win.json','w'),indent=1)
