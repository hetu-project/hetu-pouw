"""真实中奖凭证 + 重抽攻击 (B 路线, Pearl 官方内核与官方 verify_plain_proof)。记录 = step5/data7 (第 0 条, 512 token)。
1 诚实: 16 条推理中第 L 层的矩阵, 换区块头直到中奖且落在第 0 条
2 换头重抽 / 微调重抽: 只有 1 次推理, 数一数能抽多少次、每次多久
3 拼接: 随机矩阵中奖
用法: win.py 输出目录"""
import sys,os,json,time,inspect,dataclasses,statistics as st
OUT=os.path.abspath(sys.argv[1]);REC=os.path.abspath(sys.argv[2]);os.makedirs(OUT,exist_ok=True);os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,numpy as np,ops,task,engine as E,pearl_mining as pm
from vllm_miner import gemm_operators as go,mining_state as ms
from pearl_gemm import get_host_signal_header,extract_indices,HostSignalStatus
from pearl_gateway.comm.dataclasses import OpenedBlockInfo,CommitmentHash
from miner_base.block_submission import create_proof
from miner_base.commitment_hash import CommitmentHasher
from miner_base.gpu_matmul_config import GPUMatmulConfigFactory
from blake3 import blake3
from tokenizers import Tokenizer
from safetensors import safe_open
from pathlib import Path
t.set_grad_enabled(False);E.B=16;E.P=512;E.C=640;E.DMA=lambda:None;L=5;N=512
M=E.Model(0);H=E.H;ops.start();tok=Tokenizer.from_file('weights/tokenizer.json')
class Tok:
    def encode(self,s,add_special_tokens=False):return tok.encode(s,add_special_tokens=False).ids
ids=t.tensor(task.make(Tok(),128,512,0)[0],device='cuda')[64:80];w7={}
for p in Path('weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            q=k.split('.')
            if '.mlp.' in k and q[4][0] in 'gu':a,b=ops.q7(f.get_tensor(k).cuda());w7[int(q[2]),q[4][0]]=(a,b)
# --- 内核: R37 精确恢复 + 每次抽奖后读中奖信号
raw=go.noisy_gemm
def exact(**kw):
    m,n=len(kw['A']),len(kw['B'])
    kw.update(AxEBL_int32=t.zeros(m,128,dtype=t.int32,device='cuda'),EARxBpEB_int32=t.zeros(n,128,dtype=t.int32,device='cuda'),pipeline_stages=6,swizzle_n_maj=False,swizzle=8);return raw(**kw)
go.noisy_gemm=exact;src=inspect.getsource(go.pearl_gemm_noisy);old='        get_pinned_pool().release(host_signal_header_pinned)\n';assert src.count(old)==1
hit=[]
def hook(buf,ka,kb):
    t.cuda.synchronize();h=get_host_signal_header(buf);hit.clear()
    if h.status==HostSignalStatus.kSignalTriggered:i=extract_indices(h);hit.append((i.A_row_indices,i.B_column_indices,ka.cpu().numpy().tobytes(),kb.cpu().numpy().tobytes()))
hashes={}
def cached(B,key,h,s,kb):
    k=(B.data_ptr(),kb)
    if k not in hashes:hashes.clear();go.tensor_hash(B.to(t.uint8),key,h,s);hashes[k]=h.clone()
    return hashes[k]
ob='''    tensor_hash(
        B.to(torch.uint8),
        key_tensor,
        B_tensor_hash,
        tensor_hash_scratchpad,
    )
''';assert src.count(ob)==1
ns=dict(go.__dict__,hook=hook,cached=cached);exec(src.replace(old,'        hook(host_signal_header_pinned,commitment_hash_A_tensor,commitment_hash_B_tensor)\n'+old).replace(ob,'    B_tensor_hash = cached(B,key_tensor,B_tensor_hash,tensor_hash_scratchpad,bytes(hash_key))\n'),ns)
draw=lambda a,sa,k=(L,'g'):ns['pearl_gemm_noisy'](a,w7[k][0],sa,w7[k][1],t.bfloat16,submit_block=False)
cfg=GPUMatmulConfigFactory.create(k=H,noise_rank=128).mining_config
factor=pm.penalized_target_bound(1<<180,cfg)>>180
tiles=8192*14336//128;TR=(1<<256)//(tiles*12*factor)      # 每次矩阵乘法中奖率约 1/12
e=(TR.bit_length()+7)//8;mant=TR>>(8*(e-3))
if mant&0x800000:mant>>=8;e+=1
nbits=e<<24|mant;TR=mant<<(8*(e-3))
mgr=ms.get_async_manager();job=mgr._mining_job
def head(ts):return pm.IncompleteBlockHeader(version=1,prev_block=bytes(range(32)),merkle_root=b'\x22'*32,timestamp=ts,nbits=nbits)
def setjob(ts):h=head(ts);mgr._mining_job=dataclasses.replace(job,incomplete_header_bytes=bytes(h.to_bytes()),target=TR);return h
def proof(a,h):
    r,c,ka,kb=hit[0];hb=bytes(h.to_bytes());i=OpenedBlockInfo(A_row_indices=r,B_column_indices=c,A=a.cpu(),B_t=w7[L,'g'][0].cpu(),commitment_hash=CommitmentHash(noise_seed_A=ka,noise_seed_B=kb),noise_rank=128)
    p=create_proof(i,hb);return p,pm.verify_plain_proof_v2(h,p,None),CommitmentHasher.get_key(hb,cfg)
def save(name,a,h):
    p,ok,key=proof(a,h);b=w7[L,'g'][0].cpu().numpy().tobytes();c=time.perf_counter();reg=blake3(b,key=key,max_threads=blake3.AUTO).digest();ms_b=(time.perf_counter()-c)*1e3
    a.cpu().numpy().tofile(f'{OUT}/{name}.A')
    d=dict(layer=L,kind='gate',header=bytes(h.to_bytes()).hex(),key=key.hex(),hash_a=blake3(a.cpu().numpy().tobytes(),key=key).hexdigest(),hash_a_ticket=bytes(p.a.root).hex(),hash_b_ticket=bytes(p.bt.root).hex(),hash_b_registered=reg.hex(),hash_b_ms=ms_b,rows=hit[0][0],cols=hit[0][1][:4],m=len(a),pearl_verify=ok)
    json.dump(d,open(f'{OUT}/{name}.json','w'),indent=1);return d
res=dict(nbits=hex(nbits),win_rate_target=1/12)
# --- 一次真实推理 (只到第 L 层取数, 整批耗时另测)
def layer(x,l,o=None):
    nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];B=len(x);cs=(M.cs[0][:N],M.cs[1][:N]);z=E.quant(E.rms(x,nw));mm=E.mm
    o=mm(E.quant(E.attn(E.rotate(mm(z,qw).view(B,N,32,128),cs),E.rotate(mm(z,kw).view(B,N,8,128),cs),mm(z,vw).view(B,N,8,128)).reshape(-1,H)),ow).view(B,N,H) if o is None else o
    return o,*mlp(x+o,l)
def mlp(mid,l):
    a,s=ops.q7(E.rms(mid,M.blocks[l][5]).reshape(-1,H));g,u=[ops.ordinary(a,w7[l,k][0],s,w7[l,k][1],t.bfloat16) for k in 'gu']
    d=E.mm(E.quant(E.nn.functional.silu(g)*u),M.blocks[l][8]).view(mid.shape);return mid,a,s,g,u,d,mid+d
def infer():
    x=M.embed[ids]
    for l in range(32):x=layer(x,l)[-1]
    t.cuda.synchronize()
infer();c=time.perf_counter();[infer() for _ in range(3)];res['inference_ms']=(time.perf_counter()-c)/3*1e3
x=M.embed[ids]
for l in range(L):x=layer(x,l)[-1]
o,mid,A,S,*_=layer(x,L)
z=np.fromfile(REC+'/z7.bin','u1',count=N*(H+4),offset=L*N*(H+4)).reshape(N,-1)[:,:H];res['record_matches_batch']=bool((z.view('i1')==A[:N].cpu().numpy()).all())
# --- 1/2a 换头重抽
def hunt(next_a,ts0,fixed,want,limit):
    tm=[];wins=0
    for i in range(limit):
        h=setjob(ts0 if fixed else ts0+i);a,s,extra=next_a(i);c=time.perf_counter();draw(a,s);tm.append((time.perf_counter()-c)*1e3)
        if hit:
            wins+=1
            if want(hit[0][0]):return dict(draws=i+1,wins=wins,ms_per_draw=st.median(tm)),a,h,extra
    return dict(draws=limit,wins=wins,ms_per_draw=st.median(tm)),None,None,None
inrec=lambda r:max(r)<N
r,a,h,_=hunt(lambda i:(A,S,None),1000,False,inrec,1500);res['redraw_by_header']=r|save('honest',a,h)
# --- 2b 区块头不变, 只在误差范围内改第 0 条第 T0 个 token 的 O 投影的 1 个数 (最末位 1 步)
T0=37;u16=lambda v:v.contiguous().view(t.uint16).cpu().numpy()
def tweaks():
    code=o[0,T0].view(t.int16).clone();base=A[T0].clone()
    for step in (1,-1,2,-2,3,-3):                        # 每次一批: 对角地改 4096 个位置, 挑出确实改变 7 位码的
        c=code.repeat(H,1);c.diagonal().add_(step);oo=c.view(t.bfloat16);m2=x[0,T0]+oo;a2,s2=ops.q7(E.rms(m2,M.blocks[L][5]))
        for j in ((a2!=base).any(1)&(oo.diagonal()!=0)).nonzero()[:,0].tolist():yield j,step,oo[j].clone(),a2[j].clone(),s2[j].clone()
tw=list(tweaks());res['usable_tweaks_one_row']=len(tw)
def nxt(i):
    j,step,oo,a2,s2=tw[i];a=A.clone();s=S.clone();a[T0]=a2;s[T0]=s2;return a,s,(j,step,oo)
r,a,h,ex=hunt(nxt,5,True,lambda q:inrec(q) and T0 not in q,len(tw));res['redraw_by_tweak']=r
if a is not None:
    j,step,oo=ex;res['redraw_by_tweak']|=save('tweak',a,h)|dict(token=T0,channel=j,ulp=step)
    m2,a2,s2,g,u,d,out=mlp((x[0,T0]+oo)[None],L)          # 改过的那一行后续照算
    np.concatenate([u16(v.reshape(-1)) for v in (out,m2,g,u,d,oo)]).tofile(OUT+'/tweak.row');np.concatenate([a2[0].cpu().numpy().view('u1'),s2.float().cpu().numpy().view('u1').ravel()]).tofile(OUT+'/tweak.z7')
# --- 3 随机矩阵中奖
R=t.randint(-63,64,(8192,H),device='cuda',dtype=t.int8);r,a,h,_=hunt(lambda i:(R,S,None),9000,False,inrec,1500);res['random_matrix']=r|save('random',a,h)
ops.finish();json.dump(res,open(OUT+'/win.json','w'),indent=1,default=str);print(json.dumps(res,indent=1,default=str))
