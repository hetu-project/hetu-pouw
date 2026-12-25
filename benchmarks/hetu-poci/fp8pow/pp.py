"""把 Pearl fp8-scheme (e228bcd) 的四步 H100 挖矿流水线接到我们的 Llama 8B 上。
Gate||Up 拼成一个 B (n=28672) 一次挖; Down 单独挖。大缓冲区在各层间共享。
pearl_mining 仅用于区块头序列化, 此处用等价的 76 字节打包代替 (不涉及证书验证)。"""
import sys,types,struct,dataclasses
R='/workspace/hetu-poci/fp8/pearl/miner'
sys.path[:0]=[R+'/pearl-gemm',R+'/pearl-gemm/src',R+'/miner-base/src']
class Header:
    def __init__(s,version,prev_block,merkle_root,timestamp,nbits):s.v=(version,prev_block,merkle_root,timestamp,nbits);s.nbits=nbits
    def to_bytes(s):v=s.v;return struct.pack('<I',v[0])+v[1]+v[2]+struct.pack('<II',v[3],v[4])
m=types.ModuleType('pearl_mining');m.IncompleteBlockHeader=Header;sys.modules['pearl_mining']=m
import torch as t
from miner_base.protocol import Device
from tests.helpers.preprocess import preprocess,default_config
from tests.helpers.pipeline import MinerPipeline
from pearl_gemm import HitSignal,HitSignalConfig
from pearl_gemm.autotune import get_tuned
HARD=0x1700ffff                                                  # 难度很高: 计时与重跑时不中奖
def header(ts=1_700_000_000,nbits=HARD):return Header(1,b'\x11'*32,b'\x22'*32,ts,nbits)
BIG=('codes','scales','roots','stats','a_prime','af2_partials','counters','c','a_peel','e1','alpha_a','beta_a','a_keys','root_codes','root_scales','hit_signal')
TC=64                                                            # H100 抽奖块 4x64
def ctx_of(B,hdr=None):return preprocess(B,hdr or header(),default_config(B.shape[1],device=Device.HOPPER,tile_cols=TC))
class Mine:
    """同形状矩阵共享工作区; pipe(ctx, 行数)"""
    def __init__(s):s.shared={}
    def pipe(s,ctx,m):
        g=dict(get_tuned('mixed_gemm',m=m,n=ctx.n,k=ctx.k),ltile_cols=TC);p=MinerPipeline(ctx,m,gemm_tune=g);key=(ctx.n,ctx.k,m)
        if key in s.shared:
            for a in BIG:setattr(p,a,s.shared[key][a])
        else:s.shared[key]={a:getattr(p,a) for a in BIG}
        return p

LIMIT=104.                                                       # 峰值/均方根 > ~106 时 alpha*rms<4, 加噪结果为 NaN
over=[]                                                          # 每次调用的尖峰行数 (GPU 张量, 事后检查是否超过 K)
def guarded(pipe,x,nat,K,n=None):
    """挖矿流水线 + 尖峰行兜底: 最尖的 K 行 (静态形状, 无同步) 用原生 FP8 重算, 仅替换超限行"""
    c=pipe.run(x).c;r=x.abs().amax(1).float()/x.float().pow(2).mean(1).sqrt().clamp_min(1e-30);v,i=r.topk(min(K,len(x)));bad=v>LIMIT
    over.append((r>LIMIT).sum());c[i]=t.where(bad[:,None],nat(x[i]),c[i]);return c
