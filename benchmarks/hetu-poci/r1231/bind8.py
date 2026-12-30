"""凭证与推理记录的绑定 (验证者侧, 只用 CPU)。
FP8 凭证本来就公开中奖 4 行的 int8 码和尺度。矿工打开记录里对应的中间值行 (gu: mid; dn: Gate 与 Up), 验证者重算这些码并比对。"""
from v4env import pm
import torch as t,numpy as np
from pathlib import Path
from miner_base.prequant import PrequantMatrix
H,I=4096,14336
SILU=np.fromfile('/workspace/hetu-poci-claude/step4/data7/silu.bin','<u2')   # 登记的 SiLU 表 (65,536 项)
bf=lambda x:t.from_numpy(np.asarray(x).astype(np.int32)).to(t.uint16).view(t.bfloat16)
def W8(ls):                                                       # 登记的归一化权重
    from safetensors import safe_open
    w={}
    for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
        with safe_open(p,framework='pt',device='cpu') as f:
            for l in ls:
                k=f'model.layers.{l}.post_attention_layernorm.weight'
                if k in f.keys():w[l]=f.get_tensor(k)
    return w
def recompute(kind,l,rows,w):
    A=t.nn.functional.rms_norm(bf(rows[0]),(H,),w[l],eps=1e-5) if kind=='gu' else bf(SILU[rows[0]])*bf(rows[1])
    q=PrequantMatrix.encode(A.reshape(-1,A.shape[-1]).contiguous());return q.int_values,q.scales
import hashlib
from miner_base.protocol import Device,HashId,commitment_keys
from miner_base.commitment import commit_planes
LEAF=1024;NQ=8                                                    # 事后随机抽查的行数
class Bad(Exception):pass
def need(c,w):
    if not c:raise Bad(w)
class Weights:                                                    # 登记的权重: 每层两份, 预先转成 int8 码; 每个凭证只需重算一次带钥哈希
    def __init__(s,ls):
        from safetensors import safe_open
        raw={};s.q={}
        for p in Path('/tmp/hetu-segments.TPAZa9Tz/weights').glob('*.safetensors'):
            with safe_open(p,framework='pt',device='cpu') as f:
                for l in ls:
                    for a in('gate','up','down'):
                        k=f'model.layers.{l}.mlp.{a}_proj.weight'
                        if k in f.keys():raw[l,a[0]]=f.get_tensor(k)
        for l in ls:
            for kind,b in(('gu',t.cat((raw[l,'g'],raw[l,'u']))),('dn',raw[l,'d'].contiguous())):q=PrequantMatrix.encode(b);s.q[kind,l]=(q.int_values.contiguous(),q.scales.contiguous())
        s.norm=W8(ls);s.memo={}
    def roots(s,kind,l,kb):
        if (kind,l,kb) not in s.memo:s.memo[kind,l,kb]=[x.digest for x in commit_planes(s.q[kind,l],kb,HashId.BLAKE3_CHUNK_1024).parts]
        return s.memo[kind,l,kb]
def spans(row,nb):return list(range(row*nb//LEAF,((row+1)*nb-1)//LEAF+1))
def cut(leaves,row,nb):
    a=row*nb;i=a//LEAF;b=b''.join(leaves[j] for j in spans(row,nb));return b[a-i*LEAF:a-i*LEAF+nb]
def pick(seed,m,n=NQ):                                            # 区块确定、登记完成之后的链上随机数选行
    o,i=[],0
    while len(o)<n:
        r=int.from_bytes(hashlib.sha256(b'hetu/win/'+seed+i.to_bytes(4,'big')).digest(),'big')%m;i+=1
        if r not in o:o.append(r)
    return o
def commit_a(codes,scales,header,parent):return commit_planes((codes,scales),commitment_keys(header,parent)[0],HashId.BLAKE3_CHUNK_1024)
def open_leaves(cm,rows,k):                                       # 矿工: 随机行的叶子和路径
    o=[]
    for part,nb in zip(cm.parts,(k,k//4)):
        o.append([dict(I=i,Data=bytes(pf.leaf_data[0]),Sib=[bytes(x).hex() for x in pf.siblings]) for i in sorted({i for r in rows for i in spans(r,nb)}) for pf in[part.tree.get_multileaf_proof([i])]])
    return o
def same(kind,l,rows,codes,scales,w):
    c,s=recompute(kind,l,rows,w.norm);dc=(c[0].int()-t.from_numpy(np.frombuffer(codes,'i1').astype(np.int32))).abs();ds=(s[0].view(t.int16).int()-t.from_numpy(np.frombuffer(scales,'<i2').astype(np.int32))).abs()
    if kind=='dn':return int(dc.max())==int(ds.max())==0          # Down: 必须完全相同
    return int(dc.max())<=1 and int(ds.max())<=1 and int((dc>0).sum())<=16 and int((ds>0).sum())<=2
def parse(pf):                                                   # 凭证的公开内容 (官方序列化格式, 定长小端)
    from types import SimpleNamespace as NS
    b=pf.to_bytes();o=[0]
    def u():o[0]+=8;return int.from_bytes(b[o[0]-8:o[0]],'little')
    def raw(n):o[0]+=n;return b[o[0]-n:o[0]]
    def mat():return NS(leaf_data=[raw(u()) for _ in range(u())],leaf_indices=[u() for _ in range(u())],total_leaves=u(),root=raw(32),siblings=[raw(32) for _ in range(u())]),[u() for _ in range(u())]
    job,chain=raw(u()),raw(u());x=[mat() for _ in range(4)];need(raw(1)==b'\0' and o[0]==len(b),'凭证格式不对')
    return NS(parent=job[:108],va=x[0][0],vb=x[1][0],sa=x[2][0],sb=x[3][0],win=x[0][1],rows=[y[1] for y in x])
def check_bind(ck,w,header,pf,claim,seed,seed2,leaves,rows_open,traces):
    """seed: 登记之后的随机数, 选行; seed2: 承诺记录之后的随机数, 选哪一行随机行另外出证。
    claim=(层, gu|dn, 每条序列的行数 P, 这一批各序列的槽位); traces[槽位]=已承诺的记录根; rows_open[行号]=记录行"""
    import base64
    l,kind,P,slots=claim;need(kind in('gu','dn') and 0<=l<32,'位置不对');k,n=(H,2*I) if kind=='gu' else (I,H);q=parse(pf);ka,kb=commitment_keys(header,q.parent);va,sa=q.va,q.sa;m=len(slots)*P;need((pf.a.num_rows,pf.b.num_rows,pf.common.k)==(m,n,k) and pf.moe is None,'抽奖矩阵的大小和登记的批次不符')
    need((va.total_leaves,sa.total_leaves)==((m*k-1)//LEAF+1,(m*k//4-1)//LEAF+1),'抽奖矩阵的大小和登记的批次不符')
    need([q.vb.root,q.sb.root]==w.roots(kind,l,kb),'权重不是登记的那份')
    win=q.win;need(win==q.rows[2],'行号不一致');qs=pick(seed,m);got=[]
    for pub,part,nb,proof in((va,leaves[0],k,'码'),(sa,leaves[1],k//4,'尺度')):
        want=sorted({i for r in qs for i in spans(r,nb)});need([x['I'] for x in part]==want,'没有按随机数打开')
        r=ck(op='leaves',leaves=[dict(x,Data=base64.b64encode(x['Data']).decode()) for x in part],key=ka.hex(),root=bytes(pub.root).hex(),n=pub.total_leaves);need(r.get('ok') is True,proof+'不属于凭证: '+str(r.get('why') or r.get('err')))
        got.append(({i:bytes(d) for i,d in zip(pub.leaf_indices,pub.leaf_data)},{x['I']:x['Data'] for x in part}))
    kinds=[1] if kind=='gu' else [2,3]
    for i,r in enumerate(win+qs):
        j=0 if i<len(win) else 1;o=rows_open.get(r);need(o is not None and o['Tok']==r%P,'缺少第 %d 行'%r)
        v=ck(op='rows',rows=[o],l=l,kinds=kinds,trace=traces[slots[r//P]]);need(v.get('ok') is True,'记录行无效: '+str(v.get('why') or v.get('err')))
        need(same(kind,l,[np.frombuffer(base64.b64decode(o['Data'][str(x)]),'<u2') for x in kinds],cut(got[0][j],r,k),cut(got[1][j],r,k//4),w),('中奖行' if j==0 else '随机行')+'和推理记录不一致')
    z=win+[qs[int.from_bytes(hashlib.sha256(b'hetu/win/zk'+seed2).digest(),'big')%NQ]]   # 中奖 4 行全部出证 (只改这几行最划算), 再加 1 行随机行
    return [(slots[r//P],(l,r%P)) for r in z],(('att','atn') if kind=='gu' else ('gu','att','atn'))
