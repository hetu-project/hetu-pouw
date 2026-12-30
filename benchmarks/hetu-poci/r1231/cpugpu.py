"""验证者在 CPU 上由记录行重算抽奖矩阵的 int8 码, 与显卡实际提交的码逐个比较。用法: cpugpu.py 记录目录 层,层"""
import sys,json
from v4env import pm
import torch as t,numpy as np
from bind8 import recompute,W8
sys.argv[1:]=sys.argv[1:];REC=sys.argv[1];LS=[int(x) for x in sys.argv[2].split(',')]
from pearl_gemm import pre_quant,pre_quant_output_shapes
N,P,W=2048,1984,55296;H,I=4096,14336;f=np.memmap(REC+'/trace.bin','<u2','r');w=W8(LS);bf=lambda x:t.from_numpy(x.astype(np.int32)).to(t.uint16).view(t.bfloat16)
for l in LS:
    for kind in('gu','dn'):
        x=np.stack([f[(l*N+i)*W:(l*N+i+1)*W] for i in range(P)]);r=[x[:,H:2*H]] if kind=='gu' else [x[:,2*H:2*H+I],x[:,2*H+I:2*H+2*I]]
        A=t.nn.functional.rms_norm(bf(r[0]).cuda(),(H,),w[l].cuda(),eps=1e-5).contiguous() if kind=='gu' else (t.nn.functional.silu(bf(r[0]).cuda())*bf(r[1]).cuda()).contiguous()
        a,b=pre_quant_output_shapes(P,A.shape[1]);c=t.zeros(a,dtype=t.int8,device='cuda');s=t.zeros(b,dtype=t.bfloat16,device='cuda');pre_quant(A,c,s);c2,s2=recompute(kind,l,r,w)
        dc=(c.cpu().int()-c2.int()).abs();ds=(s.cpu().view(t.int16).int()-s2.view(t.int16).int()).abs();print(json.dumps(dict(layer=l,kind=kind,rows=P,rows_differ=int(((dc>0).any(1)|(ds>0).any(1)).sum()),codes_differ=int((dc>0).sum()),max_code_step=int(dc.max()),scales_differ=int((ds>0).sum()),max_scale_ulp=int(ds.max()))),flush=True)
