"""拆分 FP8 挖矿 MLP 的耗时 (真实第 0/5/20 层输入近似: 用真实推理的激活)"""
import sys,os,time;sys.argv=['heng.py','fp8','/tmp/x.jsonl','H0','1'];src=open('heng.py').read();exec(src[:src.index("print(json.dumps(dict(env=1")])
P=pipes(16000);cap={}
def tapmlp(l,z,b):
    if l in(0,5,20) and len(z)>1000 and l not in cap:cap[l]=z.clone()
    return mlp0(l,z,b)
step(M.embed[t.as_tensor(rows[:8],device='cuda')],0,0,tapmlp)
def tm(f,n=12):
    f();f();t.cuda.synchronize();c=time.perf_counter()
    for _ in range(n):f()
    t.cuda.synchronize();return round((time.perf_counter()-c)/n*1e3,3)
for l,z in cap.items():
    b=M.blocks[l];c=P[l][0].run(z).c.clone();p=(silu(c[:,:14336])*c[:,14336:]).contiguous()
    r=lambda x:x.abs().amax(1).float()/x.float().pow(2).mean(1).sqrt().clamp_min(1e-30)
    def rest(x,nat,K,cc):
        v,i=r(x).topk(K);cc[i]=t.where((v>104)[:,None],nat(x[i]),cc[i])
    natg=lambda q:E.mm(fast.original_quant(q),GU[l]);natd=lambda q:E.mm(fast.original_quant(q),b[8]);c2=P[l][1].run(p).c.clone()
    print(l,dict(native_mlp=tm(lambda:mlp0(l,z,b)),mined_mlp=tm(lambda:mlp2(l,z,b)),pipe_gu=tm(lambda:P[l][0].run(z)),pipe_d=tm(lambda:P[l][1].run(p)),act=tm(lambda:(silu(c[:,:14336])*c[:,14336:]).contiguous()),ratio_gu=tm(lambda:r(z)),ratio_d=tm(lambda:r(p)),guard_gu=tm(lambda:rest(z,natg,256,c)),guard_d=tm(lambda:rest(p,natd,256,c2)),mm_gu=tm(lambda:E.mm(E.quant(z),GU[l])),mm_d=tm(lambda:E.mm(E.quant(p),b[8]))),flush=True)
