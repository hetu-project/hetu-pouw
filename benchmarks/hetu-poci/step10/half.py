"""Down "少算输入" 在显卡上真能省多少? 作弊者不挖矿, 只求推理奖: 整批共用一组列, 只留贡献最大的 f, 用显卡原生 FP8 算小矩阵。
误差公式与门槛同 step9/zk/noise.go。用法 (在 fp8/run 下): half.py 输出.json"""
import re,sys,json,time,os
OUT=sys.argv[1];s=open('gen_a.py').read();exec(s[s.index('import sys'):s.index('import os\nSRC')].replace('OUT=sys.argv[1];',''))
T2=.107240816578269**2;LS=(0,3,7,12,16,21,26,31);FR=(.3,.5,.7,.8,.9,.95,.98);sy=t.cuda.synchronize;g=t.Generator('cuda').manual_seed(3)
raw=t.from_numpy(np.load('ids.npy').astype(np.int64)).cuda();ids=raw[:32];R={}
def med(f,n=7):
    r=[]
    for _ in range(n):sy();a=time.perf_counter();f();sy();r.append((time.perf_counter()-a)*1e3)
    return sorted(r)[n//2]
def add(k,ok):a=R.setdefault(k,[0,0]);a[0]+=int(ok.sum());a[1]+=ok.numel()
TM={}
def tap(l,k,p,c):
    if k!='d' or l not in LS:return
    W=nm(l,'mlp.down_proj');ch=t.randint(0,H,(len(p),32),generator=g,device='cuda');P=p.to(F);w=W.to(F)
    pk=lambda x:x.abs().amax(1)/x.pow(2).mean(1).sqrt()
    n2=(P.pow(2).sum(1,keepdim=True)*w.pow(2).sum(1)[None]/14336)*(((pk(P)+5.66)[:,None]/20).pow(2)+((pk(w)+5.66)[None]/20).pow(2));e=(P@w.T).gather(1,ch);n2=n2.gather(1,ch)
    ok=lambda d:((d.gather(1,ch).to(F)-e).pow(2)/n2).mean(1)<=T2
    add('诚实挖矿',ok(c));add('诚实不挖矿',ok(mm(q(p),mlp[l][2])));cn=w.pow(2).sum(0)
    for f in FR:
        k=int(14336*f)//64*64
        for name,G in (('整批共用列',len(p)),('每条推理一组列',512)):
            o=[]
            for i in range(0,len(p),G):
                x=p[i:i+G];S=(P[i:i+G].pow(2).sum(0)*cn).topk(k)[1].sort()[1];S=(P[i:i+G].pow(2).sum(0)*cn).topk(k)[1].sort()[0];o.append(mm(q(x[:,S].contiguous()),q(W[:,S].contiguous())))
            add(f'{name} 留{f:.0%}',ok(t.cat(o)))
        S=t.arange(k,device='cuda')
        if l==LS[0]:
            QW=mlp[l][2]                                   # 权重已量化好, 作弊者每批只需取列
            TM[f]=dict(取列加小矩阵ms=med(lambda:mm(q(p.index_select(1,S)),(QW[0].view(t.uint8).index_select(1,S).view(fp8),QW[1]))),小矩阵ms=(lambda a,b:med(lambda:mm(a,b)))(q(p[:,S].contiguous()),(QW[0][:,S].contiguous(),QW[1])))
    if l==LS[0]:TM['完整']=dict(取列加小矩阵ms=med(lambda:mm(q(p),mlp[l][2])),小矩阵ms=(lambda a:med(lambda:mm(a,mlp[l][2])))(q(p)))
fwd(ids,P0,tap);t.cuda.empty_cache();[fwd(ids) for _ in range(2)];ms=med(lambda:fwd(ids),5);full=TM['完整']['取列加小矩阵ms'];print('普通推理(不挖矿) 整批 ms',round(ms,1),'其中 Down 32 层',round(32*full,1))
out=dict(infer_ms=ms,down_ms=full,timing=TM,rows=[])
for k,(a,b) in R.items():
    p1=a/b;m=re.search(r'留(\d+)%',k);sv=0
    if m:sv=32*(full-TM[int(m[1])/100]['取列加小矩阵ms'])/ms
    p8=p1**8;st=sv/(1-p8)-1 if p8<1 else None              # 省 sv, 以 1-p8 的概率丢掉奖励和质押; 设奖励=1=算力成本
    out['rows'].append(dict(name=k,pass1=p1,n=b,saved=sv,pass8=p8));print(f'{k} | 单次通过 {p1:.4%} (n={b}) | 整次推理省时 {sv:.2%} | 8 次全过 {p8:.2%} | 质押需 >= {max(0,st) if st is not None else 0:.3f} 倍奖励')
json.dump(out,open(OUT,'w'),indent=1,ensure_ascii=False);print(json.dumps({str(k):v for k,v in TM.items()},ensure_ascii=False))
