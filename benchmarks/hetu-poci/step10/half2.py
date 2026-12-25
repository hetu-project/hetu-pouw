"""最坏情况: 作弊者事先知道哪一层、哪个词容易蒙混, 只在那里少算输入。逐行用全部 4096 通道算期望误差, 并假设搬运、取列完全免费 (对作弊者最有利的上限)。
用法 (PYTHONPATH=. 在 fp8/run 下): half2.py 输出.json 上一轮的 half.json"""
import sys,json,os
OUT,PREV=sys.argv[1:3];s=open('gen_a.py').read();exec(s[s.index('import sys'):s.index('import os\nSRC')].replace('OUT=sys.argv[1];',''))
T2=.107240816578269**2;FR=tuple(float(x) for x in os.environ.get("FR",".1,.2,.3,.5,.7,.8,.9").split(","));g=t.Generator('cuda').manual_seed(5);pv=json.load(open(PREV));share=32*pv['down_ms']/pv['infer_ms']
raw=t.from_numpy(np.load('ids.npy').astype(np.int64)).cuda();A={f:[] for f in FR}
def tap(l,k,p,c):
    if k!='d':return
    p=p[:4096];W=nm(l,'mlp.down_proj').float();P=p.float();pk=lambda x:x.abs().amax(1)/x.pow(2).mean(1).sqrt();cn=W.pow(2).sum(0)
    n2=(P.pow(2).sum(1,keepdim=True)*W.pow(2).sum(1)[None]/14336)*(((pk(P)+5.66)[:,None]/20).pow(2)+((pk(W)+5.66)[None]/20).pow(2));score=P.pow(2).sum(0)*cn
    for f in FR:
        m=t.ones(14336,device='cuda');m[score.topk(int(14336*(1-f)),largest=False)[1]]=0
        r=((P*(1-m))@W.T).pow(2)/n2;q_=t.stack([r.gather(1,t.randint(0,H,(4096,32),generator=g,device='cuda')).mean(1)<=T2 for _ in range(32)]).float().mean(0);A[f].append(q_)
fwd(raw[:32],P0,tap);out=dict(down_share=share,rows=[])
print('Down 占整次推理时间',round(share,3))
for f in FR:
    q_=t.stack(A[f]);L_=q_.mean(1);best=None
    # 按单次通过率从高到低挑 (层,词) 作弊, 求最划算的作弊量: 省时 s=占比*(1-f)*x ; 被抓概率 = 1-(1-Σ(1-q)/总数)^8
    v=q_.flatten().sort(descending=True)[0].double();n=len(v);x=t.arange(1,n+1,device='cuda')/n;p8=(1-(1-v).cumsum(0)/n)**8;sv=share*(1-f)*x
    req={}
    for S in (1,5,15):gain=sv-(1-p8)*(1+S);i=int(gain.argmax());req[S]=[max(0.,float(gain[i])),float(x[i]) if gain[i]>0 else 0.]
    free=float((v>.999).double().mean());out['rows'].append(dict(keep=f,mean=float(q_.mean()),best_layer=[int(L_.argmax()),float(L_.max())],free_rows=free,gain=req))
    print(f'留 {f:.0%} | 平均通过 {float(q_.mean()):.2%} | 最松的层 {int(L_.argmax())}: {float(L_.max()):.1%} | 几乎必过的词占 {free:.2%} | 质押 1/5/15 倍时最多净赚(占一次推理成本) '+' / '.join(f'{req[S][0]:.3%}' for S in (1,5,15)))
json.dump(out,open(OUT,'w'),indent=1,ensure_ascii=False)
