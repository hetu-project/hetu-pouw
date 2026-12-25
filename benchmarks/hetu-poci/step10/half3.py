"""最坏情况上限, 三个矩阵都查: 每个 (层,词) 单独选能丢掉的最大比例, 只要几乎必过 (32 组随机通道全过) 就丢; 搬运免费。用法同 half2.py"""
import sys,json,os
OUT,PREV=sys.argv[1:3];s=open('gen_a.py').read();exec(s[s.index('import sys'):s.index('import os\nSRC')].replace('OUT=sys.argv[1];',''))
KE=(.98,.97,.96,.95,.94,.92,.9,.85,.8,.7,.6,.5,.4,.3,.2,.1);g=t.Generator('cuda').manual_seed(7);pv=json.load(open(PREV));sh={'d':32*pv['down_ms']/pv['infer_ms']};D={'gate/up':[], 'd':[]};PF={}
def one(key,p,Ws,T2,k):
    P=p[:2048].float();W=Ws.float();pk=lambda x:x.abs().amax(1)/x.pow(2).mean(1).sqrt();cn=W.pow(2).sum(0)
    n2=(P.pow(2).sum(1,keepdim=True)*W.pow(2).sum(1)[None]/k)*(((pk(P)+5.66)[:,None]/20).pow(2)+((pk(W)+5.66)[None]/20).pow(2));sc=P.pow(2).sum(0)*cn;drop=t.zeros(len(P),device='cuda');live=t.ones(len(P),dtype=t.bool,device='cuda');C=len(W)
    for f in KE:
        m=t.zeros(k,device='cuda');m[sc.topk(int(k*(1-f)),largest=False)[1]]=1;r=((P*m)@W.T).pow(2)/n2
        def ch():
            if C==4096:return t.randint(0,C,(len(P),32),generator=g,device='cuda')
            return t.cat((t.randint(0,14336,(len(P),16),generator=g,device='cuda'),14336+t.randint(0,14336,(len(P),16),generator=g,device='cuda')),1)
        live&=t.stack([r.gather(1,ch()).mean(1)<=T2 for _ in range(32)]).all(0);drop[live]=1-f
    D[key].append(drop)
def tap(l,k,p,c):
    if k=='d':one('d',p,nm(l,'mlp.down_proj'),.107240816578269**2,14336)
    else:one('gate/up',p,t.cat((nm(l,'mlp.gate_proj'),nm(l,'mlp.up_proj'))),.1658279448747635**2,4096)
raw=t.from_numpy(np.load('ids.npy').astype(np.int64)).cuda();fwd(raw[:32],P0,tap)
z=t.randn(16384,H,device='cuda').to(bf);sy=t.cuda.synchronize;r=[]
for _ in range(9):sy();a=time.perf_counter();mm(q(z),mlp[0][0]);mm(q(z),mlp[0][1]);sy();r.append((time.perf_counter()-a)*1e3)
sh['gate/up']=32*sorted(r)[4]/pv['infer_ms'];tot=0;o={}
for k in D:v=t.stack(D[k]);x=float(v.mean());tot+=x*sh[k];o[k]=dict(share=sh[k],mean_drop=x,saved=x*sh[k]);print(f'{k}: 占整次推理 {sh[k]:.1%}, 平均可白丢 {x:.2%} 的输入, 折合省 {x*sh[k]:.2%}')
print(f'三个矩阵合计上限 {tot:.2%}');o['total']=tot;json.dump(o,open(OUT,'w'),indent=1)
