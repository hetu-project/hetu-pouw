"""第 1 步分析: 按 (卡, 轮) 配对。速度/能效的区间 = 配对 t; 合格率的区间 = 逐题配对自助法; 合格产出的区间两者都算。"""
import json,glob,sys,math,random,statistics as st
D=sys.argv[1];R={}
for f in glob.glob(D+'/g*.r*.*.jsonl'):
    g,r=f.split('/')[-1].split('.')[:2]
    for x in map(json.loads,open(f)):
        if 'arm' in x and x['n']==1536:x['ok']=x.get('ok') or x['passed'];R[x['arm'],g,r]=x
arms=[a for a in('P','H0','H1p','H2','H2p') if any(k[0]==a for k in R)];pairs=sorted({k[1:] for k in R if k[0]=='P'}&{k[1:] for k in R if k[0]=='H0'}&{k[1:] for k in R if k[0]=='H2'}&{k[1:] for k in R if k[0]=='H2p'}&{k[1:] for k in R if k[0]=='H1p'})
T={3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306}
print('配对组数',len(pairs),pairs)
for a in arms:
    v=[R[a,*p] for p in pairs];print(a,'用时 %.2f s (%.2f–%.2f) | 用电 %.2f kJ (%.2f–%.2f) | 合格 %s | 合格条/卡时 %.0f | 合格条/kWh %.0f | 不同输出 %d 种'%(st.mean(x['seconds'] for x in v),min(x['seconds'] for x in v),max(x['seconds'] for x in v),st.mean(x['joules'] for x in v)/1e3,min(x['joules'] for x in v)/1e3,max(x['joules'] for x in v)/1e3,sorted({x['good'] for x in v}),st.mean(x['good']/x['seconds']*3600 for x in v),st.mean(x['good']/x['joules']*3.6e6 for x in v),len({x.get('digest') or json.dumps(x['hashes']) for x in v})))
def ci(z):m=st.mean(z);h=T.get(len(z),2)*st.stdev(z)/len(z)**.5;return m,m-h,m+h
rng=random.Random(1)
for b,a in [('P','H0'),('P','H1p'),('P','H2p'),('H0','H1p'),('H0','H2'),('H0','H2p'),('H2','H2p')]:
    if a not in arms or b not in arms:continue
    o=[]
    for name,f in (('用时',lambda x:x['seconds']),('用电',lambda x:x['joules']),('合格/卡时',lambda x:x['good']/x['seconds']),('合格/kWh',lambda x:x['good']/x['joules'])):o.append('%s %+.2f%% [%+.2f, %+.2f]'%(name,*ci([100*(f(R[a,*p])/f(R[b,*p])-1) for p in pairs])))
    # 逐题: 每题在各轮的平均合格率之差
    u=[st.mean(R[a,*p]['ok'][i] for p in pairs)-st.mean(R[b,*p]['ok'][i] for p in pairs) for i in range(1536)];ga=[st.mean(R[a,*p]['ok'][i] for p in pairs) for i in range(1536)];gb=[st.mean(R[b,*p]['ok'][i] for p in pairs) for i in range(1536)]
    B=[];Q=[];ts=st.mean(R[a,*p]['seconds']/R[b,*p]['seconds'] for p in pairs);tj=st.mean(R[a,*p]['joules']/R[b,*p]['joules'] for p in pairs)
    for _ in range(4000):
        j=rng.choices(range(1536),k=1536);x,y=sum(ga[i] for i in j),sum(gb[i] for i in j);B.append(100*(x-y)/1536);Q.append(x/y)
    B.sort();Q.sort();print(f'\n{a} 对 {b}:','; '.join(o));print('   合格率差 %+.2f 点 [%+.2f, %+.2f]; 计入抽题波动后 合格/卡时 [%+.1f%%, %+.1f%%], 合格/kWh [%+.1f%%, %+.1f%%]'%(100*st.mean(u),B[100],B[3899],100*(Q[100]/ts-1),100*(Q[3899]/ts-1),100*(Q[100]/tj-1),100*(Q[3899]/tj-1)))
