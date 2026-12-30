"""与 Pearl 的挖矿效率对比。只读仓库里的原始记录, 无需显卡: python3 compare_pearl.py
挖矿量 = 进入抽奖的 行数 x 输出宽 x 输入宽。Pearl 的全网难度按这个数折算 (噪声秩 128, 没有折减), 7 位和 FP8 同价。"""
import json,glob,os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..');K=4096;L=32
R={}
for f in sorted(glob.glob(D+'/r1229/step1/raw/g[123].r[012].*.jsonl')):
    for l in open(f):
        r=json.loads(l)
        if r.get('kind')=='env' and 'warm_ops' in r:ops=r['warm_ops']
        if r.get('n')==1536:R.setdefault(r['arm'],[]).append(r)
assert all(len(R[a])==9 for a in('P','H0','H1p','H2p')),{a:len(v) for a,v in R.items()}
m=lambda a,k:sum(r[k] for r in R[a])/9
def work(s):x=eval(s.split(' ',1)[1]);return x[0]*x[1]*x[2]
batch=sum(work(s)*c for s,c in ops.items())                       # 预热批: 64 条, 实际记录到的矩阵形状
W={'P':batch/64,'H1p':2016*L*28672*K,'H2p':2016*L*43008*K}        # 每条任务的挖矿量
AUD={'H2p':(328,49.8e3),'H1p':(223,36.0e3)}                       # 一次登记的抽查: 秒, 焦耳 (核算, 见 README)
N={'P':'Pearl v1.6.3','H1p':'Hetu 混合内核+前缀','H2p':'Hetu FP8+前缀','H0':'Hetu 不挖矿'};out={}
for a in('P','H0','H1p','H2p'):
    s,j=m(a,'seconds'),m(a,'joules');o=dict(秒每千条=s/1.536,焦每条=j/1536,平均瓦=j/s,条每卡时=1536*3600/s,条每度电=1536*3.6e6/j)
    if a in W:o.update(每条挖矿量T=W[a]/1e12,挖矿量P每卡时=W[a]*1536/s*3600/1e15,挖矿量P每度电=W[a]*1536/j*3.6e6/1e15)
    out[N[a]]={k:round(v,2) for k,v in o.items()}
p=out[N['P']]
for a in AUD:
    o=out[N[a]];t,e=o['挖矿量P每卡时']/p['挖矿量P每卡时'],o['挖矿量P每度电']/p['挖矿量P每度电'];w=m(a,'joules')/m(a,'seconds');q={'不含抽查':(t,e)}
    for h,T in(('40分钟',2400),('4小时',14400)):q[h]=(t/(1+AUD[a][0]/T),e/(1+AUD[a][1]/(w*T)))
    o['挖矿量对Pearl%(卡时,度电)']={k:[round((x-1)*100,1) for x in v] for k,v in q.items()}
    o['每条耗时对Pearl%']=round((m(a,'seconds')/m('P','seconds')-1)*100,1);o['每条用电对Pearl%']=round((m(a,'joules')/m('P','joules')-1)*100,1)
F=[json.loads(l) for l in open(D+'/../pearl-v1.6.3/raw/full.jsonl')];g=lambda k,x:sum(r[k] for r in F if r.get('mode')==x)
extra={'Pearl(首轮评审,每批32条)':((g('mJ','P')-g('mJ','D'))/1e3,g('mac','P')),**{N[a]:((m(a,'joules')-m('H0','joules')),W[a]*1536) for a in AUD}}
out['每P挖矿量多花的焦耳']={k:round(a/(b/1e15),0) for k,(a,b) in extra.items()}
for a in('P','H0','H1p','H2p'):                                   # 延迟: 9 轮 x 24 批, 每批 64 条同时处理
    t=sorted(x for r in R[a] for x in r['times']);q=dict(每批平均秒=sum(t)/len(t),每批p95秒=t[int(len(t)*.95)])
    if a!='P':q.update(读输入秒=m(a,'prefill_s')/24,生成秒=m(a,'decode_s')/24,生成每词毫秒=m(a,'decode_s')/24/63*1e3)
    out[N[a]]['延迟']={k:round(v,3) for k,v in q.items()}
print(json.dumps(out,ensure_ascii=False,indent=1))
