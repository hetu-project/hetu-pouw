"""离线核对：从归档的原始记录重算 README 中的主要数字。只用标准库，不需要 GPU。
它不重跑模型，也不重新验证零知识证明。用法: python3 -B verify.py"""
import json,math,re,statistics as st
from pathlib import Path
R=Path(__file__).parent;bad=0;n=0
J=lambda p:json.loads((R/p).read_text())
T=lambda *g:'\n'.join(f.read_text() for x in g for f in sorted(R.glob(x)))
def ck(name,got,want,tol=0):
    global bad,n;n+=1;ok=abs(got-want)<=tol if isinstance(want,(int,float)) and not isinstance(want,bool) else got==want
    bad+=not ok;print('OK ' if ok else 'BAD',name,got)
def acc(*p):
    r={}
    for x in p:
        d=J(x)['res'];assert not r.keys()&d.keys();r.update(d)
    return r
def diff(a,b):
    """配对差 (百分点) 和 95% 区间"""
    assert a.keys()==b.keys();d=[a[k]-b[k] for k in a];m=st.mean(d);e=1.96*st.stdev(d)/math.sqrt(len(d))
    return [round(100*x,2) for x in (m,m-e,m+e)]
pct=lambda r:round(100*st.mean(r.values()),2)
# 速度
c=J('fp8pow/results/cost.json');ck('A 慢 %',round(c['paired_overhead_pct'],1),7.3);ck('A 重跑逐位相同',c['重跑逐位相同'],1.0)
g=J('step1/gu7_cost.json')['cost'];ck('B 慢 % (权重哈希有缓存)',round(g['cached']['pct_median'],1),13.2);ck('B 慢 % (无缓存)',round(g['pow']['pct_median'],1),18.0)
k=J('step1/gu7_check.json');ck('B 重放逐位相同',all(k[x]['bit_equal'] for x in('pow_repeat','pow_other_header','replay_without_pow','replay_batch1_without_pow','replay_other_neighbours')),True)
# 质量
Q='quality/full/%s.%s.json';F='fp8pow/results/full/%s.%d.json';P='step8/logs/q/%s.%d.json'
for task,parts,size in(('mmlu',2,14042),('gsm8k',3,1319)):
    f,b=acc(Q%('fp8',task)),acc(Q%('w7gu',task));a=acc(*[F%(task,i) for i in range(parts)]);p=acc(*[P%(task,i) for i in range(2)])
    ck(task+' 题数',[len(x) for x in(f,b,a,p)],[size]*4)
    w={'mmlu':(68.00,68.02,68.00,68.16),'gsm8k':(86.73,86.35,86.81,86.13)}[task]
    for name,r,v in zip(('原生 FP8','A','B','B+16 前缀'),(f,a,b,p),w):ck(task+' '+name,pct(r),v,.011)
    print('    A-原生',diff(a,f),' B-原生',diff(b,f),' 前缀-无前缀',diff(p,b))
print('    全 7 位-原生 MMLU',diff(acc(Q%('w7all','mmlu')),acc(Q%('fp8','mmlu'))))
# 电路
res=re.findall(r'RESULT (\w+) \|.*?符合 (\w+)',T('step10/logs/zk/*.log'))
ck('六份电路复测项数',len(res),97);ck('全部符合预期',{y for _,y in res},{'true'})
for z in('gu','dn'):
    t=T('step9/logs/zk/%s.attack*.log'%z);r=re.findall(r'期望 (\w+) \| 通过 (\d+)/(\d+)',t)
    ck(z+' 必须拒绝的攻击',[(int(a),int(b)) for e,a,b in r if e=='reject'],[(0,24)]*11);ck(z+' 诚实',[(a,b) for e,a,b in r if e=='accept'][:1],[('24','24')])
pr=re.findall(r'PROVE (\w+) (\d+) .*?prove_ms (\d+) verify_ms ([\d.]+) bytes (\d+) public_tamper_rejected (\d+)/(\d+)',T('step[56789]/logs/**/*prove.log'))
ck('证明字节数',{x[4] for x in pr},{'196'});ck('篡改公开量全部拒绝',all(x[5]==x[6] for x in pr),True);print('    归档出证记录',len(pr),'份')
ck('最慢单份 (Down 冷启动) 毫秒',max(int(x[2]) for x in pr),16170)
# 误差门槛和少算输入
t=J('fp8pow/results/tol3.json');print('    门槛标定组:',', '.join(t))
ck('Gate/Up 32 通道误拒',(t['gu 32通道']['诚实误拒数'],t['gu 32通道']['留出样本数']),(0,524288))
ck('少算输入上限 %',float(re.search(r'合计上限 ([\d.]+)%',T('step10/logs/half3.log'))[1]),3.79)
# 重抽攻击、规则原型、全流程
w=J('step7/logs/win.json');ck('一次推理重抽',(w['redraw_by_tweak']['draws'],w['redraw_by_tweak']['wins']),(399,19))
ck('旧记录换前缀单次通过率 %',round(100*J('step8/logs/reuse.json')['pass_mean']),41)
r=[l for l in T('step9/logs/rules.log').split('\n') if '领到奖' in l];ck('规则原型情形',(len(r),all(l.startswith('符合') for l in r)),(12,True))
e=J('step10/logs/e2e.json');q=e['result'];ck('全流程付款',sorted(x for x in q if q[x]['state']=='paid'),['诚实矿工 A','诚实矿工 B']);ck('全流程罚没',sum(x['state']=='slashed' for x in q.values()),5)
ck('伪造出块拒绝',e['bad_block_rejected'],33);ck('复用证明',(e['reused_proof']['tried'],e['reused_proof']['accepted']),(16,0));ck('全部符合预期',e['all_as_expected'],True)
# FP8 中奖凭证 (r1231)
import ast
q='r1231/results/';w=[ast.literal_eval(l) for l in T(q+'stat.txt').split('\n') if l]
ck('FP8 抽奖/中奖',(sum(x['draws'] for x in w),sum(x['hits'] for x in w)),(96000,37432));ck('FP8 命中率/公式',round(sum(x['hits'] for x in w)/sum(x['expected'] for x in w),3),.991);ck('官方验证器通过',(sum(x['official_ok'] for x in w),sum(x['official_checked'] for x in w)),(240,240))
b=[c for f in('5.gu','31.gu','15.dn') for c in J(q+'bind.%s.json'%f)['cases']];ps=lambda f:[sum(int(c['passed'].split('/')[i]) for c in b if f(c)) for i in(0,1)]
ck('FP8 绑定诚实',ps(lambda c:c['case']=='诚实'),[60,60]);ck('FP8 绑定伪造',ps(lambda c:c['case']!='诚实'),[0,246])
r=[c for f in('5.gu','15.dn') for c in J(q+'rule.%s.json'%f)['cases']];ck('FP8 出块规则',(sum(c['got']==c['expect'] for c in r),len(r)),(44,44))
z=[x for f in('gu','dn') for x in J(q+'zk2.forge.%s.json'%f)['zk'] if x['circuit']=='att'];ck('记录和矩阵一起造假, 注意力证明失败',(sum(not x['ok'] for x in z),len(z)),(10,10))
# Alpha 兑换模拟 (假设数字)
a=J('alpha/results.json');u={(x['rule'],x['sell'],x['revenue']):x for x in a['runs']}
ck('Alpha 价格/开始 (增发全卖, 一半加池全卖, 增发卖半, 一半加池卖半)',[round(u[k]['price_vs_start'],3) for k in(('A',1.0,0.0),('C',1.0,0.0),('A',.5,0.0),('C',.5,0.0))],[.067,1.026,.1,11.805])
ck('Alpha 集中抛售拿回 % (增发, 一半加池, 只买不加池)',[round(u[(r,.5,0.0)]['run_recovers_pct_of_paper'],1) for r in 'ACB'],[74.8,58.5,3.8])
ck('Alpha 抢先买卖盈亏 (每天 1 次, 每块)',[round(a['frontrun'][k]) for k in('1','7200')],[257,-5])
t=J('alpha/attack.json');z={k.split()[0]:v for k,v in t['rules'].items()}
ck('Alpha 能赚钱的攻击占比 %',[round(z[k]['leak_pct'],1) for k in('S1','S2','S3','S4','S6','R1','R2','R3')],[71.9,46.9,26.8,11.8,11.5,0.0,0.0,2.0])
ck('Alpha 补贴被多拿 %',[max(0,round(100*z[k]['max_excess']/z[k]['detail']['paid'])) for k in('S1','S2','S3','S4','S6','R1','R2','R3')],[100,74,99,99,50,0,0,21])
y=J('alpha/check.json');ck('配套低于平台比例时都不赚钱, 高于时都赚钱',(all(x['best_excess']<=0 for x in y if x['match']<x['platform']),all(x['best_excess']>0 for x in y if x['match']>x['platform'])),(True,True))
ck('后来的买家亏 %',round(t['late_buyer']['R1 direct, fee burn']['late'],1),-18.4)
w=J('alpha/round3.json');h=w['idle_holder'];ck('配套被不干活的持有人拿走 (进池, 给矿工)',[round(h[k]['profit']-h['none']['profit']) for k in('pool','miner')],[18240,0])
ck('假客户只在配套高于协议留存时赚钱',all((x['best_profit']>0)==(x['match']>.15-x['owner_cut']+1e-9) for x in w['fake_customers']),True)
ck('系数/固定比例 定错 5% 后的占比',[round(w['price_factor'][k+', error 5%'],1) for k in('factor','budget')],[99.9,51.2])
ck('最终规则 24,000 组攻击最好盈亏',(w['final']['tried'],w['final']['best_profit']<0),(24000,True))
print(f'{n-bad}/{n} 项一致');raise SystemExit(bad>0)
