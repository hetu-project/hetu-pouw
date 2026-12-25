"""推理奖规则原型: 登记 -> 随机抽查 -> 一次一领。只模拟链上状态机; 零知识证明用 proof_ok 回调代替, 不是测试网。
名额 = (随机数高度, 矿工, 序号)。名额决定 16 个前缀词, 所以同一份记录只能对上一个名额。"""
import hashlib,random,sys,vrf
H=lambda *a:hashlib.sha256(b'|'.join(x if isinstance(x,bytes) else str(x).encode() for x in a)).digest()
prefix=lambda beacon,miner,slot:tuple(1000+int.from_bytes(H('hetu/prefix',beacon,miner,slot,j)[:8],'little')%99000 for j in range(16))
class Reject(Exception):pass
def need(c,why):
    if not c:raise Reject(why)
# 带词数求和的默克尔树: 根同时锁定总词数, 虚报词数会对不上
leaf=lambda slot,din,dout,n:(H('leaf',slot,din,dout,n),n)
node=lambda a,b:(H('node',a[0],a[1],b[0],b[1]),a[1]+b[1])
def tree(ls):
    n=1
    while n<len(ls):n*=2
    t=[ls+[(H('empty'),0)]*(n-len(ls))]
    while len(t[-1])>1:t.append([node(*t[-1][i:i+2]) for i in range(0,len(t[-1]),2)])
    return t
path=lambda t,i:[t[k][i>>k^1] for k in range(len(t)-1)]
class Chain:
    WINDOW,DELAY,REPLY=20,2,100                            # 用旧随机数的期限 / 抽查延迟 / 交证期限 (块)
    def __init__(s,audits=8,stake=15,pool=1000.,max_tokens=1<<13):
        s.h=100;s.q,s.mult,s.pool,s.cap=audits,stake,pool,max_tokens;s.prev=s.b0=b'\x00'*32;s.blocks={};s.sk={m:H('sk',m) for m in ('A','B','P')};s.pk={m:vrf.key(k)[1] for m,k in s.sk.items()};s.reg={};s.bal={};s.paid=set()
    # 随机数 = H(上一个随机数, 出块人的 VRF 输出, 本块的中奖哈希)。VRF 公钥须提前登记; 中奖哈希只有挖出来才知道, 所以无法提前挑钥匙。
    def block(s,who,pi,pow_hash):
        need(who in s.pk,'出块人没有登记');y=vrf.verify(s.pk[who],H('alpha',s.prev,s.h+1),pi);need(y is not None,'VRF 证明无效')
        s.h+=1;s.prev=s.blocks[s.h]=H('beacon',s.prev,y,pow_hash)
    def mine(s,n=1,real=False):                            # 大量模拟时跳过椭圆曲线运算, 只有 real=True 走真实 VRF
        for _ in range(n):
            if real:s.block('P',vrf.prove(s.sk['P'],H('alpha',s.prev,s.h+1)),H('pow',s.h))
            else:s.h+=1;s.prev=s.blocks[s.h]=H('beacon',s.prev,s.h)
    def beacon(s,h):need(h<=s.h,'随机数还没产生');return s.blocks.get(h) or H('genesis',h)
    def register(s,miner,h0,root,count,stake):
        need(h0<=s.h<=h0+s.WINDOW,'随机数过期');need((miner,h0) not in s.reg,'这个高度已登记过');tokens=root[1]
        need(0<tokens<=count*s.cap,'词数超上限');s.reg[miner,h0]=dict(root=root,n=count,at=s.h,ok=set(),state='open',stake=stake);return miner,h0
    def audits(s,key):                                     # 按词抽: 词越多越容易被抽到
        r=s.reg[key];b=s.beacon(r['at']+s.DELAY);return [int.from_bytes(H('audit',b,*key,i),'big')%r['root'][1] for i in range(s.q)]
    def answer(s,key,i,slot,din,dout,n,sib,proof_ok):
        r=s.reg[key];need(r['state']=='open','已结束');need(s.h<=r['at']+s.DELAY+s.REPLY,'超时');need(0<=slot<r['n'],'序号越界');need(0<n<=s.cap,'词数超上限')
        x,lo=leaf(slot,din,dout,n),0
        for k,y in enumerate(sib):
            if slot>>k&1:lo+=y[1];x=node(y,x)
            else:x=node(x,y)
        need(slot>>len(sib)==0 and x==r['root'],'和登记的根对不上');need(lo<=s.audits(key)[i]<lo+n,'不是被抽中的那次推理')
        miner,h0=key;need(proof_ok(prefix(s.beacon(h0),miner,slot),din,dout,n),'证明不通过');r['ok'].add(i)
    def settle(s,key):
        r=s.reg[key];need(r['state']=='open','已经领过奖');good=len(r['ok'])==s.q;need(good or s.h>r['at']+s.DELAY+s.REPLY,'还没到期')
        r['state']='paid' if good else 'slashed'
        if good:
            for slot in range(r['n']):need((key,slot) not in s.paid,'重复领奖');s.paid.add((key,slot))
        return r['state']
    def split(s):                                          # 每期推理奖总额固定, 按通过的词数分
        p=[(k,r) for k,r in s.reg.items() if r['state']=='paid'];t=sum(r['root'][1] for _,r in p)
        for (m,_),r in p:s.bal[m]=s.bal.get(m,0)+s.pool*r['root'][1]/t
        return s.bal
# ---- 矿工 ----
class Inference:                                           # 一次真实跑过的推理; tag 不同 = 记录里有末位微调
    def __init__(s,pre,body,n=512,tag=0):s.pre,s.body,s.n,s.tag=pre,body,n,tag;s.din,s.dout=H('in',repr(pre),body),H('out',repr(pre),body)
RUNS=0
def run(*a,**k):
    global RUNS;RUNS+=1;return Inference(*a,**k)
P1=.41                                                     # 实测: 旧记录换前缀, 单次抽查通过率
def verifier(known,rng):                                   # 电路的行为按实测: 前缀必须一致; 复用的记录按 P1 通过
    def ok(pre,din,dout,n):
        x=known.get((din,dout));return x is not None and x['pre']==pre and x['n']==n and (x['real'] or rng.random()<P1)
    return ok
def submit(c,miner,h0,runs,known,rng,count=None,claim=None):
    ls=[leaf(i,x.din,x.dout,(claim or {}).get(i,x.n)) for i,x in enumerate(runs)];t=tree(ls);key=c.register(miner,h0,t[-1][0],count or len(runs),1);c.mine(c.DELAY);why=None
    for i,pos in enumerate(c.audits(key)):
        lo=0
        for slot,l in enumerate(ls):
            if lo<=pos<lo+l[1]:break
            lo+=l[1]
        x=runs[slot]
        try:c.answer(key,i,slot,x.din,x.dout,l[1],path(t,slot),verifier(known,rng))
        except Reject as e:why=str(e)
    if why:c.mine(c.REPLY+1)
    return key,c.settle(key),why
def batch(c,miner,h0,known,n=16,body='q',real=True):
    b=c.beacon(h0);o=[]
    for i in range(n):
        p=prefix(b,miner,i);x=run(p,f'{body}{i}') if real else Inference(p,f'{body}{i}');known[x.din,x.dout]=dict(pre=x.pre,n=x.n,real=real);o.append(x)
    return o
def main(N=200):
    res=[]
    def case(name,want,f):
        got={};whys={}
        for s in range(N):
            c=Chain();rng=random.Random(s);c.mine(s)
            try:g,w=f(c,{},rng)
            except Reject as e:g,w='rejected',str(e)
            got[g]=got.get(g,0)+1
            if w:whys[w]=whys.get(w,0)+1
        good=got.get('paid',0);ok=good==N if want=='pay' else good==0 if want=='no' else good<=N*.02
        res.append(ok);print(f'{"符合" if ok else "不符"} | {name} | 领到奖 {good}/{N} | {max(whys,key=whys.get) if whys else ""}')
    def honest(c,k,r):return submit(c,'A',c.h,batch(c,'A',c.h,k),k,r)[1:]
    def twice(c,k,r):                                       # 同一批记录(末位微调)在同一高度再登记
        h=c.h;x=batch(c,'A',h,k);submit(c,'A',h,x,k,r);return submit(c,'A',h,x,k,r)[1:]
    def later(c,k,r):h=c.h;x=batch(c,'A',h,k);submit(c,'A',h,x,k,r);return submit(c,'A',c.h,x,k,r)[1:]
    def fill(c,k,r):x=batch(c,'A',c.h,k,1);return submit(c,'A',c.h,x*16,k,r)[1:]
    def steal(c,k,r):h=c.h;x=batch(c,'A',h,k);return submit(c,'B',h,x,k,r)[1:]
    def inflate(c,k,r):x=batch(c,'A',c.h,k);return submit(c,'A',c.h,x,k,r,claim={i:4096 for i in range(16)})[1:]
    def reuse(c,k,r):x=batch(c,'A',c.h,k,real=False);return submit(c,'A',c.h,x,k,r)[1:]
    def stale(c,k,r):h=c.h;x=batch(c,'A',h,k);c.mine(c.WINDOW+1);return submit(c,'A',h,x,k,r)[1:]
    def future(c,k,r):return submit(c,'A',c.h+5,batch(c,'A',c.h+5,k),k,r)[1:]
    def silent(c,k,r):
        x=batch(c,'A',c.h,k);t=tree([leaf(i,y.din,y.dout,y.n) for i,y in enumerate(x)]);q=c.register('A',c.h,t[-1][0],16,1);c.mine(c.DELAY+c.REPLY+1);return c.settle(q),'不交证明'
    def again(c,k,r):q,_,_=submit(c,'A',c.h,batch(c,'A',c.h,k),k,r);return c.settle(q),None
    def redraw(c,k,r):                                       # 1 次推理, 微调 399 次想领 399 次
        h=c.h;x=batch(c,'A',h,k,1);won=0
        for i in range(399):
            try:won+=submit(c,'A',h,x,k,r)[1]=='paid'
            except Reject as e:w=str(e)
        return ('paid' if won>1 else 'once'),f'399 次里领到 {won} 次'
    case('诚实: 16 次推理登记并领奖','pay',honest);case('同一批在同一高度再登记','no',twice);case('旧记录原样搬到下一期','no',later);case('1 次推理填满 16 个名额','rare',fill)
    case('抄别人的记录','no',steal);case('虚报词数','no',inflate);case('旧记录换前缀,只重算前缀 (电路按实测 41%)','rare',reuse);case('拖很久才登记','no',stale)
    case('用还没产生的随机数','no',future);case('被抽中后不交证明','no',silent);case('领完再领一次','no',again);case('1 次推理微调 399 次','no',redraw)
    c=Chain();k={};r=random.Random(0);submit(c,'A',c.h,batch(c,'A',c.h,k,16),k,r);submit(c,'B',c.h,batch(c,'B',c.h,k,48),k,r);b=c.split();res.append(abs(b['B']/b['A']-3)<1e-9);print('固定奖池按词数分 A,B =',b)
    # 真实 VRF: 完整走一遍, 再试伪造
    c=Chain();c.mine(3,True);k={};r=random.Random(3);x=batch(c,'A',c.h,k);t=tree([leaf(i,y.din,y.dout,y.n) for i,y in enumerate(x)]);q=c.register('A',c.h,t[-1][0],16,1);c.mine(2,True)
    for i,pos in enumerate(c.audits(q)):
        j=pos//512;c.answer(q,i,j,x[j].din,x[j].dout,512,path(t,j),verifier(k,r))
    res.append(c.settle(q)=='paid');al=H('alpha',c.prev,c.h+1);good=vrf.prove(c.sk['P'],al);bad=0;tries=[('P',good[:-1]+bytes([good[-1]^1])),('A',good),('X',good),('P',vrf.prove(c.sk['P'],b'other')),('P',vrf.prove(c.sk['A'],al)),('P',b'')]
    for w,p in tries:
        try:c.block(w,p,b'');bad+=1
        except Reject:pass
    res.append(bad==0);print('真实 VRF 走完整流程:',c.reg[q]['state'],'| 伪造随机数通过',bad,'/',len(tries))
    # 挑随机数: 出块占比 a 的矿工控制最后一块。p = 作弊记录凭运气过审的概率
    rng=random.Random(5);N2=200000
    for p in (.0007,.05):
        for a in (.1,.3):
            only=mix=0
            for _ in range(N2):                                # 只用 VRF: 100 把钥匙先算好, 有一把合意就用它挖; 加中奖哈希: 只能挖出后丢弃重来, 每次赔一个块
                if rng.random()<a:only+=rng.random()<1-(1-p)**100
                else:only+=rng.random()<p
                while True:
                    mine=rng.random()<a;ok=rng.random()<p
                    if ok or not mine:mix+=ok;break
            print(f'运气过审 {p:.2%}, 出块占比 {a:.0%}: 只用 VRF(100 把钥匙) {only/N2:.2%} | 加中奖哈希 {mix/N2:.3%}')
    print('全部符合' if all(res) else '有不符项');sys.exit(not all(res))
if __name__=='__main__':main()
