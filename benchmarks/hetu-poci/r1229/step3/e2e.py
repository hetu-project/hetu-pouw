"""单机全流程: 真实推理 -> 真实挖矿出块 (Pearl 凭证 + VRF) -> 登记 -> 抽查 -> 重放 -> 承诺 -> 再抽 -> 真零知识证明 -> 独立验证进程 -> 发奖/罚没。
链是单进程内的状态机, 没有网络、没有多节点共识。用法: e2e.py 工作目录 题库.json 结果.json"""
import sys,os,json,subprocess,hashlib,hmac,time,threading
R='/workspace/hetu-poci-claude';sys.path.insert(0,R+'/step9');W,QF,OUT=[os.path.abspath(p) for p in sys.argv[1:4]];os.makedirs(W,exist_ok=True)
import pearl_mining as pm,vrf
SEED=int(os.environ['SEED']);GP=os.environ['GPU'];TH=os.environ.get('TH','32')
from rules import Chain,Reject,need,H,prefix,leaf,node,tree,path
CIR=('gu','dn','att','atn','out');AUD,NB=8,4;T0=time.time();log=lambda *a:print(f'[{time.time()-T0:6.1f}s]',*a,flush=True)
class Proc:
    def __init__(s,name,cmd,env={}):
        s.name,s.mu=name,threading.Lock();s.p=subprocess.Popen(['bash','-c',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(f'{W}/{name}.err','w'),text=True,env={**os.environ,**env})
    def read(s):
        for l in s.p.stdout:
            if l.startswith('@@'):return json.loads(l[2:])
        raise RuntimeError(s.name+' 进程退出')
    def __call__(s,**k):
        with s.mu:s.p.stdin.write(json.dumps(k)+'\n');s.p.stdin.flush();return s.read()
go=f'cd {R}/r1229/step3/zk; source env.sh; '
miner=Proc('miner',f'cd /workspace/hetu-r31; source src/runtime.sh; export PYTHONPATH=$PWD/r37/marked/src:$PYTHONPATH; set +e; exec python /workspace/hetu-poci-claude/r1229/step4/miner.py {R}/step7/win.py {R}/step8/data7 {QF}',{'CUDA_VISIBLE_DEVICES':GP})
m8=Proc('m8',f'exec {R}/fp8/venv/bin/python {R}/r1229/step3/miner8.py {R}/r1229/step3/data {QF}',{'CUDA_VISIBLE_DEVICES':GP});prover=Proc('prover',go+f'exec ./gpu9 serve in {" ".join(CIR)}',{'CUDA_VISIBLE_DEVICES':GP,'GOMAXPROCS':TH});checker=Proc('checker',go+f'exec ./cpu9 check in {" ".join(CIR)}',{'CUDA_VISIBLE_DEVICES':'','GOMAXPROCS':'32'});finger=Proc('finger',go+'exec ./cpu9 finger x',{'GOMAXPROCS':'8'})
for p in (finger,miner,m8,checker,prover):p.read();log(p.name,'就绪')
hx=lambda b:b.hex()
class Net(Chain):
    REPLY=6
    def __init__(s,names,nbits):
        super().__init__(audits=AUD,stake=5);s.sk={m:H('sk',m,SEED) for m in names};s.pk={m:vrf.key(k)[1] for m,k in s.sk.items()};s.nbits=nbits;s.ts=0;s.base={};s.burn=0
        s.blocks[s.h]=s.prev=H('genesis','hetu-e2e',SEED);s.stat=dict(blocks=0,vrf_bad=0)
    # --- 出块: 验 VRF, 验 Pearl 凭证, 凭证的区块头必须绑定上一个随机数和这份 VRF 证明
    def new_block(s,who,pi,header,ticket):
        need(who in s.pk,'出块人没有登记');y=vrf.verify(s.pk[who],H('alpha',s.prev,s.h+1),pi);need(y is not None,'VRF 证明无效');h=pm.IncompleteBlockHeader.from_bytes(bytes.fromhex(header))
        need(bytes(h.prev_block)==s.prev and bytes(h.merkle_root)==H('body',who,pi) and h.nbits==s.nbits and h.timestamp>s.ts,'区块头不对');need(pm.verify_plain_proof_v2(h,pm.PlainProof.from_base64(ticket),None)[0],'中奖凭证无效')
        s.h+=1;s.ts=h.timestamp;s.prev=s.blocks[s.h]=H('beacon',s.prev,y,hashlib.sha256((header+ticket).encode()).digest());s.base[who]=s.base.get(who,0)+1;s.stat['blocks']+=1
    def commit(s,key,roots):
        r=s.reg[key];need('c' not in r,'已经承诺过');need(set(roots)==set(s.slots(key)),'承诺的推理不对');r['roots'],r['c']=dict(roots),s.h
    def slots(s,key):return [p//512 for p in s.audits(key)]
    def draws(s,key):r=s.reg[key];b=s.beacon(r['c']+s.DELAY);return [hx(H('draw',b,*key,i)) for i in range(s.q)]
    def answer_zk(s,key,i,slot,order,resp,sib,proofs):         # 公开量由链上数据拼出, 矿工只交证明
        r=s.reg[key];need(r['state']=='open','已结束');need(s.h<=r['at']+s.DELAY+s.REPLY,'超时');need(slot==s.slots(key)[i],'不是被抽中的那次推理')
        x=leaf(slot,bytes.fromhex(order),bytes.fromhex(resp),512)
        for k,y in enumerate(sib):x=node(y,x) if slot>>k&1 else node(x,y)
        need(x==r['root'],'和登记的根对不上');pre=list(prefix(s.beacon(key[1]),key[0],slot))
        for c in ('in',)+CIR:
            v=checker(circuit=c,draw=s.draws(key)[i],proof=proofs.get(c,''),trace=r['roots'][slot],order=order,resp=resp,pre=pre,p=448);STAT.setdefault('verify_us',[]).append(v.get('verify_us',0));need(v.get('ok') is True,f'{c} 证明不通过: '+str(v.get('why') or v.get('err'))[:50])
        r['ok'].add(i)
    def settle(s,key):
        o=super().settle(key)
        if o=='slashed':s.burn+=s.reg[key]['stake']
        return o
STAT={};names=['A','B','half','copy','fake','silent','swap'];LABEL=dict(A='诚实矿工 A',B='诚实矿工 B',half='Down 只算一半输入',copy='抄 A 的记录',fake='换掉回复内容',silent='抽中后不交证明',swap='承诺后换数据')
first=miner(op='mine',prev='00'*32,root='00'*32,ts=1);c=Net(names,first['nbits']);res=dict(proofs={},blocks=[])
def block(n=1):
    for _ in range(n):
        who=names[c.h%2];pi=vrf.prove(c.sk[who],H('alpha',c.prev,c.h+1));r=miner(op='mine',prev=hx(c.prev),root=hx(H('body',who,pi)),ts=c.ts+1);need('err' not in r,str(r));t=time.time()
        for bad in ((who,pi[:-1]+bytes([pi[-1]^1]),r['header'],r['ticket']),(names[1-c.h%2],pi,r['header'],r['ticket']),(who,pi,first['header'],first['ticket'])):
            try:c.new_block(*bad);res['bad_block_accepted']=res.get('bad_block_accepted',0)+1
            except Reject:res['bad_block_rejected']=res.get('bad_block_rejected',0)+1
        c.new_block(who,pi,r['header'],r['ticket']);res['blocks'].append(dict(draws=r['draws'],mine_ms=r['ms'],check_ms=round((time.time()-t)*250)));log(f'出块 高度 {c.h} 出块人 {who} 抽奖 {r["draws"]} 次')
model=checker(op='roots');log('验证者自己算出的模型根',model['model'][:16],'首尾根',model['ends'][:16])
block(2);h0=c.h;M={}
def salt(who,slot):return hmac.new(c.sk[who],f'salt/{h0}/{slot}'.encode(),hashlib.sha256).hexdigest()
for n,who in enumerate(names):                                 # 推理 + 登记
    d=f'{W}/{who}';pre=[list(prefix(c.beacon(h0),who,s)) for s in range(NB)];m=M[who]=dict(dir=d,pre=pre,base=0 if n<2 else 4,mode='half' if who=='half' else '');src=d
    if who=='copy':m['dir']=d=M['A']['dir'];m['pre'],m['base']=M['A']['pre'],M['A']['base']
    else:
        r=m8(op='infer',pre=pre,base=m['base'],mode=m['mode'],dir=d);need('err' not in r,str(r));m['digest']=r['digest'];res.setdefault('infer_ms',[]).append(r['infer_ms']);res['mined']=r['mined'];res.setdefault('text',{})[who]=r['text'][0]
    if who=='fake':
        import numpy as np
        for s in range(NB):x=np.fromfile(f'{d}/{s}/ids.bin','<u4');x[448:]=np.random.default_rng(s).integers(1000,100000,65);x.tofile(f'{d}/{s}/ids.bin')
    m['fp']=[finger(op='f',dir=f'{d}/{s}',salt=salt(who,s)) for s in range(NB)];m['tree']=tree([leaf(s,bytes.fromhex(f['order']),bytes.fromhex(f['resp']),512) for s,f in enumerate(m['fp'])]);m['key']=c.register(who,h0,m['tree'][-1][0],NB,5);log(LABEL[who],'登记, 根',hx(m['tree'][-1][0][0])[:16])
try:c.register('A',h0,M['A']['tree'][-1][0],NB,5);res['double_register']='漏过'
except Reject as e:res['double_register']='拒绝: '+str(e)
block(2)
for who in names:                                              # 只重放被抽中的, 然后承诺
    m=M[who];m['rec']=sorted(set(c.slots(m['key'])))
    if who=='silent':continue
    if who!='copy':
        r=m8(op='replay',pre=m['pre'],base=m['base'],mode=m['mode'],dir=m['dir'],rec=m['rec'] if who!='A' else list(range(NB)));need('err' not in r,str(r));m['same']=r['digest']==m['digest'];need(m['same'],'重放不一致')
    ro={}
    for s in m['rec']:
        o=prover(op='open',dir=f"{m['dir']}/{s}",salt=salt(who+'x' if who=='swap' else who,s) if who!='swap' else hashlib.sha256(b'other').hexdigest());need('err' not in o,str(o));ro[s]=o['trace'];STAT.setdefault('tree_ms',[]).append(o['ms'])
    c.commit(m['key'],ro);log(LABEL[who],'重放逐位一致' if 'same' in m else '沿用 A 的数据','承诺',m['rec'])
block(2);good={}
for who in names:                                              # 出证 + 验证
    m=M[who];key=m['key'];m['why']='不交证明';
    if who=='silent':continue
    sl,dr=c.slots(key),c.draws(key);cur=None
    for i in sorted(range(AUD),key=lambda i:sl[i]):
        s=sl[i];pf={}
        if cur!=s:prover(op='open',dir=f"{m['dir']}/{s}",salt=salt(who,s));cur=s
        for q in ('in',)+CIR:
            p=prover(op='prove',circuit=q,draw=dr[i])
            if 'proof' in p:pf[q]=p['proof'];STAT.setdefault('prove_'+q,[]).append(p['ms'])
            else:m['noproof']=f'第 {i} 次抽查 {q} 出不了证明';break
        try:c.answer_zk(key,i,s,m['fp'][s]['order'],m['fp'][s]['resp'],path(m['tree'],s),pf);m['why']='';log(LABEL[who],f'抽查 {i}: 6 份证明通过');good[who,i]=(s,pf)
        except Reject as e:m['why']=m.get('noproof') or str(e);log(LABEL[who],f'抽查 {i}:',m['why']);break
# 拿 A 的有效证明去答 B 的抽查 / 答 A 自己的另一次抽查
x=0;t=0
for i in range(AUD):
    for who,k in (('B',i),('A',(i+1)%AUD)):
        if ('A',i) not in good:continue
        t+=1;s=c.slots(M[who]['key'])[k];f=M[who]['fp'][s]
        try:
            c.reg[M[who]['key']]['ok'];c.answer_zk(M[who]['key'],k,s,f['order'],f['resp'],path(M[who]['tree'],s),good['A',i][1]);x+=1
        except Reject:pass
res['reused_proof']=dict(tried=t,accepted=x)
late=None
for who in names:
    if len(c.reg[M[who]['key']]['ok'])==AUD:c.settle(M[who]['key'])
while any(r['state']=='open' for r in c.reg.values()):
    block(1)
    for who in names:
        if c.reg[M[who]['key']]['state']=='open':
            try:c.settle(M[who]['key'])
            except Reject:pass
try:c.settle(M['A']['key']);res['double_claim']='漏过'
except Reject as e:res['double_claim']='拒绝: '+str(e)
c.split();res['result']={LABEL[w]:dict(state=c.reg[M[w]['key']]['state'],audits_ok=len(c.reg[M[w]['key']]['ok']),reward=c.bal.get(w,0),why=M[w]['why']) for w in names};res['burn'],res['base_blocks']=c.burn,c.base
md=lambda v:sorted(v)[len(v)//2];res['ms']={k:dict(median=md(v),max=max(v),n=len(v)) for k,v in STAT.items()};res['height']=c.h;res['seconds']=time.time()-T0
want={w:'paid' if w in 'AB' else 'slashed' for w in names};res['all_as_expected']=all(c.reg[M[w]['key']]['state']==want[w] for w in names) and x==0 and not res.get('bad_block_accepted') and res['double_claim'][0]=='拒'==res['double_register'][0]
json.dump(res,open(OUT,'w'),indent=1,ensure_ascii=False);print(json.dumps(res,indent=1,ensure_ascii=False))
for p in (miner,m8,prover,checker,finger):p.p.stdin.close()
