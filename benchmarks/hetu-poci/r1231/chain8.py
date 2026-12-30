"""链上规则 (单进程状态机): FP8 推理出块 -> 登记 -> 随机数选行 -> 承诺 -> 随机数选证明位置 -> 绑定通过才发出块奖。"""
import sys,hashlib;sys.path.insert(0,'/workspace/hetu-poci-claude/step9')
from bind8 import *
import vrf
from rules import Chain,Reject,H as SH,prefix,leaf,node,tree,path
P_=1984;hx=lambda b:b.hex()
def must(c,w):
    if not c:raise Reject(w)
def genesis(seed):return bytes(pm.BlockHeader(pm.IncompleteBlockHeader(version=1,prev_block=b'\0'*32,merkle_root=SH('genesis',seed),timestamp=1,nbits=0x207fffff),SH('genesis','hetu-e2e8',seed)).to_bytes())
body=lambda who,pi,h0,g:SH('body',who,pi,h0,g)                     # 区块头事先写死: 谁、哪个名额组。中奖后不能改
class Net8(Chain):
    REPLY=8;MISS=20;G=4                                               # 中奖后最迟多少块内登记
    def __init__(s,names,nbits,seed,audits=8,ck=None,weights=None):
        super().__init__(audits=audits,stake=5);s.sk={m:SH('sk',m,seed) for m in names};s.pk={m:vrf.key(k)[1] for m,k in s.sk.items()};s.nbits=nbits;s.ts=1;s.ck,s.w=ck,weights;s.par=genesis(seed);s.blocks[s.h]=s.prev=SH('genesis','hetu-e2e8',seed);s.wins={};s.burn=0;s.mstake={m:5 for m in names}
    def new_block(s,who,pi,header,ticket,h0,g,layer,kind):
        must(who in s.pk and s.mstake[who]>0,'出块人没有登记或没有质押');y=vrf.verify(s.pk[who],SH('alpha',s.prev,s.h+1),pi);must(y is not None,'VRF 证明无效');h=pm.IncompleteBlockHeader.from_bytes(bytes.fromhex(header));must(h0<=s.h<=h0+s.WINDOW,'随机数过期');must((who,h0,g) not in {(x['who'],x['h0'],x['g']) for x in s.wins.values()},'这组推理已经中过奖')
        must(bytes(h.prev_block)==bytes(pm.BlockHeader.from_bytes(s.par).block_hash()) and bytes(h.merkle_root)==body(who,pi,h0,g) and h.nbits==s.nbits and h.timestamp>s.ts,'区块头不对')
        try:pf=pm.PlainProofV4.from_base64(ticket)
        except Exception:raise Reject('凭证格式不对')
        must(bytes(pf.ancestor_header.to_bytes())==s.par,'权重侧没有用父块');must(pm.verify_plain_proof_v4(h,pf,None)[0],'中奖凭证无效')
        q=parse(pf);must(0<=layer<32 and kind in('gu','dn') and [q.vb.root,q.sb.root]==s.w.roots(kind,layer,commitment_keys(bytes.fromhex(header),s.par)[1]),'权重不是登记的那份')
        s.h+=1;s.ts=h.timestamp;s.prev=s.blocks[s.h]=SH('beacon',s.prev,y,hashlib.sha256((header+ticket).encode()).digest());s.par=bytes(pm.BlockHeader(h,s.prev).to_bytes());s.wins[s.h]=dict(who=who,h0=h0,g=g,layer=layer,kind=kind,header=header,ticket=ticket,state='locked');return s.h
    def slots(s,key):return [p//2048 for p in s.audits(key)]
    def won(s,key):return [h for h,x in s.wins.items() if (x['who'],x['h0'])==key]
    def win_rows(s,key,h):r=s.reg[key];q=parse(pm.PlainProofV4.from_base64(s.wins[h]['ticket']));return q.win,pick(SH('rows',s.beacon(r['at']+s.DELAY),h),s.G*P_)
    def must_commit(s,key):                                       # 要承诺的记录: 被抽中的 + 中奖行和随机行所在的
        o=set(s.slots(key))
        for h in s.won(key):a,b=s.win_rows(key,h);o|={s.G*s.wins[h]['g']+r//P_ for r in a+b}
        return o
    def commit(s,key,roots):r=s.reg[key];must('c' not in r,'已经承诺过');must(set(roots)==s.must_commit(key),'承诺的推理不对');r['roots'],r['c']=dict(roots),s.h
    def draws(s,key):b=s.beacon(s.reg[key]['c']+s.DELAY);return [hx(SH('draw',b,*key,i)) for i in range(s.q)]
    def win_draw(s,key,h,i,c):return hx(SH('windraw',s.beacon(s.reg[key]['c']+s.DELAY),h,i,c))
    def check_rows(s,key,h,leaves,rows):
        r,x=s.reg[key],s.wins[h];must((x['who'],x['h0'])==key and x['state']=='locked','不是这份登记的中奖');must('c' in r and s.G*(x['g']+1)<=r['n'],'中奖的推理没有登记');pf=pm.PlainProofV4.from_base64(x['ticket'])
        try:return check_bind(s.ck,s.w,bytes.fromhex(x['header']),pf,(x['layer'],x['kind'],P_,[s.G*x['g']+b for b in range(s.G)]),SH('rows',s.beacon(r['at']+s.DELAY),h),SH('zk',s.beacon(r['c']+s.DELAY),h),leaves,rows,r['roots'])
        except Bad as e:raise Reject(str(e))
    def bind(s,key,h,leaves,rows,proofs):                         # proofs[i][电路]; 位置由规则定, 矿工不能选
        r=s.reg[key];must(r['state']=='open' and s.h<=r['at']+s.DELAY+s.REPLY,'超时');zs,cs=s.check_rows(key,h,leaves,rows);must(len(proofs)==len(zs),'证明数量不对')
        for i,((slot,at),pf) in enumerate(zip(zs,proofs)):
            for c in cs:v=s.ck(circuit=c,draw=s.win_draw(key,h,i,c),at=at,proof=pf.get(c,''),trace=r['roots'][slot]);must(v.get('ok') is True,f'中奖行 {i} 的 {c} 证明不通过')
        s.wins[h]['state']='bound'
    def answer_zk(s,key,i,slot,order,resp,sib,proofs):
        r=s.reg[key];must(r['state']=='open','已结束');must(s.h<=r['at']+s.DELAY+s.REPLY,'超时');must(slot==s.slots(key)[i],'不是被抽中的那次推理');x=leaf(slot,bytes.fromhex(order),bytes.fromhex(resp),2048)
        for k,y in enumerate(sib):x=node(y,x) if slot>>k&1 else node(x,y)
        must(x==r['root'],'和登记的根对不上');pre=list(prefix(s.beacon(key[1]),key[0],slot))
        for c in('in','gu','dn','att','atn','out'):v=s.ck(circuit=c,draw=s.draws(key)[i],proof=proofs.get(c,''),trace=r['roots'][slot],order=order,resp=resp,pre=pre,p=P_);must(v.get('ok') is True,f'{c} 证明不通过: '+str(v.get('why') or v.get('err'))[:50])
        r['ok'].add(i)
    def settle(s,key):                                            # 中奖没绑定上, 整份登记算作弊
        r=s.reg[key];must(r['state']=='open','已经领过奖');w=s.won(key);good=len(r['ok'])==s.q and all(s.wins[h]['state']=='bound' for h in w);must(good or s.h>r['at']+s.DELAY+s.REPLY,'还没到期');r['state']='paid' if good else 'slashed'
        for h in w:s.wins[h]['state']='paid' if good else 'void'
        if good:s.paid|={(key,x) for x in range(r['n'])}
        else:s.burn+=r['stake']
        return r['state']
    def expire(s):                                                # 中奖后不登记: 出块奖作废, 没收出块质押
        for h,x in s.wins.items():
            if x['state']=='locked' and (x['who'],x['h0']) not in s.reg and s.h>h+s.MISS:x['state']='void';s.burn+=s.mstake[x['who']];s.mstake[x['who']]=0
