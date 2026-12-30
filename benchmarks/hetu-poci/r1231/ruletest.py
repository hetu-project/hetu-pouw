"""链上规则测试 (不跑整模型): 用真实推理记录里的矩阵抽奖, 走 出块->登记->承诺->绑定->结算。每组 1 条推理, 不含 8 次普通抽查。
用法: ruletest.py 记录目录 层 gu|dn 结果.json"""
import sys,os
sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],sys.argv[3],'lib',sys.argv[4]]
src=open('bindtest.py').read();exec(src[:src.index('def attempt(')].replace("ZK=sys.argv[4]!='0'","ZK=True").replace("FORGE=sys.argv[4]=='2'","FORGE=False"))
from chain8 import *
import base64
Net8.G=1;names=['A','noreg','late','ghost'];c=Net8(names,nb,7,audits=0,ck=ck,weights=w);out=dict(layer=L,kind=K,cases=[])
def case(name,want,f):
    a=time.time()
    try:f();got,why='accept',''
    except Reject as e:got,why='reject',str(e)
    out['cases'].append(dict(case=name,expect=want,got=got,why=why,ok=got==want,s=round(time.time()-a,3)));print(json.dumps(out['cases'][-1],ensure_ascii=False),flush=True)
q=w.q[K,L];BB=PrequantMatrix(*q).open().cuda()
def mine(who,h0,g,X=A):
    pi=vrf.prove(c.sk[who],SH('alpha',c.prev,c.h+1));pre.DEFAULT_PARENT_HEADER=c.par
    mk=lambda ts:pm.IncompleteBlockHeader(version=1,prev_block=bytes(pm.BlockHeader.from_bytes(c.par).block_hash()),merkle_root=body(who,pi,h0,g),timestamp=c.ts+1+ts,nbits=nb)
    p=MinerPipeline(pre.preprocess(BB,mk(0),cfg),P,gemm_tune=dict(get_tuned('mixed_gemm',m=P,n=n,k=k),ltile_cols=64))
    kb=commitment_keys(bytes(mk(0).to_bytes()),c.par)[1];cb=bs.PrebuiltCommitment(commit_planes(q,kb,cfg.b_hash_id),kb)
    for i in range(4000):
        h=mk(i);hb=bytes(h.to_bytes());p.key_a.copy_(t.frombuffer(bytearray(commitment_keys(hb,c.par)[0]),dtype=t.uint8));r=p.run(X);t.cuda.synchronize();v=r.winner
        if v is None:continue
        co,sc=p.codes.cpu(),p.scales.cpu();pf=bs.create_proof(bs.OpenedBlockInfo(tuple(range(4*v.tile_row,4*v.tile_row+4)),tuple(range(64*v.tile_column,64*v.tile_column+64)),co,sc,None,None,cfg,b_commitment=cb),h,c.par)
        return dict(a=[who,pi,hb.hex(),pf.to_base64(),h0,g,L,K],codes=co,scales=sc,par=c.par)
    raise SystemExit('没有中奖')
h0=c.h;fail=lambda x,i,v:(lambda:c.new_block(*(x['a'][:i]+[v]+x['a'][i+1:])))
x=mine('A',h0,0);a=x['a'];case('换出块人','reject',fail(x,0,'late'));case('换名额组号','reject',fail(x,5,1));case('虚报层号','reject',fail(x,6,(L+1)%32));case('降低难度','reject',fail(x,2,a[2][:-8]+'ffff7f20'));case('VRF 改 1 位','reject',fail(x,1,a[1][:-1]+bytes([a[1][-1]^1])));case('凭证乱码','reject',fail(x,3,'AAAA'))
b1=bytearray(base64.b64decode(a[3]));b1[len(b1)//2]^=1;case('凭证改 1 字节','reject',fail(x,3,base64.b64encode(bytes(b1)).decode()))
case('诚实出块','accept',lambda:c.new_block(*a));wA=c.h;case('同一凭证再出一块','reject',lambda:c.new_block(*a))
y=mine('A',h0,0);case('同一组推理第二次中奖','reject',lambda:c.new_block(*y['a']))
z=mine('ghost',h0,0,t.randn_like(A.float()).mul(A.float().std()).bfloat16().contiguous());case('随机矩阵出块 (出块时查不出, 奖励锁定)','accept',lambda:c.new_block(*z['a']));wG=c.h
z2=mine('noreg',h0,0);case('出块后不登记 (先接受, 奖励锁定)','accept',lambda:c.new_block(*z2['a']));wN=c.h
z3=mine('late',h0,0);c.new_block(*z3['a']);wL=c.h
root1=lambda who:c.register(who,h0,SH('r',who),1,5);keys={v:root1(v) for v in('A','ghost','late')}
def tick(m):                                                      # 只推进高度, 不测出块
    for _ in range(m):c.h+=1;c.prev=c.blocks[c.h]=SH('tick',c.prev)
tick(3);case('承诺时漏掉中奖的推理','reject',lambda:c.commit(keys['A'],{}))
for v in keys:c.commit(keys[v],{0:root})
tick(3)
def rowsof(who,h,x,leaf_x=None):
    aa,bb=c.win_rows(keys[who],h);cm=commit_a(x['codes'],x['scales'],bytes.fromhex(x['a'][2]),x['par']);lv=open_leaves(cm,bb,k);o=pr(op='rows',l=L,kinds=kinds,toks=[r%P for r in aa+bb]);assert 'rows' in o,o;return lv,dict(zip(aa+bb,o['rows']))
def proofs(who,h,lv,rows):
    zs,cs=c.check_rows(keys[who],h,lv,rows);o=[]
    for i,(s_,at) in enumerate(zs):
        d={}
        for q_ in cs:p=pr(op='prove',circuit=q_,draw=c.win_draw(keys[who],h,i,q_),at=at);assert 'proof' in p,(q_,p);d[q_]=p['proof']
        o.append(d)
    return o
a0=time.time();lv,rw=rowsof('A',wA,x);pf=proofs('A',wA,lv,rw);out['bind_prove_s']=round(time.time()-a0,1);out['proofs']=sum(len(d) for d in pf);out['proof_bytes']=sum(len(bytes.fromhex(v)) for d in pf for v in d.values())
B_=lambda q_:(lambda:c.bind(keys['A'],wA,lv,rw,q_));case('绑定少交一行证明','reject',B_(pf[:-1]));case('绑定证明换位置','reject',B_(pf[1:]+pf[:1]));case('绑定缺一个电路','reject',B_([{q_:v for q_,v in d.items() if q_!='att'} for d in pf]));case('没绑定就想结算','reject',lambda:c.settle(keys['A']));case('诚实绑定','accept',B_(pf));case('重复绑定','reject',B_(pf))
def gh():lv,rw=rowsof('ghost',wG,z);c.check_rows(keys['ghost'],wG,lv,rw)
case('随机矩阵的中奖去绑定真推理','reject',gh);case('拿 A 的中奖去别人名下绑定','reject',lambda:c.check_rows(keys['late'],wA,lv,rw))
c.settle(keys['A']);tick(12);lv3,rw3=rowsof('late',wL,z3);case('过期才绑定','reject',lambda:c.bind(keys['late'],wL,lv3,rw3,pf));c.settle(keys['ghost']);c.settle(keys['late']);tick(12);c.expire()
out['wins']={v:c.wins[h]['state'] for v,h in(('A',wA),('ghost',wG),('late',wL),('noreg',wN))};out['stake_noreg']=c.mstake['noreg'];out['burn']=c.burn
out['all_ok']=all(r['ok'] for r in out['cases']) and out['wins']==dict(A='paid',ghost='void',late='void',noreg='void') and out['stake_noreg']==0;json.dump(out,open(sys.argv[5],'w'),indent=1,ensure_ascii=False);print({v:q_ for v,q_ in out.items() if v!='cases'});ck.p.stdin.close();pr.p.stdin.close()
