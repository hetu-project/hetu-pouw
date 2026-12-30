"""真实记录上的绑定测试: 诚实通过, 各种伪造拒绝。用法: bindtest.py 记录目录 层 gu|dn 是否出证(0/1) 结果.json"""
import sys,os,json,time,subprocess,secrets,hashlib,shutil
from bind8 import *
import tests.helpers.preprocess as pre
from tests.helpers.pipeline import MinerPipeline
from pearl_gemm.autotune import get_tuned
from miner_base import block_submission as bs
from miner_base.protocol import bits_to_target
from fp8common import compact,PB,head
t.set_grad_enabled(False);REC=os.path.abspath(sys.argv[1]);L=int(sys.argv[2]);K=sys.argv[3];ZK=sys.argv[4]!='0';FORGE=sys.argv[4]=='2';N,P,W=2048,1984,55296;D='/workspace/hetu-poci-claude';C=['gu','dn','att','atn'] if ZK else []
class Proc:
    def __init__(s,cmd,th):s.p=subprocess.Popen(['bash','-c',f'source {D}/r1230/zk/env.sh; cd {D}/r1231b/zk; '+cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env={**os.environ,'GOMAXPROCS':str(th),'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES']})
    def read(s):
        for l in s.p.stdout:
            if l.startswith('@@'):return json.loads(l[2:])
        raise RuntimeError('exit')
    def __call__(s,**k):s.p.stdin.write(json.dumps(k)+'\n');s.p.stdin.flush();return s.read()
ck=Proc('exec ./c11 check gu dn att atn',16);pr=Proc('exec ./g11 serve att' if not ZK else 'exec ./p11 serve '+' '.join(C),64);ws=time.time();w=Weights([L,(L+1)%32]);ws=time.time()-ws;ck.read();pr.read()
if FORGE:                                                        # 连记录一起改: 第 L 层的 mid/Gate/Up 换成打乱后的值, 与假矩阵自洽
    F=sys.argv[5]+'.rec';shutil.rmtree(F,ignore_errors=True);shutil.copytree(REC,F,symlinks=True);REC=os.path.abspath(F);f=np.memmap(REC+'/trace.bin','<u2','r+');pm_=np.random.default_rng(1).permutation(P);s0=(L*N)*W;blk=np.array(f[s0:s0+P*W]).reshape(P,W);blk[:,H:2*H+2*I]=blk[pm_][:,H:2*H+2*I];f[s0:s0+P*W]=blk.ravel();f.flush();del f
f=np.memmap(REC+'/trace.bin','<u2','r');x=np.stack([f[(L*N+i)*W+H:(L*N+i)*W+2*H+2*I] for i in range(P)]);mid=bf(x[:,:H]).cuda();g=bf(x[:,H:H+I]).cuda();u=bf(x[:,H+I:]).cuda();norm=w.norm[L].cuda()
A=t.nn.functional.rms_norm(mid,(H,),norm,eps=1e-5).contiguous() if K=='gu' else (t.nn.functional.silu(g)*u).contiguous();k=A.shape[1];n=2*I if K=='gu' else H;tiles=(P//4)*(n//64);nb=compact(int(.3*2**256/(tiles*256*k)));cfg=pre.default_config(k,device=Device.HOPPER,tile_cols=64);pre.DEFAULT_PARENT_HEADER=PB
def pipe(l):
    q=w.q[K,l];B=PrequantMatrix(*q).open().cuda();c=pre.preprocess(B,head(0,nb),cfg);return MinerPipeline(c,P,gemm_tune=dict(get_tuned('mixed_gemm',m=P,n=n,k=k),ltile_cols=64)),q
def win(A,l=L,ts=0,ok=lambda r:True):
    p,q=pipe(l);kb=commitment_keys(bytes(head(0,nb).to_bytes()),PB)[1];cb=bs.PrebuiltCommitment(commit_planes(q,kb,cfg.b_hash_id),kb)
    for i in range(ts,ts+4000):
        h=head(i,nb);hb=bytes(h.to_bytes());p.key_a.copy_(t.frombuffer(bytearray(commitment_keys(hb,PB)[0]),dtype=t.uint8));r=p.run(A);t.cuda.synchronize();v=r.winner
        if v is None or not ok(4*v.tile_row):continue
        c,s=p.codes.cpu(),p.scales.cpu();pf=bs.create_proof(bs.OpenedBlockInfo(tuple(range(4*v.tile_row,4*v.tile_row+4)),tuple(range(64*v.tile_column,64*v.tile_column+64)),c,s,None,None,cfg,b_commitment=cb),h,PB)
        if pm.verify_plain_proof_v4(h,pf,None)[0]:pf=pm.PlainProofV4.from_base64(pf.to_base64());return hb,pf,c,s
    raise SystemExit('没有中奖')
salt=secrets.token_hex(32);T0=time.time();root=pr(op='open',dir=REC,salt=salt);assert 'trace' in root,root;root=root['trace'];tree=time.time()-T0;kinds=[1] if K=='gu' else [2,3];claim=(L,K,P,[0]);res=[];tm={}
def attempt(name,want,W_,claim=claim,rowsof=None,leafof=None,trace=root,n=1,l=None):
    hb,pf,c,s=W_;good=0;why={}
    for i in range(n):
        seed=hashlib.sha256(name.encode()+bytes([i])).digest();m=len(claim[3])*P;qs=pick(seed,P);cm=commit_a(c,s,hb,PB);rows=list(pf.values_a.row_indices)+qs
        a=time.time();lv=open_leaves(cm,qs,k);r=pr(op='rows',l=claim[0],kinds=[1] if claim[1]=='gu' else [2,3],toks=[x%P for x in rows])
        assert 'rows' in r,r
        o=dict(zip(rows,r['rows']))
        if rowsof:rowsof(o,rows)
        if leafof:leafof(lv)
        b=time.time()
        try:z=check_bind(ck,w,hb,pf,claim,seed,hashlib.sha256(seed).digest(),lv,o,{0:trace,1:trace});good+=1
        except Bad as e:e=str(e);why[e]=why.get(e,0)+1
        d=time.time()
        if name=='诚实':tm.setdefault('open_s',[]).append(b-a);tm.setdefault('check_s',[]).append(d-b)
    q=dict(case=name,expect=want,passed=f'{good}/{n}',why=why,ok=(good==n if want=='accept' else good==0 if want=='reject' else good<=n*.2));res.append(q);print(json.dumps(q,ensure_ascii=False),flush=True);return z if good==n else None
h=win(A)
if not ZK:attempt('诚实',"accept",h,n=20)
if not ZK:
    def swap(o,rows):y=dict(o[rows[0]]);y['Tok']=(y['Tok']+1)%P;o[rows[0]]=y
    def edit(o,rows):
        import base64
        y=json.loads(json.dumps(o[rows[0]]));kk=str(kinds[0]);d=bytearray(base64.b64decode(y['Data'][kk]));d[0]^=1;y['Data'][kk]=base64.b64encode(bytes(d)).decode();o[rows[0]]=y
    def leafbad(lv):lv[0][0]['Data']=bytes([lv[0][0]['Data'][0]^1])+lv[0][0]['Data'][1:]
    def leafswap(lv):lv[0][0],lv[0][1]=lv[0][1],lv[0][0]
    R=A[t.randperm(P,device='cuda')].contiguous();attempt('随机矩阵中奖, 冒充这份记录','reject',win(t.randn_like(A.float()).mul(A.float().std()).bfloat16().contiguous(),ts=5000),n=8)
    attempt('记录的行打乱顺序后中奖','reject',win(R,ts=9000),n=8)
    def part(fr,ts):
        X=A.clone();bad=t.randperm(P//4)[:int(P//4*fr)];r=(bad[:,None]*4+t.arange(4)).view(-1).cuda();X[r]=t.randn(len(r),k,device='cuda').mul(A.float().std()).bfloat16();b=set(bad.tolist());return win(X,ts=ts,ok=lambda q:q//4 not in b)
    attempt('只有中奖附近是真的, 其余 95% 随机','reject',part(.95,13000),n=8);attempt('掺 50% 随机行','rate',part(.5,17000),n=40)
    attempt('冒充别的层','reject',h,claim=((L+1)%32,K,P,[0]),n=2);attempt('另一层权重的中奖, 冒充本层','reject',win(A,l=(L+1)%32,ts=21000),n=2);attempt('虚报批次大小','reject',h,claim=(L,K,P,[0,1]),n=2)
    attempt('打开时换行号','reject',h,rowsof=swap,n=2);attempt('改动记录行 1 位','reject',h,rowsof=edit,n=2);attempt('改动抽奖矩阵叶子 1 位','reject',h,leafof=leafbad,n=2);attempt('调换叶子','reject',h,leafof=leafswap,n=2);attempt('缺行','reject',h,rowsof=lambda o,rows:o.pop(rows[5]),n=2);attempt('换一份记录根','reject',h,trace=root[:-1]+('0' if root[-1]!='0' else '1'),n=2)
out=dict(layer=L,kind=K,cases=res,tree_s=round(tree,1),**({q+'_median':round(float(np.median(v)),3) for q,v in tm.items()}),first_check_s=round(tm['check_s'][0],3) if tm else None,weights_load_s=round(ws,1))
if ZK:                                                            # 必查位置: 指定层和词的零知识证明
    zs,cs=attempt('记录和矩阵一起造假: 行比对' if FORGE else '诚实',"accept",h,n=1);out['zk']=[]
    for s_,at in zs:
        for c in cs:
            dr=secrets.token_hex(32);a=time.time();p=pr(op='prove',circuit=c,draw=dr,at=at);b=time.time()
            if 'proof' not in p:q=dict(circuit=c,at=at,ok=False,why=p.get('err'));out['zk'].append(q);print(q,flush=True);continue
            g=ck(circuit=c,draw=dr,at=at,proof=p['proof'],trace=root);e=ck(circuit=c,draw=dr,at=(at[0],(at[1]+1)%P),proof=p['proof'],trace=root);q=dict(circuit=c,at=at,ok=g.get('ok'),other_position_rejected=e.get('ok') is not True,cpu_prove_s=round(b-a,1));out['zk'].append(q);print(q,flush=True)
out['all_ok']=all(r['ok'] for r in res) and (any(not z['ok'] for z in out['zk']) if FORGE else all(z['ok'] and z['other_position_rejected'] for z in out.get('zk',[])));shutil.rmtree(REC) if FORGE else None;json.dump(out,open(sys.argv[5],'w'),indent=1,ensure_ascii=False);print({k:v for k,v in out.items() if k not in('cases','zk')});ck.p.stdin.close();pr.p.stdin.close()
