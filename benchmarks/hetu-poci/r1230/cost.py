"""抽查成本: 8 次抽查落在 8 个不同批次的 8 条记录上 (真实情况)。每条单独重放、建树一次、出 6 份证明, 并由独立验证进程核对。
用法: cost.py 显卡 线程数 结果.json fp8|mixed"""
import sys,os,json,subprocess,time,secrets,shutil
sys.path.insert(0,'/workspace/hetu-r31/src');import nvenergy as nv
g,th,out=int(sys.argv[1]),sys.argv[2],sys.argv[3];R='/workspace/hetu-poci-claude';D=R+'/r1230';W=D+'/run/cost'+str(g);K=sys.argv[4];CIR=['in']+(['gu','dn'] if K=='fp8' else ['mlp'])+['att','atn','out'];os.makedirs(W,exist_ok=True)
class Proc:
    def __init__(s,n,cmd,env):s.n=n;s.p=subprocess.Popen(['bash','-c',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(f'{out}.{n}.err','w'),text=True,env={**os.environ,**env})
    def read(s):
        for l in s.p.stdout:
            if l.startswith('@@'):return json.loads(l[2:])
        raise SystemExit(s.n+' 退出')
    def __call__(s,**k):s.p.stdin.write(json.dumps(k)+'\n');s.p.stdin.flush();r=s.read();assert 'err' not in r,(s.n,r);return r
go=f'cd {D}/zk; source '+('env.sh' if K=='fp8' else 'env7.sh')+'; ';G=str(g)
m=Proc('m8',f'exec {R}/fp8/venv/bin/python {D}/miner8.py {D}/data/base {R}/data/gsm8k.json' if K=='fp8' else f'cd /workspace/hetu-r31; source src/runtime.sh; export PYTHONPATH=$PWD/r37/marked/src:$PYTHONPATH; set +e; exec python {D}/miner7.py {R}/step7/win.py {D}/data/base7 {R}/data/gsm8k.json',dict(CUDA_VISIBLE_DEVICES=G,SEED='1',FRAC='0.5'))
p=Proc('prover',go+'exec ./g11 serve '+' '.join(CIR),dict(CUDA_VISIBLE_DEVICES=G,GOMAXPROCS=th));c=Proc('checker',go+'exec ./c11 check '+' '.join(CIR),dict(CUDA_VISIBLE_DEVICES='',GOMAXPROCS='16'))
for x in(m,p,c):x.read()
rows=[]
def clock():return time.time(),nv.energy_mj(g)/1e6
for i in range(9):                                   # 第 0 条预热, 不计入
    pre=[[1000+97*i+17*b+j for j in range(16)] for b in range(4)];d=f'{W}/{i}';b=i%4;m(op='infer',pre=pre,base=4*i,dir=d)
    a=[clock()];m(op='replay',pre=pre,base=4*i,dir=d,rec=[b]);a.append(clock());o=p(op='open',dir=f'{d}/{b}',salt=secrets.token_hex(32));a.append(clock());dr=secrets.token_hex(32);pf={q:p(op='prove',circuit=q,draw=dr) for q in CIR};a.append(clock())
    ok=all(c(circuit=q,draw=dr,proof=pf[q]['proof'],trace=o['trace'],order=o['order'],resp=o['resp'],pre=pre[b],p=1984).get('ok') is True for q in CIR)
    r=dict(i=i,ok=ok,s=[round(y[0]-x[0],2) for x,y in zip(a,a[1:])],kj=[round(y[1]-x[1],3) for x,y in zip(a,a[1:])],prove_ms={q:pf[q]['ms'] for q in CIR});print(r,flush=True);rows.append(r);shutil.rmtree(d)
q=rows[1:];res=dict(threads=int(th),all_ok=all(r['ok'] for r in rows),total_s=sum(sum(r['s']) for r in q),total_kj=sum(sum(r['kj']) for r in q),phase_s=[sum(r['s'][k] for r in q) for k in range(3)],phase_kj=[sum(r['kj'][k] for r in q) for k in range(3)],rows=rows)
json.dump(res,open(out,'w'),indent=1);print({k:v for k,v in res.items() if k!='rows'});[x.p.stdin.close() for x in(m,p,c)]
