"""新出证流程的有效性: 同时出多份证明, 由未改过的验证程序核对; 改掉树根、换随机数、串用证明都必须被拒。
用法: prove_check.py 显卡 线程数 结果.json 电路..."""
import sys,os,json,subprocess,time,secrets
g,th,out=sys.argv[1:4];CIR=sys.argv[4:];D='/workspace/hetu-poci-claude/r1231';K='7' if 'mlp' in CIR else '';REC=f'/workspace/hetu-poci-claude/r1230/data/rec{K}/0'
class Proc:
    def __init__(s,b,env):s.p=subprocess.Popen(['bash','-c',f'source {D}/zk/env{K}.sh; cd /workspace/hetu-poci-claude/r1230/zk; export HETU_PIN={os.environ.get("PIN","0")}; exec {D}/zk/{b} '+' '.join(CIR)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(out+'.'+b[:4].strip()+'.err','w'),text=True,env={**os.environ,**env});s.log=[]
    def read(s):
        for l in s.p.stdout:
            if l.startswith('@@'):return json.loads(l[2:])
            s.log.append(l)
        raise SystemExit('进程退出')
    def __call__(s,**k):s.p.stdin.write(json.dumps(k)+'\n');s.p.stdin.flush();return s.read()
p=Proc('g11f serve',dict(CUDA_VISIBLE_DEVICES=g,GOMAXPROCS=th));c=Proc('c11 check',dict(CUDA_VISIBLE_DEVICES='',GOMAXPROCS='16'));p.read();c.read();pre=[1000+i for i in range(16)];rows=[]
import re
for i in range(5):
    t=time.time();o=p(op='open',dir=REC,salt=secrets.token_hex(32));assert 'err' not in o,o;t1=time.time();dr=secrets.token_hex(32);p.log.clear();r=p(op='proveall',draw=dr);assert 'err' not in r,r;t2=time.time()
    gpu=[float(x) for l in p.log if 'prover done' in l for x in re.findall(r'took=\S*?m(\d+\.\d+)',l)]
    base={q:dict(circuit=q,draw=dr,proof=r['proofs'][q]['proof'],trace=o['trace'],order=o['order'],resp=o['resp'],pre=pre,p=1984) for q in CIR}
    ok={q:c(**base[q]).get('ok') for q in CIR};bad=0;n=0
    for q in CIR:
        for ch in(dict(trace=o['trace'][:-1]+('0' if o['trace'][-1]!='0' else '1')),dict(draw=secrets.token_hex(32)),dict(proof=base[CIR[(CIR.index(q)+1)%len(CIR)]]['proof'])):
            n+=1;bad+=c(**{**base[q],**ch}).get('ok') is True
    x=dict(open_s=round(t1-t,2),prove_s=round(t2-t1,2),gpu_part_s=round(sum(gpu)/1e3,2),each_ms={q:r['proofs'][q]['ms'] for q in CIR},ok=ok,forged=n,forged_accepted=bad);print(json.dumps(x),flush=True);rows.append(x)
json.dump(rows,open(out,'w'),indent=1);[x.p.stdin.close() for x in(p,c)]
