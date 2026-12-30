"""建树成本: 常驻出证进程里连续建树 1+8 次 (第 1 次预热不计), 记时间和整卡电量; 再用这棵树出 3 份证明, 由独立进程验证, 并确认改掉树根后被拒。
用法: tree_cost.py 显卡 线程数 结果.json [cpu]"""
import sys,os,json,subprocess,time,secrets
sys.path.insert(0,'/workspace/hetu-r31/src');import nvenergy as nv
g,th,out=int(sys.argv[1]),sys.argv[2],sys.argv[3];cpu=len(sys.argv)>4;D='/workspace/hetu-poci-claude/r1231';REC='/workspace/hetu-poci-claude/r1230/data/rec/0';CIR=['in','att','out']
class Proc:
    def __init__(s,b,env):s.p=subprocess.Popen(['bash','-c',f'source {D}/zk/env.sh; cd /workspace/hetu-poci-claude/r1230/zk; exec {D}/zk/{b} '+' '.join(CIR)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(out+'.'+b[:3]+'.err','w'),text=True,env={**os.environ,**env})
    def read(s):
        for l in s.p.stdout:
            if l.startswith('@@'):return json.loads(l[2:])
        raise SystemExit('进程退出')
    def __call__(s,**k):s.p.stdin.write(json.dumps(k)+'\n');s.p.stdin.flush();return s.read()
p=Proc('g11 serve',dict(CUDA_VISIBLE_DEVICES=str(g),GOMAXPROCS=th,HETU_TREE='cpu' if cpu else ''));c=Proc('c11 check',dict(CUDA_VISIBLE_DEVICES='',GOMAXPROCS='16'));p.read();c.read()
e0,t0=nv.energy_mj(g),time.time();time.sleep(5);idle=(nv.energy_mj(g)-e0)/1e3/(time.time()-t0);S=[];J=[]
for i in range(3 if cpu else 9):
    t,e=time.time(),nv.energy_mj(g);o=p(op='open',dir=REC,salt=secrets.token_hex(32));S.append(round(time.time()-t,3));assert 'err' not in o,o
    J.append((nv.energy_mj(g)-e)/1e3)
dr=secrets.token_hex(32);pre=[1000+i for i in range(16)];ok={};bad={}
for q in CIR:
    r=p(op='prove',circuit=q,draw=dr);assert 'err' not in r,(q,r);k=dict(circuit=q,draw=dr,proof=r['proof'],trace=o['trace'],order=o['order'],resp=o['resp'],pre=pre,p=1984)
    ok[q]=c(**k).get('ok');bad[q]=c(**{**k,'trace':o['trace'][:-1]+('0' if o['trace'][-1]!='0' else '1')}).get('ok')
r=dict(mode='cpu' if cpu else 'gpu',threads=int(th),idle_w=round(idle,1),s=S,joule=[round(x) for x in J],mean_s=round(sum(S[1:])/len(S[1:]),3),mean_j=round(sum(J[1:])/len(J[1:])),proofs_ok=ok,wrong_root_accepted=bad)
print(json.dumps(r));json.dump(r,open(out,'w'),indent=1);[x.p.stdin.close() for x in(p,c)]
