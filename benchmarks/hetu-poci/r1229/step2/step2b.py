"""第 2 步: 不同批量 / 输入长度 / 输出长度下, 处理输入与逐字生成分开计时。H0 与挖矿组在同一进程内交替, 每种设置各 3 次取中位数。
行数低于 1,024 (Pearl 默认门槛) 时不挖矿, 如实记录 mined_calls。短窗口, 不报用电。用法: step2.py mixed|fp8 OUT.jsonl"""
import sys,os,json,time;KD,OF=sys.argv[1],os.path.abspath(sys.argv[2]);AR='H1' if KD=='mixed' else 'H2'
os.chdir(os.path.dirname(os.path.abspath(__file__)));S=open('heng.py').read();S=S[:S.index("print(json.dumps(dict(env=1")]
def rp(a,b):
    global S;assert S.count(a)==1,a;S=S.replace(a,b)
rp("E.C=2016+64","E.C=2016+512");rp("for i in range(64):\n        if i:","for i in range(OUTN):\n        if i:");rp("t.empty((n,64),device","t.empty((n,OUTN),device")
if KD=='mixed':rp('return (t._int_mm(a,w[0].T).float()*(s[:,None]*w[1][None])).bfloat16()','return (t._int_mm(t.nn.functional.pad(a,(0,0,0,max(0,32-n))),w[0].T)[:n].float()*(s[:,None]*w[1][None])).bfloat16()')
if KD=='mixed':rp("if n>=1024:assert n%128==0;mined[0]+=1;return noisy(a,w[0],s,w[1],t.bfloat16,submit_block=False)","if n>=1024:r=-n%128;mined[0]+=1;return noisy(t.nn.functional.pad(a,(0,0,0,r)),w[0],t.nn.functional.pad(s,(0,r)),w[1],t.bfloat16,submit_block=False)[:n].contiguous()")
else:rp("        P=pipes(len(z))[l];mined[0]+=2;","        n0=len(z);z=t.nn.functional.pad(z,(0,0,0,-n0%128)) if n0%128 else z;P=pipes(len(z))[l];mined[0]+=2;");rp("return guard(P[1],p,r,b[8])\n","return guard(P[1],p,r,b[8])[:n0]\n");S=S.replace("KR=256","KR=128")
OUTN=64;sys.argv=['heng.py',KD,OF,'H0'];exec(S)
f=open(OF,'a')
for IN in (512,):
    PANEL=32 if IN==512 else 8
    for b in (32,64):
        for OUTN in (64,512):
            R={};seq=[a for i in range(3) for a in (('H0',AR) if i%2 else (AR,'H0'))]
            for a in ['H0',AR]+seq:
                ev=[];mined[0]=0;t.cuda.synchronize();gen(rows[:b,:IN],mlp0 if a=='H0' else globals()['mlp'+AR[1]],ev);t.cuda.synchronize();R.setdefault(a,[]).append((ev[0].elapsed_time(ev[1]),ev[1].elapsed_time(ev[2]),mined[0]))
            if KD=='fp8' and pp.over:mx=int(t.stack(pp.over).max());pp.over.clear();assert mx<KR
            m=lambda a,i:sorted(x[i] for x in R[a][1:])[1];r=dict(kind=KD,gpu=G,batch=b,inp=IN,out=OUTN,mined_calls=R[AR][-1][2],prefill0=m('H0',0),decode0=m('H0',1),prefill1=m(AR,0),decode1=m(AR,1))
            r['pre_pct']=100*(r['prefill1']/r['prefill0']-1);r['dec_pct']=100*(r['decode1']/r['decode0']-1);r['all_pct']=100*((r['prefill1']+r['decode1'])/(r['prefill0']+r['decode0'])-1);f.write(json.dumps(r)+'\n');f.flush();print(json.dumps(r),flush=True)
if KD=='mixed':ops.finish()
