"""Check recorded work and recompute the mean-based scheduling envelope.
Run via verify.py --raw to create tables in a temporary directory."""
import csv, json, itertools, math
from pathlib import Path
import audit36
from statistics import mean
Path('tables').mkdir(exist_ok=True)
def save(fn,rows):
    with open('tables/'+fn+'.csv','w',newline='')as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def read(p):
    return [json.loads(z)for z in p.read_text().splitlines()]
ref=[r for r in read(Path('raw/ZD32/r0.jsonl')) if r['kind']=='solo' and (r['m'],r['n'],r['k'])==(16384,16384,8192)]
rate=1e9*sum(r['em1']-r['em0']for r in ref)/sum(r['mac']for r in ref)
assert len(ref)==2 and math.isclose(rate,audit36.J_TMAC,rel_tol=1e-12)
print('Reference J/TMAC',rate,'reference mismatch count',sum(r['changed'] for r in ref))
detail=[];summary=[];rates=[];q=None
def verify_lp(pt,a):
    pts=[(1,0),(0,1)]+[(b/e,v/e)for b,e,v in pt.values()]
    vals=[y for x,y in pts if x>=a]
    for (x1,y1),(x2,y2) in itertools.combinations(pts,2):
        if x1==x2 or not min(x1,x2)<=a<=max(x1,x2):continue
        vals.append(y1+(a-x1)/(x2-x1)*(y2-y1))
    return max(vals)
for run in ('L36','A36','U37'):
    folder=Path('raw')/run
    arms=audit36.audit(folder,control='D',reference='XM8T4')
    assert all(r['exact']==1 for r in arms.values())
    rounds=arms['D']['rounds'];nr=arms['D']['world']
    windows=[z for f in sorted(folder.glob('r?.jsonl')) for z in read(f)if z['kind']=='test']
    def estimate(drop):
        def per(k):
            obs=[r for r in windows if r['arm']==k and r['round']!=drop]
            assert len(obs)==nr*(rounds-int(drop!=-1))
            count=sum(r['generated']for r in obs)
            return sum(r['em1']-r['em0'] for r in obs)/1000/count,rate*sum(r['mac'] for r in obs)/1e12/count
        b=per('D')[0]
        pts={k:(b,*per(k)) for k in arms if k!='D'}
        slopes={k:v/(e-b)for k,(b,e,v)in pts.items()}
        winner=max(slopes,key=slopes.get)
        assert winner=='E24U4'
        for a in (.90,.92):
            upper=verify_lp(pts,a)
            assert math.isclose(upper,(1-a)*slopes[winner],rel_tol=1e-12)
            summary.append(dict(run=run,omit_round=drop,inference=100*a,best=winner,work=100*upper))
        if drop==-1:
            for k,(b,e,v)in pts.items():
                assert math.isclose(e,arms[k]['J_request']) and math.isclose(v,arms[k]['V_request'])
                assert b/e<.90
                detail.append(dict(run=run,cards=nr,rounds=rounds,arm=k,coverage=100*arms[k]['MAC_request']/3340947685376,B=b,E=e,V=v,AI=100*b/e,W=100*v/e,total=100*(b+v)/e,slow=arms[k]['slow'],slope=slopes[k],work90=10*slopes[k],work92=8*slopes[k],energy_share92=8*e/(e-b),request_share92=8*b/.92/(e-b)))
        return pts[winner]
    b,e,v=estimate(-1)
    for j in range(rounds):estimate(j)
    if q is None:q=b*(1/.92-1)/(e-b)
    avg=b+q*(e-b)
    rates.append(dict(run=run,constant_request_fraction=q,AI=100*b/avg,W=100*v*q/avg))
    vals=[row['work']for row in summary if row['run']==run and row['inference']==92 and row['omit_round']!=-1]
    print(run, 'leave-one-out',min(vals),max(vals),'fixed fraction applied',rates[-1])
save('modes',detail);save('frontier',summary);save('fixed_request_mix',rates)
