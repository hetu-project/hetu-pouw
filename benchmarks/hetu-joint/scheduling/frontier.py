"""Recompute all deadline curves and the perturbation bound in the paper.
Only Python 3.10+ and the four CSVs in data/ are required. Run without -O.
"""
from pathlib import Path
from statistics import mean
import csv, json, os
os.chdir(Path(__file__).resolve().parent)
def read(name):
    with open('data/'+name+'.csv', newline='') as f:
        return list(csv.DictReader(f))
def put(name,rows):
    with open('data/'+name+'.csv','w', newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
def steps(times,cap):
    return {a:sorted(r for r,f in times[a] if f<=cap) for a in 'SD'}
def counts(ready,d):
    return tuple(sum(r<=d for r in ready[a]) for a in 'SD')
def dominates(ready):
    S,D=ready['S'],ready['D']
    return len(S)>=len(D) and all(s<=d for s,d in zip(S,D))
def worst(times,eps):
    return {a:[(r+h,f+h) for r,f in times[a]] for a,h in [('S',eps),('D',-eps)]}
def radius(times,b):
    # All perturbations bounded by epsilon: latest possible S vs earliest D.
    lo,hi=0.,1.
    assert dominates(steps(times,b)) and not dominates(steps(worst(times,hi),b))
    for _ in range(60):
        mid=(lo+hi)*0.5
        if dominates(steps(worst(times,mid),b)):lo=mid
        else:hi=mid
    return lo
data={};curves=[];windows=[]
for label in ('A','B'):
    records={(int(r['block']),r['arm']):r for r in read(label) if int(r['block'])}
    assert len(records)==20
    times={a:[(float(records[i,a]['delivery']), float(records[i,a]['finish'])) for i in range(1,11)] for a in 'SD'}
    assert all(f>=r for a in times.values() for r,f in a)
    assert all(int(r['mac'])==1652488667136 and int(r['tests'])==5253120 for r in records.values())
    ready=steps(times,6)
    pts=sorted(set([0.,5.,5.5,6.]+ready['S']+ready['D']))
    for t in pts:
        s,d=counts(ready,t)
        curves.append(dict(session=label,d=t,S=s,D=d,delta=(s-d)/10))
    for b in sorted({0.}|{f for l in times.values() for r,f in l}):
        vals=steps(times,b)
        diff=[s-d for s,d in (counts(vals,d) for d in [0.]+vals['S']+vals['D'])]
        assert dominates(vals)==(min(diff)>=0)
        windows.append(dict(session=label,b_left=b,S_dominates=int(dominates(vals)),min_S_minus_D=min(diff)/10,max_S_minus_D=max(diff)/10))
    u,v=counts(ready,5),counts(ready,5.5)
    scores=[(u[0]+v[0])/20,(u[1]+v[1])/20,(u[0]+v[1])/20]
    assert scores==([.8,.75,.9] if label=='A' else [.7,.3,.65])
    print(label,'fixed S, fixed D, rule',scores,'S dominates',dominates(ready))
    if label=='B':
        eps=radius(times,6)
        assert abs(eps-0.14122966701)<1e-9
        print('Uniform perturbation radius (s):',eps)
        assert counts(steps(worst(times,.142),6),6)==(6,7)
        assert counts(steps(worst(times,.141),6),6)==(7,7)
    data[label]=dict(times=times,ready=ready,means={a:[mean(k) for k in zip(*times[a])] for a in 'SD'})
put('deadlines',curves);put('windows',windows)
blocks={(int(t['block']),t['arm']):float(t['t']) for t in read('times')}
data['interaction']=[(blocks[i,'C']-blocks[i,'D'])-(blocks[i,'A']-blocks[i,'B']) for i in range(1,13)]
assert abs(mean(data['interaction'])+0.0808479858333)<1e-10
data['coverage']=[[float(r[k]) for k in ('coverage','delay','speed','energy','equiv_W100','net_W100')] for r in read('coverage') if r['run']=='pooled']
assert len(data['coverage'])==4
Path('data/figures.json').write_text(json.dumps(data,indent=2)+'\n')
