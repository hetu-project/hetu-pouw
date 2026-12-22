"""Consistency checks for the paper and white paper. Uses the included audit/results/pairs.csv."""
from pathlib import Path
from statistics import mean
import csv,json,os
os.chdir(Path(__file__).resolve().parent)
def rows(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def close(a,b):assert abs(float(a)-float(b))<2e-9,(a,b)
raw=rows('audit/results/pairs.csv')
for index,s in enumerate(['A','B']):
    name=['I','II'][index]; rr=[x for x in raw if x['session']==name]
    for t in rows('data/'+s+'.csv'):
        if int(t['block'])==0:continue
        a=t['arm'];u=rr[int(t['block'])-1]
        assert t['header']==u[a+'_id']
        for k,l in [('delivery','R'),('finish','F'),('energy','J')]:close(t[k],u[l+'_'+a])
    prev='D';firstwin=0;repeat=0
    for x in rr:
        f,l=x['order']
        firstwin+=float(x['F_'+f])<float(x['F_'+l])
        repeat+=f==prev;prev=l
    if s=='B':assert firstwin==repeat==10
    print(s,'first faster on F:',firstwin,'first repeats previous:',repeat)
    for order in ['SD','DS']:
        part=[x for x in rr if x['order']==order]
        print(s,order,*(round(mean(float(x[k]) for x in part),5) for k in ['R_D_minus_R_S','F_S_minus_F_D']))
b={(int(t['block']),t['arm']):float(t['t']) for t in rows('data/times.csv')}
for j,k in [('C','A'),('D','B')]:
    d=[b[i,j]/b[i,k]-1 for i in range(1,13)]
    t=sum(b[i,j] for i in range(1,13))/sum(b[i,k] for i in range(1,13))-1
    print('Joint vs ordinary',j,k,round(t*100,4),'%, passes at 5 and 10 percent:',sum(x<=.05 for x in d),sum(x<=.1 for x in d))
    assert (round(t*100,2),sum(x<=.05 for x in d))==((4.98,6) if j=='C' else (7.74,4))
c=[r for r in rows('data/coverage.csv') if r['run']=='confirm']
for t in c:
    v={k:float(t[k]) for k in ('base_s','joint_s','base_J','joint_J','work_TMAC','hits','n')}
    I,T,E,J,W,H,n=v.values()
    p=W*21.10088
    speed=min(W/0.5619332344,H/n/4256.137769)/T
    print(t['code'],'estimated speed',speed,'gross and net equivalent W',100*I*p/T/E,100*I*(p+E-J)/T/E)
    assert abs(float(t['speed'])-speed)<1e-6
    assert abs(float(t['net_W100'])-100*I*(p+E-J)/T/E)<1e-4
    assert abs(float(t['equiv_W100'])-100*I*p/T/E)<1e-4
print('All comparisons passed.')
for s in 'AB':
    rr=[r for r in rows('data/'+s+'.csv') if int(r['block'])]
    def n(a,d,b):return sum(t['arm']==a and float(t['delivery'])<=d and float(t['finish'])<=b for t in rr)
    for cap in [5.5,6]:
        su,sr,du,dr=(n(a,d,cap) for a in 'SD' for d in [5,5.5])
        res=(5*(su+sr),5*(du+dr),5*(su+dr))
        print(s,cap,'S,D,rule in percent',res)
        if cap==5.5:assert res==((70,75,85) if s=='A' else (40,30,50))
