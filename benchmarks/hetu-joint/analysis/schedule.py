"""Stress-test a simple nine-batch cycle, offline. Use alongside transfer.py."""
from transfer import load, combine, F, pct
for name,k,c in [('L36',8,3),('A36',4,3),('U37',4,2)]:
    ps=load(name,k,c)
    rows=[combine(ps)]+[combine(ps[:j]+ps[j+1:]) for j in range(k)]
    print(name,'q=7/9','x, y, max y at x>=0.90')
    for j,p in enumerate(rows):
        x,y=p.scores(F(7,9))
        z,w=p.scores(F(p.base,9*(p.joint-p.base)))
        assert z==F(9,10)
        if j==0:assert x>z and y>F(2,5)
        print('omit',j-1,pct(x),pct(y),pct(w))
