"""Independent finite certificate for the five-product theorem, Python 3.10+.
No network, native code, model files or third-party Python dependencies.
The inputs are scaled integers h=512*x, including subnormals.
"""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from pathlib import Path
from math import prod
import csv
import json
import sys

base=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Run without -O")
def decode(b):
    e,m=divmod(b & 127,8)
    if (e,m)==(15,7):return None
    mag=m if not e else (8+m)<<(e-1)
    return -mag if b & 128 else mag

def solutions(h,r):
    # q=a+b.  h=9*(94*q-85*a)+3995*c. The loops include both endpoints.
    for c in range(-r+((r-h)%9),r+1,9):
        u,rem=divmod(h-3995*c,9)
        assert rem==0
        for a in range(-r+((r+21*u)%94),r+1,94):
            q,rem=divmod(85*a+u,94)
            assert rem==0
            v=(2*a-q+c,a,q,2*q-a+c,c)
            if max(map(abs,v))<=r:yield v

def independent(h,r):
    # An independent brute force search without either congruence.
    for a,c in product(range(-r,r+1),repeat=2):
        b,rem=divmod(h-81*a-3995*c,846)
        if not rem:
            v=(a-b+c,a,a+b,a+2*b+c,c)
            if max(map(abs,v))<=r:yield v

def weights():
    t=F(94,9)
    nodes=(-1,0,1,2)
    w=[9**4*prod((t-j)/(i-j) for j in nodes if j!=i) for i in nodes]
    w.append(9**4*prod(t-j for j in nodes)/4)
    assert all(v.denominator==1 for v in w)
    return tuple(map(int,w))

codes={b:decode(b) for b in range(256) if decode(b) is not None}
vals=sorted(set(codes.values()))
assert len(codes)==254 and len(vals)==253 and max(vals)==229376
assert all(1<<j in vals for j in range(18))
assert 255**2 < 2**16
T={h:sorted(solutions(h,61)) for h in vals}
for h in vals:
    assert T[h] and T[h]==sorted(independent(h,61))
missing=[h for h in vals if not list(solutions(h,60))]
assert missing==[-229376,229376]
counts=Counter(map(len,T.values()))
assert counts=={1:193,2:58,3:2}
best={h:min(T[h],key=lambda v:(max(map(abs,v)),sum(map(abs,v)),v)) for h in vals}
rows=[[b,h,*best[h]] for b,h in codes.items()]
path=base/'codebook.csv'
if '--export' in sys.argv:
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['byte','h','d_neg1','d_0','d_1','d_2','d_lead'])
        w.writerows(rows)
with path.open() as f:
    assert [list(map(int,r)) for r in list(csv.reader(f))[1:]]==rows
w=weights()
assert w==(-910860,2994210,-3311244,1234455,15636430)
peak=0
for h,k in product(vals,repeat=2):
    parts=[a*b*c for a,b,c in zip(w,best[h],best[k])]
    assert sum(parts)==h*k
    peak=max(peak,sum(max(0,a) for a in parts),-sum(min(0,a) for a in parts))
assert peak==63260863420
assert sum(map(abs,w))*61**2*65536<2**63
assert (61**2)*65536<2**31
print(json.dumps(dict(finite_patterns=len(codes),values=len(vals),ordered_pairs=len(vals)**2,
    solutions_by_multiplicity=dict(counts),uncovered_at_radius_60=missing,
    alpha=w,norm=sum(map(abs,w)),worst_absolute_partial_sum_per_coordinate=peak,
    positive_endpoint=best[229376]),indent=2))
