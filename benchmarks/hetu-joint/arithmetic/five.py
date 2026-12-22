"""Finite certificate for Proposition 1. Python 3.9+."""
from numeric_check import alphabet
from fractions import Fraction
from math import prod
from itertools import product

def rep(z):
    for a, c in product(range(-60,61), repeat=2):
        b,r = divmod(z - 81*a - 4361*c,882)
        t=(a-b+c, a, a+b, a+2*b+c,c)
        if not r and max(map(abs,t))<=60:
            return t
    raise ValueError(z)

def main():
    j=(-1,0,1,2)
    q=Fraction(98,9)
    u=[9**4*prod((q-k)/(i-k) for k in j if k!=i) for i in j]
    u.append(9**4*prod(q-k for k in j)/4)
    assert all(i.denominator==1 for i in u)
    d={z:rep(z) for z in set(alphabet())}
    assert len(d)==253
    w=list(map(int,u))
    assert all(sum(a*b*c for a,b,c in zip(w,d[x],d[y]))==x*y for x,y in product(d,repeat=2))
    print(len(d)**2,'pairs passed. Coefficients',w)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    main()
