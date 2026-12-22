"""Check the 10--18 bit construction, and the transition to one product."""
from itertools import product
if not __debug__:
    raise RuntimeError("Run without -O")
def decode(b):
    e,m=divmod(b & 127,8)
    if (e,m)==(15,7):return None
    mag=m if not e else (8+m)<<(e-1)
    return -mag if b & 128 else mag
S=sorted({x for b in range(256) if (x:=decode(b)) is not None})
def digits(h):
    v=(h+256)//512
    u=h-512*v
    return u,v,u+v
for x in S:
    assert -512<=min(digits(x))<=max(digits(x))<=511
for x,y in product(S,repeat=2):
    u,v,w=digits(x)
    p,q,r=digits(y)
    assert x*y==-511*u*p+512*w*r+512*511*v*q
print("PASS",len(S)**2,[(min(t),max(t)) for t in zip(*map(digits,S))])
assert min(S)==-229376 and max(S)==229376 and 0 in S and 1 in S
assert (2**18-1)<max(S)-min(S) and max(S)<2**18
