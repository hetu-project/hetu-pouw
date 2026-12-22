"""Check the signed-byte decomposition with a CPU reference, no dependencies."""
import random
def b(n):return (n+128)%256-128
def digits(z):
    lo=b(z);q=(z-lo)//256
    mid=b(q);hi=(q-mid)//256
    assert -128<=hi<=127
    return (hi,mid,lo)
def check():
    bound=18944*128
    for z in range(-bound,bound+1):
        h,m,l=digits(z)
        assert l+256*(m+256*h)==z
        assert (h==0)==(-32896<=z<=32639)
        if h==0:assert l+256*m==z
    r=random.Random(362277)
    for step in range(1000):
        a=[r.randrange(-bound,bound+1) for _ in range(256)]
        b0=[r.randrange(-128,128)for _ in a]
        v=0
        for nums in zip(*[digits(z)for z in a]):v=(256*v+sum(x*y for x,y in zip(nums,b0)))%2**32
        assert v==sum(x*y for x,y in zip(a,b0))%2**32
    print('Validated',2*bound+1,'signed values and 1000 modular dot products')
if __name__=='__main__':check()
