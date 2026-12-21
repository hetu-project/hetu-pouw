"""Check comparisons and bit preservation independently of model outputs."""
import torch as t
from single import Monitor
case={'ids':[i%25 for i in range(35)]}
m=Monitor(case)
def rand(n,s):
    return t.randint(-32768,32768,(n,s,8,128),device='cuda',dtype=t.int16).view(t.bfloat16)
def check(step,start,end,k,v,a,u):
    m.calls=32*step
    m.flags[m.calls].zero_()
    m(0,0,start,end,k,v,a,u)
    return m.flags[32*step].tolist()
a,u=rand(4,2063),rand(4,2063)
k,v=[x[:,:2000].contiguous() for x in (a,u)]
for pos in (2,999,1001,1998):
    a.view(t.int16)[0,pos,0,0]^=1
    assert check(0,0,2000,k,v,a[:,:2000],u[:,:2000])==[1,0]
    a.view(t.int16)[0,pos,0,0]^=1
assert check(0,0,2000,k,v,a[:,:2000],u[:,:2000])==[0,0]
m.shadow[0,:,4:].zero_()
m.shadow[0,:,:,2000:].zero_()
for step in (7,69,70):
    start=1993+step
    n,s=(35,512) if step==70 else (25,1)
    k,v=rand(n,s),rand(n,s)
    pair=[]
    for side,x in enumerate((k,v)):
        z=m.shadow[0,side].clone()
        if step==70: z=t.cat((z[m.parents],x),1)
        else: z[:,start:start+1].copy_(x)
        pair.append(z[:,:start+s])
    assert check(step,start,start+s,k,v,*pair)==[0,0]
    pair[1].view(t.int16)[0,999,-1,-1]^=1
    assert check(step,start,start+s,k,v,*pair)==[0,1]
print('PASS')
