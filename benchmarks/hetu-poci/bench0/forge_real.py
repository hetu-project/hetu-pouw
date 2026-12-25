"""为原版 l1/zk 电路伪造 slice.bin。只从原文件读取公开量: 权重行 W、权重尺度 u、归一化权重 gamma。
激活、残差、gate/up、4096 维行全部随机编造; 从不加载或运行模型。用法: forge_real.py 原slice 输出目录 seed"""
import sys, math, random, struct, time, json
from fractions import Fraction as F
from operator import mul
import blake3
D=14336; SZ=2*D+22+12+8192
src=open(sys.argv[1],'rb').read(); out=sys.argv[2]; rng=random.Random(int(sys.argv[3])); assert len(src)==32*SZ
def dec(i):
    m=i&127
    if m==127: return 0
    if m>=8: m=(8+m%8)<<(m//8-1)
    return -m if i>=128 else m
T=[dec(i) for i in range(256)]; FIN=[i for i in range(256) if i&127!=127]
def enc(x):                                   # 实数 -> BF16 位, 就近取偶, 仅正规数
    x=F(x); a=abs(x); e=math.frexp(float(a))[1]-1
    if F(2)**e>a: e-=1
    q=round(a/F(2)**(e-7))
    if q==256: q=128; e+=1
    return (32768 if x<0 else 0)|(e+127)<<7|(q-128)
def val(b):
    if b&32767==0: return F(0)
    v=F(128+(b&127))*F(2)**((b>>7&255)-134); return -v if b>>15 else v
def silu(b):
    f=float(val(b)); y=struct.unpack('<I',struct.pack('<f',f/(1+math.exp(-f))))[0]
    return (y+32767+((y>>16)&1))>>16
t0=time.time(); buf=bytearray()
for l in range(32):
    o=src[l*SZ:(l+1)*SZ]
    w=o[D+4:2*D+4]; ub=o[2*D+4:2*D+8]; gamma=struct.unpack_from('<H',o,2*D+22+8)[0]; j=l*113%4096   # 公开量
    u=F(struct.unpack('<f',ub)[0]); s=F(1,512)
    while True:
        x=bytearray(rng.choices(FIN,k=D))
        g=enc(F(rng.uniform(.3,3))); up=enc(F(rng.uniform(.3,3)*rng.choice((-1,1))))
        si=silu(g); pr=enc(val(si)*val(up)); q=abs(val(pr))/s*512
        c=min(range(127),key=lambda i:(abs(T[i]-q),i&1)); x[0]=c|(128 if pr>>15 else 0)
        z=sum(map(mul,map(T.__getitem__,x),map(T.__getitem__,w)))
        down=enc(F(z,2**18)*s*u); row=[enc(F(rng.choice((-1,1))*rng.uniform(.01,2))) for _ in range(4096)]
        mid=row[j]; nx=enc(val(mid)+val(down)); row[j]=nx
        ms=sum(float(val(r))**2 for r in row)/4096
        nm=enc(F(float(val(nx)*val(gamma))/math.sqrt(ms+1e-5)))
        if all(95<=(b>>7&255)<=150 for b in (down,mid,nx,nm)): break
    buf+=bytes(x)+struct.pack('<f',float(s))+w+ub+struct.pack('<HHHq',mid,down,nx,z)+struct.pack('<6H',g,si,up,pr,gamma,nm)+struct.pack('<4096H',*row)
assert len(buf)==len(src)
same=sum(a==b for l in range(32) for a,b in zip(buf[l*SZ:l*SZ+D],src[l*SZ:l*SZ+D]))/(32*D)
open(out+'/slice.bin','wb').write(buf); open(out+'/root','wb').write(blake3.blake3(bytes(buf)).digest())
print(json.dumps(dict(seed=int(sys.argv[3]),forge_s=round(time.time()-t0,3),projection_macs=32*D,activation_bytes_equal_to_real=round(same,4))))
