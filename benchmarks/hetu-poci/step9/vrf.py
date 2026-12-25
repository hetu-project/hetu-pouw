"""ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381, suite 0x03), 纯 Python 参考实现。正式版应换成经过审计的库。"""
import hashlib
P=2**255-19;Q=2**252+27742317777372353535851937790883648493;D=-121665*pow(121666,P-2,P)%P;I=pow(2,(P-1)//4,P)
h512=lambda *a:hashlib.sha512(b''.join(a)).digest()
def add(a,b):
    x1,y1,z1,t1=a;x2,y2,z2,t2=b;A=(y1-x1)*(y2-x2)%P;B=(y1+x1)*(y2+x2)%P;C=2*t1*t2*D%P;E=2*z1*z2%P;e,f,g,h=B-A,E-C,E+C,B+A
    return e*f%P,g*h%P,f*g%P,e*h%P
def mul(k,p):
    r=(0,1,1,0)
    while k:
        if k&1:r=add(r,p)
        p=add(p,p);k>>=1
    return r
def enc(p):z=pow(p[2],P-2,P);x,y=p[0]*z%P,p[1]*z%P;return (y|(x&1)<<255).to_bytes(32,'little')
def dec(s):
    if len(s)!=32:return None
    y=int.from_bytes(s,'little');sg=y>>255;y&=2**255-1
    if y>=P:return None
    u=(y*y-1)%P;v=(D*y*y+1)%P;x=u*pow(v,3,P)*pow(u*pow(v,7,P),(P-5)//8,P)%P
    if (v*x*x-u)%P:x=x*I%P
    if (v*x*x-u)%P or (x==0 and sg):return None
    if x&1!=sg:x=P-x
    return x,y,1,x*y%P
B=dec((4*pow(5,P-2,P)%P).to_bytes(32,'little'));neg=lambda p:(P-p[0],p[1],p[2],P-p[3])
def key(sk):h=h512(sk);x=int.from_bytes(h[:32],'little')&(2**254-8)|2**254;return x,enc(mul(x,B)),h[32:]
def h2c(pk,a):
    for i in range(256):
        p=dec(h512(b'\x03\x01',pk,a,bytes([i,0]))[:32])
        if p:
            p=mul(8,p)
            if enc(p)!=enc((0,1,1,0)):return p
def chal(*ps):return int.from_bytes(h512(b'\x03\x02',*ps,b'\x00')[:16],'little')
def prove(sk,a):
    x,pk,pre=key(sk);H=h2c(pk,a);hs=enc(H);G=enc(mul(x,H));k=int.from_bytes(h512(pre,hs),'little')%Q
    c=chal(pk,hs,G,enc(mul(k,B)),enc(mul(k,H)));return G+c.to_bytes(16,'little')+((k+c*x)%Q).to_bytes(32,'little')
def out(G):return h512(b'\x03\x03',enc(mul(8,G)),b'\x00')
def verify(pk,a,pi):                                        # 通过则返回 64 字节随机数, 否则 None
    if len(pi)!=80:return None
    Y,G=dec(pk),dec(pi[:32]);c=int.from_bytes(pi[32:48],'little');s=int.from_bytes(pi[48:],'little')
    if not Y or not G or s>=Q or enc(mul(8,Y))==enc((0,1,1,0)):return None
    H=h2c(pk,a);U=add(mul(s,B),neg(mul(c,Y)));V=add(mul(s,H),neg(mul(c,G)))
    return out(G) if c==chal(pk,enc(H),pi[:32],enc(U),enc(V)) else None
if __name__=='__main__':
    import os,time
    # RFC 9381 附录 B.3 的公开测试向量 (例 16)
    sk=bytes.fromhex('9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60');pk=key(sk)[1];pi=prove(sk,b'')
    assert pk.hex()=='d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a','pk'
    print('pi  ',pi.hex()==('8657106690b5526245a92b003bb079ccd1a92130477671f6fc01ad16f26f723f26f8a57ccaed74ee1b190bed1f479d9727d2d0f9b005a6e456a35d4fb0daab1268a1b0db10836d9826a528ca76567805'),pi.hex())
    print('beta',verify(pk,b'',pi).hex()==('90cf1df3b703cce59e2a35b925d411164068269d7b2d29f3301c03dd757876ff66b71dda49d2de59d03450451af026798e8f81cd2e333de5cdf4f3e140fdd8ae'),verify(pk,b'',pi).hex())
    bad=0;t=time.time()
    for i in range(100):
        sk=os.urandom(32);pk=key(sk)[1];a=os.urandom(20);pi=prove(sk,a);assert verify(pk,a,pi)
        q=bytearray(pi);q[i%80]^=1<<i%8;bad+=verify(pk,a,bytes(q)) is not None;bad+=verify(pk,a+b'x',pi) is not None;bad+=verify(key(os.urandom(32))[1],a,pi) is not None
    print('诚实 100/100, 篡改 300 次通过',bad,'秒',round(time.time()-t,1))
