def row():
    L=[]
    a=lambda i:f"%{9+i}"; b="%17"; p=lambda i:f"%{18+i}"; t=lambda i:f"%{i}"; m="%27"; inv="%26"
    for i in range(8): L.append(f"mad{'' if i==0 else 'c'}.lo.cc.u32 {t(i)},{a(i)},{b},{t(i)};")
    L.append(f"addc.u32 {t(8)},{t(8)},0;")
    for i in range(8): L.append(f"mad{'' if i==0 else 'c'}.hi{'.cc' if i<7 else ''}.u32 {t(i+1)},{a(i)},{b},{t(i+1)};")
    L.append(f"mul.lo.u32 {m},{t(0)},{inv};")
    for i in range(8): L.append(f"mad{'' if i==0 else 'c'}.lo.cc.u32 {t(i)},{m},{p(i)},{t(i)};")
    L.append(f"addc.u32 {t(8)},{t(8)},0;")
    for i in range(8): L.append(f"mad{'' if i==0 else 'c'}.hi{'.cc' if i<7 else ''}.u32 {t(i+1)},{m},{p(i)},{t(i+1)};")
    return L
ps=[0xf0000001,0x43e1f593,0x79b97091,0x2833e848,0x8181585d,0xb85045b6,0xe131a029,0x30644e72]
r=0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
assert sum(x<<(32*i) for i,x in enumerate(ps))==r
inv=(-pow(r,-1,1<<32))%(1<<32); R2=pow(2,512,r)
w=lambda x:','.join(hex(x>>(32*i)&0xffffffff)+'u' for i in range(8))
print("// 由 mul_gen.py 生成, 不要手改\n#define RINV %su\n#define R2W %s"%(hex(inv),w(R2)))
for i,x in enumerate(ps): print(f"#define P{i} {hex(x)}u")
print("static __device__ __forceinline__ void mulrow(uint32_t*t,const uint32_t*a,uint32_t b){uint32_t m;asm volatile(")
# m 是输出操作数: 重新编号 -> t 0-8, m 9, a 10-17, b 18, p 19-26, inv 27
import re
def ren(s):
    f=lambda k:k if k<9 else 9 if k==27 else k+1
    return re.sub(r'%(\d+)',lambda q:'%'+str(f(int(q[1]))),s)
for l in row(): print('"'+ren(l)+'\\n\\t"')
print(':'+','.join(f'"+r"(t[{i}])' for i in range(9))+',"=&r"(m):'+','.join(f'"r"(a[{i}])' for i in range(8))+',"r"(b),'+','.join(f'"n"(P{i})' for i in range(8))+',"n"(RINV));}')
