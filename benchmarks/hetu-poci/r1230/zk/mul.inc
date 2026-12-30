// 由 mul_gen.py 生成, 不要手改
#define RINV 0xefffffffu
#define R2W 0xae216da7u,0x1bb8e645u,0xe35c59e3u,0x53fe3ab1u,0x53bb8085u,0x8c49833du,0x7f4e44a5u,0x216d0b1u
#define P0 0xf0000001u
#define P1 0x43e1f593u
#define P2 0x79b97091u
#define P3 0x2833e848u
#define P4 0x8181585du
#define P5 0xb85045b6u
#define P6 0xe131a029u
#define P7 0x30644e72u
static __device__ __forceinline__ void mulrow(uint32_t*t,const uint32_t*a,uint32_t b){uint32_t m;asm volatile(
"mad.lo.cc.u32 %0,%10,%18,%0;\n\t"
"madc.lo.cc.u32 %1,%11,%18,%1;\n\t"
"madc.lo.cc.u32 %2,%12,%18,%2;\n\t"
"madc.lo.cc.u32 %3,%13,%18,%3;\n\t"
"madc.lo.cc.u32 %4,%14,%18,%4;\n\t"
"madc.lo.cc.u32 %5,%15,%18,%5;\n\t"
"madc.lo.cc.u32 %6,%16,%18,%6;\n\t"
"madc.lo.cc.u32 %7,%17,%18,%7;\n\t"
"addc.u32 %8,%8,0;\n\t"
"mad.hi.cc.u32 %1,%10,%18,%1;\n\t"
"madc.hi.cc.u32 %2,%11,%18,%2;\n\t"
"madc.hi.cc.u32 %3,%12,%18,%3;\n\t"
"madc.hi.cc.u32 %4,%13,%18,%4;\n\t"
"madc.hi.cc.u32 %5,%14,%18,%5;\n\t"
"madc.hi.cc.u32 %6,%15,%18,%6;\n\t"
"madc.hi.cc.u32 %7,%16,%18,%7;\n\t"
"madc.hi.u32 %8,%17,%18,%8;\n\t"
"mul.lo.u32 %9,%0,%27;\n\t"
"mad.lo.cc.u32 %0,%9,%19,%0;\n\t"
"madc.lo.cc.u32 %1,%9,%20,%1;\n\t"
"madc.lo.cc.u32 %2,%9,%21,%2;\n\t"
"madc.lo.cc.u32 %3,%9,%22,%3;\n\t"
"madc.lo.cc.u32 %4,%9,%23,%4;\n\t"
"madc.lo.cc.u32 %5,%9,%24,%5;\n\t"
"madc.lo.cc.u32 %6,%9,%25,%6;\n\t"
"madc.lo.cc.u32 %7,%9,%26,%7;\n\t"
"addc.u32 %8,%8,0;\n\t"
"mad.hi.cc.u32 %1,%9,%19,%1;\n\t"
"madc.hi.cc.u32 %2,%9,%20,%2;\n\t"
"madc.hi.cc.u32 %3,%9,%21,%3;\n\t"
"madc.hi.cc.u32 %4,%9,%22,%4;\n\t"
"madc.hi.cc.u32 %5,%9,%23,%5;\n\t"
"madc.hi.cc.u32 %6,%9,%24,%6;\n\t"
"madc.hi.cc.u32 %7,%9,%25,%7;\n\t"
"madc.hi.u32 %8,%9,%26,%8;\n\t"
:"+r"(t[0]),"+r"(t[1]),"+r"(t[2]),"+r"(t[3]),"+r"(t[4]),"+r"(t[5]),"+r"(t[6]),"+r"(t[7]),"+r"(t[8]),"=&r"(m):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(a[4]),"r"(a[5]),"r"(a[6]),"r"(a[7]),"r"(b),"n"(P0),"n"(P1),"n"(P2),"n"(P3),"n"(P4),"n"(P5),"n"(P6),"n"(P7),"n"(RINV));}
