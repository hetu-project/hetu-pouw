// Hopper warpgroup FP8. One CTA produces 64 x 64, in register/shared mode.
// Every D operand below also feeds the next instruction or window promotion.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using byte=unsigned char;
__device__ __forceinline__ unsigned get(const byte *p){return *reinterpret_cast<const unsigned*>(p);}
__device__ __forceinline__ void mma(const byte *a,unsigned long long desc,int K,float f[32]){
    unsigned u=get(a),v=get(a+8*K),w=get(a+16),z=get(a+8*K+16);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    asm volatile("{ .reg .pred use; setp.ne.b32 use,1,0; "
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, use, 1, 1; }"
        : "+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3]),"+f"(f[4]),"+f"(f[5]),"+f"(f[6]),"+f"(f[7]),"+f"(f[8]),"+f"(f[9]),"+f"(f[10]),"+f"(f[11]),"+f"(f[12]),"+f"(f[13]),"+f"(f[14]),"+f"(f[15]),"+f"(f[16]),"+f"(f[17]),"+f"(f[18]),"+f"(f[19]),"+f"(f[20]),"+f"(f[21]),"+f"(f[22]),"+f"(f[23]),"+f"(f[24]),"+f"(f[25]),"+f"(f[26]),"+f"(f[27]),"+f"(f[28]),"+f"(f[29]),"+f"(f[30]),"+f"(f[31])
        : "r"(u),"r"(v),"r"(w),"r"(z),"l"(desc):"memory");
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
// Each output gets an odd-weighted sum of its FP32 words in Z/2^32.
// The word is an instrument reading only. It does not certify execution.
template<int mode>
__global__ void fused(const byte*x,const byte*w,const float*s,const float*t,__nv_bfloat16*y,
                      unsigned*rec,const unsigned*coef,int N,int K,bool reverse,int first,int second){
    __shared__ __align__(128) byte B[64*512];
    int tid=threadIdx.x,lane=tid%32,m=blockIdx.y*64,n=blockIdx.x*64;
    int row=m+16*(tid>>5)+(lane>>2);
    x+=row*K+4*(lane%4);
    float sum[32]={};
    unsigned r[32]={};
    for(int h=0;h<K;h+=512){
        __syncthreads();
        for(int i=tid;i<2048;i+=128){
            int b=n+8*((i/16)%8)+(i%8),off=32*(i/128)+16*((i/8)%2);
            reinterpret_cast<uint4*>(B)[i]=*reinterpret_cast<const uint4*>(w+b*K+h+off);
        }
        asm volatile("fence.proxy.async.shared::cta;" :::"memory");
        __syncthreads();
        #pragma unroll 1
        for(int k=0;k<512;k+=128){
            float g[32]={};
            const unsigned*weights=coef+((h+k)/128)*5;
            #pragma unroll
            for(int step=0;step<4;step++){
                int delta=k+step*32;
                unsigned long long d=(__cvta_generic_to_shared(B+64*delta)>>4)|(8ULL<<16)|(16ULL<<32);
                mma(x+h+delta,d,K,g);
                if constexpr(mode){
                    for(int j=0;j<32;j++){
    int a=row+((j>>1)&1)*8,b=n+8*(j/4)+(lane%4)*2+(j&1);
    if(a>=2 && a<1000)rec[((size_t)((h+k)/128*5+step)*998+a-2)*N+b]=__float_as_uint(g[j]);
    } unsigned c=weights[step];
                    #pragma unroll
                    for(int j=0;j<32;j++)r[j]+=c*__float_as_uint(g[j]);
                }
            }
            #pragma unroll
            for(int j=0;j<32;j++){
                sum[j]=__fadd_rn(sum[j],g[j]);
                if constexpr(mode)r[j]+=weights[4]*__float_as_uint(sum[j]);
            }
            if constexpr(mode){for(int j=0;j<32;j++){
    int a=row+((j>>1)&1)*8,b=n+8*(j/4)+(lane%4)*2+(j&1);
    if(a>=2 && a<1000)rec[((size_t)((h+k)/128*5+4)*998+a-2)*N+b]=__float_as_uint(sum[j]);
    }}
        }
    }
    unsigned subgroup=0;
    #pragma unroll
    for(int i=0;i<32;i++){
        int a=row+((i>>1)&1)*8,b=n+8*(i/4)+(lane%4)*2+(i&1);
        float sa=s[a],tw=t[b];
        float raw=reverse?__fmul_rn(sum[i],tw):__fmul_rn(sum[i],sa);
        y[a*N+b]=__float2bfloat16_rn(__fmul_rn(raw,reverse?sa:tw));
        if constexpr(mode){
            subgroup+=r[i];
            if constexpr(mode==2){
                if(b<4&&a==first)rec[b]=r[i];
                if(b<4&&a==second)rec[b+4]=r[i];
            }
        }
    }
    if constexpr(mode){
        unsigned z=__reduce_add_sync(0xffffffff,subgroup);
        size_t tile=size_t(blockIdx.y)*gridDim.x+blockIdx.x;

    }
}
extern "C" int project(void*x,void*w,void*s,void*t,void*y,void*rec,void*c,int M,int N,int K,int mode,int first,int second,cudaStream_t stream){
    bool reverse=(mode&4)!=0;mode&=3;
    if(M%64||N%64||K%512||M<=0||N<=0||K<=0||K>14336||mode>2)return -1;
    dim3 blocks(N/64,M/64);
    #define CALL(p) fused<p><<<blocks,128,0,stream>>>((byte*)x,(byte*)w,(float*)s,(float*)t,(__nv_bfloat16*)y,(unsigned*)rec,(unsigned*)c,N,K,reverse,first,second)
    if(mode==0){CALL(0);}else if(mode==1){CALL(1);}else{CALL(2);}
    return int(cudaGetLastError());
}
