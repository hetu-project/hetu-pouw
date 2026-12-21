// Preserve BF16 inputs and the engine's two independently rounded FP32 operations.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
using BF = __nv_bfloat16;
struct alignas(16) Pack { BF vals[8]; };
struct alignas(8) Output { __nv_fp8x2_storage_t vals[4]; };

template<int V, bool mul>
__global__ void quantRows(const Pack* __restrict__ src, Output* __restrict__ dst, float* scales){
    __shared__ unsigned warps[8];
    int tid=threadIdx.x, row=blockIdx.x;
    int off=row*256*V+tid;
    Pack data[V];
    unsigned a=0;
    #pragma unroll
    for(int j=0;j<V;j++){
        data[j]=src[off+j*256];
        #pragma unroll
        for(int k=0;k<8;k++) a=max(a,unsigned(__bfloat16_as_ushort(data[j].vals[k])&32767));
    }
    a=__reduce_max_sync(0xffffffffu,a);
    if(!(tid&31)) warps[tid>>5]=a;
    __syncthreads();
    a=__reduce_max_sync(0xffffffffu,(tid&31)<8 ? warps[tid&31] : 0u);
    float x=fmaxf(1.e-12f,__uint_as_float(a<<16));
    float scale=mul ? __fmul_rn(x,1.f/448.f) : __fdiv_rn(x,448.f);
    if(!tid) scales[row]=scale;
    #pragma unroll
    for(int j=0;j<V;j++){
        Output out;
        #pragma unroll
        for(int k=0;k<4;k++){
            float2 f=make_float2(__fdiv_rn(__bfloat162float(data[j].vals[2*k]),scale),
                                 __fdiv_rn(__bfloat162float(data[j].vals[2*k+1]),scale));
            out.vals[k]=__nv_cvt_float2_to_fp8x2(f,__NV_SATFINITE,__NV_E4M3);
        }
        dst[off+j*256]=out;
    }
}

extern "C" int quant(const Pack *src,Output *dst,float *s,int n,int h,int mul,cudaStream_t st){
    if(n<1 || (h!=4096 && h!=14336))return -1;
    #define Q(v,m) quantRows<v,m><<<n,256,0,st>>>(src,dst,s)
    if(h==4096){if(mul){Q(2,true);}else{Q(2,false);}}
    else {if(mul){Q(7,true);}else{Q(7,false);}}
    return int(cudaGetLastError());
}

__global__ void ropeKernel(const BF *x,const float *c,const float *s,BF *y,int n,int heads,int len){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int u=i/64*128+i%64,pos=(i/64/heads%len)*64+i%64;
    float a=__bfloat162float(x[u]),b=__bfloat162float(x[u+64]);
    float co=c[pos],si=s[pos];
    y[u]=__float2bfloat16_rn(__fsub_rn(__fmul_rn(a,co),__fmul_rn(b,si)));
    y[u+64]=__float2bfloat16_rn(__fadd_rn(__fmul_rn(a,si),__fmul_rn(b,co)));
}

extern "C" int rotate(const BF *x,const float *c,const float *s,BF *y,int n,int heads,int len,cudaStream_t st){
    ropeKernel<<<(n+255)/256,256,0,st>>>(x,c,s,y,n,heads,len);
    return int(cudaGetLastError());
}
