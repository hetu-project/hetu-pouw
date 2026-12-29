// 合并 silu(g)*u (每步各舍入到 BF16, 与 PyTorch 相同) 和每行 峰值/均方根; 以及单独的每行 峰值/均方根。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
using BF=__nv_bfloat16;struct alignas(16) Pack{BF v[8];};
__device__ __forceinline__ void fin(float mx,float sq,int h,float*out,int row,int tid){
    __shared__ float a[8],b[8];
    for(int o=16;o;o>>=1){mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,o));sq+=__shfl_xor_sync(~0u,sq,o);}
    if(!(tid&31)){a[tid>>5]=mx;b[tid>>5]=sq;}
    __syncthreads();
    if(!tid){for(int i=1;i<8;i++){a[0]=fmaxf(a[0],a[i]);b[0]+=b[i];}out[row]=a[0]/fmaxf(sqrtf(b[0]/h),1e-30f);}
}
template<int V>__global__ void ratioK(const Pack*__restrict__ x,float*out){
    int t=threadIdx.x,row=blockIdx.x;float mx=0,sq=0;
    #pragma unroll
    for(int j=0;j<V;j++){Pack p=x[(size_t)row*256*V+t+j*256];
        #pragma unroll
        for(int k=0;k<8;k++){float f=__bfloat162float(p.v[k]);mx=fmaxf(mx,fabsf(f));sq=fmaf(f,f,sq);}}
    fin(mx,sq,V*2048,out,row,t);
}
template<bool R>__global__ void actK(const Pack*__restrict__ g,const Pack*__restrict__ u,int stride,Pack*__restrict__ y,float*out){
    int t=threadIdx.x,row=blockIdx.x;float mx=0,sq=0;size_t s=(size_t)row*stride+t,d=(size_t)row*1792+t;
    #pragma unroll
    for(int j=0;j<7;j++){Pack a=g[s+j*256],b=u[s+j*256],c;
        #pragma unroll
        for(int k=0;k<8;k++){float f=__bfloat162float(a.v[k]);f=__bfloat162float(__float2bfloat16_rn(f/(1.0f+expf(-f))));
            c.v[k]=__float2bfloat16_rn(f*__bfloat162float(b.v[k]));if(R){f=__bfloat162float(c.v[k]);mx=fmaxf(mx,fabsf(f));sq=fmaf(f,f,sq);}}
        y[d+j*256]=c;}
    if(R)fin(mx,sq,14336,out,row,t);
}
extern "C" int ratio(const Pack*x,float*o,int n,int h,cudaStream_t s){if(h==4096)ratioK<2><<<n,256,0,s>>>(x,o);else if(h==14336)ratioK<7><<<n,256,0,s>>>(x,o);else return -1;return cudaGetLastError();}
extern "C" int act(const Pack*g,const Pack*u,int stride,Pack*y,float*o,int n,cudaStream_t s){if(o)actK<true><<<n,256,0,s>>>(g,u,stride,y,o);else actK<false><<<n,256,0,s>>>(g,u,stride,y,o);return cudaGetLastError();}
