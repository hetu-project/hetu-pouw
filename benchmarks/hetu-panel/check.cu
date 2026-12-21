// Independent streaming arithmetic for an entire Q projection. This is a
// local comparison only. State stays in registers for the whole dot product.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B=unsigned char;
using I=long long;
__device__ int mant(int x) {return (x&128?-1:1)*((x&7)+((x&120)?8:0));}
__device__ int expn(int x) {return (x&127)?max(0,((x>>3)&15)-1):-8;}
__device__ I cut(I v,int s) {return v<0?-((-v)>>s):(v>>s);}
__global__ void compare(const B*x,const B*w,const float*s,const float*t,const unsigned*co,
                        const unsigned short*output,unsigned*fold,unsigned*bad,int N,int flip){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)>>5,row=id/N,col=id%N,l=threadIdx.x&31;
    x+=row*4096;w+=col*4096;
    I c=0;float total=0;unsigned h=0;
    #pragma unroll 1
    for(int j=0;j<128;j++){
        int u=x[j*32+l],v=w[j*32+l],e=expn(u)+expn(v);
        int top=__reduce_max_sync(0xffffffff,e);
        int shift=max(0,max(top,57-__clzll(c<0?-c:c))-7);
        int prod=int(cut(I(mant(u)*mant(v))*(1LL<<max(e,0)),shift));
        int m=int(cut(c,shift))+__reduce_add_sync(0xffffffff,prod);
        int q=max(0,50-__clzll(m<0?-m:m));
        c=cut(m,q)*(1LL<<(q+shift));
        int k=5*(j/4)+j%4;
        float g=__ll2float_rn(c)*(1.f/262144.f);
        if(!l && co[k*998*N+id]!=__float_as_uint(g)) atomicAdd(bad+1,1U);
        if((j&3)==3){
            total=__fadd_rn(total,g);
            if(!l && co[(k+1)*998*N+id]!=__float_as_uint(total)) atomicAdd(bad+2,1U);
            c=0;
        }
    }
    if(!l){

        // This engine's 1,024-wide K/V epilogue applies weight scale first.
        float first=N==1024?t[col]:s[row], second=N==1024?s[row]:t[col];
        unsigned short y=__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(total,first),second)));
        if((output[id]^(flip==id))!=y)atomicAdd(bad,1U);
    }
}
extern "C" int replay(void*x,void*w,void*s,void*t,void*co,void*y,void*fold,void*bad,int M,int N,int flip,cudaStream_t stream){
    if(M!=998||N!=1024)return -1;
    compare<<<M*N/8,256,0,stream>>>((B*)x,(B*)w,(float*)s,(float*)t,(unsigned*)co,(unsigned short*)y,(unsigned*)fold,(unsigned*)bad,N,flip);
    return int(cudaGetLastError());
}
