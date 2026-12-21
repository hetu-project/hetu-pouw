#include <cuda_runtime.h>
// Per layer, per side: only the 25 valid requests persist. Each row = 128 uint4.
__global__ void audit(const uint4 *k,const uint4 *v,const uint4 *a,const uint4 *u,
                      uint4 *shadow,const long long *parents,int offset,int start,int end,int *bad){
    int side=blockIdx.z, b=blockIdx.y, row=blockIdx.x*2+threadIdx.x/128;
    if(row>=end) return;
    int lane=threadIdx.x%128, stride=parents ? end : 2063;
    uint4 live=(side?u:a)[(b*stride+row)*128+lane];
    uint4 ref;
    if(row>=start){
        ref=(side?v:k)[(b*(end-start)+row-start)*128+lane];
        if(!parents) shadow[(((side*25+offset+b)*2063+row)*128)+lane]=ref;
    }else{
        int parent=parents ? int(parents[b]) : b+offset;
        ref=shadow[((side*25+parent)*2063+row)*128+lane];
    }
    unsigned diff=(live.x^ref.x)|(live.y^ref.y)|(live.z^ref.z)|(live.w^ref.w);
    if(__any_sync(0xffffffff,diff!=0) && lane%32==0) atomicExch(bad+side,1);
}
extern "C" int launch(const uint4 *k,const uint4 *v,const uint4 *a,const uint4 *u,
                      uint4 *shadow,const long long *parents,int offset,int start,int end,
                      int n,int *bad,cudaStream_t stream){
    audit<<<dim3((end+1)/2,n,2),256,0,stream>>>(k,v,a,u,shadow,parents,offset,start,end,bad);
    return cudaGetLastError();
}
