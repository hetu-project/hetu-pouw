"""Finite, normal inference tensors on the current H100. No change to GEMM or attention."""
import ctypes as c
import torch as t
import engine as e

lib=c.CDLL('./fastops.so')
lib.quant.argtypes=[c.c_void_p]*3+[c.c_int]*3+[c.c_void_p]
lib.rotate.argtypes=[c.c_void_p]*4+[c.c_int]*3+[c.c_void_p]
original_quant=e.quant
original_rope=e.rotate
use_mul=None

def quant(x):
    h=x.size(-1)
    if h not in (4096,14336) or x.dtype!=t.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr()%16:
        return original_quant(x)
    n=x.numel()//h
    y=t.empty((n,h),device=x.device,dtype=e.fp8)
    s=t.empty((n,1),device=x.device,dtype=t.float32)
    err=lib.quant(x.data_ptr(),y.data_ptr(),s.data_ptr(),n,h,use_mul,t.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(err)
    return y,s

def rotate(x,cs):
    co,si=cs
    if x.ndim!=4 or x.size(-1)!=128 or x.dtype!=t.bfloat16 or not x.is_cuda or not x.is_contiguous() or any(z.shape!=(x.size(1),1,64) or not z.is_contiguous() or z.dtype!=t.float32 or z.device!=x.device for z in cs):
        return original_rope(x,cs)
    y=t.empty_like(x)
    err=lib.rotate(x.data_ptr(),co.data_ptr(),si.data_ptr(),y.data_ptr(),x.numel()//2,x.size(2),x.size(1),t.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(err)
    return y

def check():
    global use_mul
    t.manual_seed(20261221)
    x=t.randn(8000,4096,dtype=t.bfloat16,device='cuda')
    x[:10].zero_()
    a,b=original_quant(x)
    for use_mul in [0,1]:
        y,s=quant(x)
        if t.equal(s,b) and t.equal(y.view(t.uint8),a.view(t.uint8)):break
    else: raise RuntimeError("scale or E4M3 differs")
    for n,h in [(64,4096),(32,14336),(8000,14336)]:
        x=t.randn(n,h,dtype=t.bfloat16,device='cuda')
        a,b=original_quant(x)
        y,s=quant(x)
        if not t.equal(y.view(t.uint8),a.view(t.uint8)) or not t.equal(b,s): raise RuntimeError((n,h))
    for b,n,h in [(4,2000,32),(64,1,8)]:
        x=t.randn(b,n,h,128,dtype=t.bfloat16,device='cuda')
        phase=t.randn(n,1,64,device='cuda')
        cs=phase.cos(),phase.sin()
        if not t.equal(rotate(x,cs).view(t.int16),original_rope(x,cs).view(t.int16)):raise RuntimeError("RoPE")
    return use_mul

if __name__=='__main__':
    t.cuda.set_device(1)
    print('bitwise sample passed, mul =',check())
