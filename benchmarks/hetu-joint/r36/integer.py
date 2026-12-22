"""R36. Private build only. Slot 2 keeps the previous early read. Slot 4
is an integer epilogue on the full joint path, with all primary work untouched.
The FP16 auxiliary *scratch* matrices transport two signed byte planes per row.
No part of this representation is used by the main GEMM or its work checks.
"""
from pathlib import Path
exec(compile(Path('../tma.py').read_text(),'tma.py','exec'))
p=g/'kernel_traits.hpp'
s=p.read_text()
sub('static constexpr int kStages = early64 ? 3 : kStages_;','''static constexpr bool integral36 = kStages_ == 4 && !SkipDenoising_ && !SkipReduction_;
  static constexpr int kStages = early64 || integral36 ? 3 : kStages_;''')
p.write_text(s)
p=g/'pearl_gemm_decl.h'
p.write_text(p.read_text()+'''
void pack_exact36(PearlAPIParams& p, cudaStream_t stream);
''')
p=g/'denoise_converter.cu'
p.write_text(p.read_text()+'''
// z = low + 256*(middle + 256*upper). Each payload byte is a signed int8.
// For K=18944 and |factor|<=1 on the inner dimension, |z|<=128*18944.
// The factor and upper byte share a scratch row. M and N are independent.
static __global__ void r36_planes(const int32_t* z, const int8_t* factor,
    int8_t* lo_mid, int8_t* mul_hi, const int len) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= len) return;
  const int j=(i/128)*256+(i%128);
  const int low = (int8_t)z[i];
  const int rem=(z[i]-low)/256;
  const int mid=(int8_t)rem;
  const int hi=(rem-mid)/256;
  if (hi < -128 || hi > 127) asm volatile("trap;");
  lo_mid[j] = int8_t(low);
  lo_mid[j+128] = int8_t(mid);
  mul_hi[j] = factor[i];
  mul_hi[j+128] = int8_t(hi);
}
void pack_exact36(PearlAPIParams& p, cudaStream_t stream) {
  for(int a=0; a<2; ++a) {
    int n = (a ? p.m : p.n)*128;
    r36_planes<<<(n+255)/256,256,0,stream>>>(
        (int32_t const*)(a?p.ptr_AxEBL_int32:p.ptr_EARxBpEB_int32),
        (int8_t const*)(a?p.ptr_EAL:p.ptr_EBR),
        (int8_t*)(a?p.ptr_AxEBL_mma:p.ptr_EARxBpEB_mma),
        (int8_t*)(a?p.ptr_EAL_mma:p.ptr_EBR_mma),n);
  }
}
''')
p=g/'pearl_gemm_api.cpp'
s=p.read_text()
sub('  bool do_denoise_conversion =','''  bool exact36 = pipeline_stages==4 && !skip_denoising && !skip_reduction;
  if(exact36){
    TORCH_CHECK(int32_noising_AxEBL && int32_noising_EARxBpEB &&
      run_noising_a && run_noising_b && r==128 && bM==128 && bN==256 && bK==128 &&
      m%128==0 && n%256==0 && k<=18944, "R36 requires the complete joint path and two int32 factors");
  }
  bool do_denoise_conversion =''')
sub('if (do_denoise_conversion) {','if (exact36) {pack_exact36(params, stream);} else if (do_denoise_conversion) {')
p.write_text(s)
p=g/'collective_epilogue.hpp'
s=p.read_text()
a=s.index('  template <typename FrgTensor>\n  CUTLASS_DEVICE void denoise(')
s=s[:a]+'''
  template <typename Frag>
  CUTLASS_DEVICE void exact36(Frag& raw, SharedStorage& ss,
      DenoisePipeline px, DenoisePipeline py, DenoisePipelineState& sx,
      DenoisePipelineState& sy, int const thread_idx) {
    static_assert(bM==128 && bN==256 && R==128);
    // Two 128-byte TMA slabs per row of 128 16-bit containers. Each slab
    // maps onto a K-major signed int8 layout with the same 128-byte swizzle.
    using Shape36 = Shape<Int<bM>,Int<64>,Int<R>>;
    using Tiled36 = decltype(cute::make_tiled_mma(
       cute::GMMA::ss_op_selector<int8_t,int8_t,int32_t,Shape36>(),
       typename KTraits::AtomLayoutMNK{}));
    using SA36 = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
       GMMA::Major::K,int8_t,Int<bM>,Int<R>>());
    using LA = decltype(tile_to_shape(SA36{},Shape<Int<bM>,Int<R>>{}));
    using LB = decltype(tile_to_shape(SA36{},Shape<Int<64>,Int<R>>{}));
    py.consumer_wait(sy);
    px.consumer_wait(sx);
    auto* a = (int8_t*)ss.smem_EAL.data();
    auto* b = (int8_t*)ss.smem_EBR.data();
    auto* x = (int8_t*)ss.smem_AxEBL.data();
    auto* y = (int8_t*)ss.smem_EARxBpEB.data();
    Tiled36 mma;
    auto th = mma.get_slice(thread_idx);
    CUTLASS_PRAGMA_UNROLL
    for(int strip=0; strip<4; ++strip) {
      auto v=partition_fragment_C(mma,make_shape(Int<bM>{},Int<64>{}));
      static_assert(decltype(size(v))::value==32);
      clear(v);
      CUTLASS_PRAGMA_UNROLL
      for(int plane=2;plane>=0;--plane){
        auto* ax=plane==2 ? a+bM*R : x+plane*bM*R;
        auto* by=plane==2 ? b+bN*R : y+plane*bN*R;
        auto la=make_tensor(make_smem_ptr(a), LA{});
        auto lb=make_tensor(make_smem_ptr(b+strip*64*R), LB{});
        auto lx=make_tensor(make_smem_ptr(ax), LA{});
        auto ly=make_tensor(make_smem_ptr(by+strip*64*R), LB{});
        auto fa=th.make_fragment_A(th.partition_A(la));
        auto fb=th.make_fragment_B(th.partition_B(lb));
        auto fx=th.make_fragment_A(th.partition_A(lx));
        auto fy=th.make_fragment_B(th.partition_B(ly));
        warpgroup_fence_operand(v);
        warpgroup_arrive();
        gemm(mma,fa,fy,v);
        gemm(mma,fx,fb,v);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(v);
        CUTLASS_PRAGMA_UNROLL
        for(int i=0;i<32;++i){
          if (plane) v(i)=(int32_t)((uint32_t)v(i)<<8);
          else raw(strip*32+i)=(int32_t)((uint32_t)raw(strip*32+i)-(uint32_t)v(i));
        }
      }
    }
    cutlass::arch::fence_view_async_shared();
    px.consumer_release(sx); ++sx;
    py.consumer_release(sy); ++sy;
  }

'''+s[a:]
p.write_text(s)
p=g/'pearl_gemm_kernel.h'
s=p.read_text()
sub('      // Convert to float to accumulate denoising','''      if constexpr (KTraits::integral36) {
        warpgroup_wait<0>();
        collective_epilogue.exact36(tCrC, shared_storage, AxEB_pipeline,
                                    EAxBpEB_pipeline, AxEB_pipe_read,
                                    EAxBpEB_pipe_read, consumer_tix);
      }
      // Convert to float to accumulate denoising''')
sub('      if constexpr (!SkipDenoising) {\n        warpgroup_wait<0>();','      if constexpr (!SkipDenoising && !KTraits::integral36) {\n        warpgroup_wait<0>();')
p.write_text(s)
