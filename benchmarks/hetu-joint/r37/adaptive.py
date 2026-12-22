"""Private SM90 build. Numeric epilogue 4 is unchanged; 5 selects adaptive signed-byte recovery."""
from pathlib import Path
exec(compile(Path('../integer.py').read_text(),'integer.py','exec'))
p=g/'kernel_traits.hpp'
s=p.read_text()
sub('static constexpr bool integral36 = kStages_ == 4 &&','''static constexpr bool adaptive37 = kStages_ == 5;
  static constexpr bool integral36 = (kStages_ == 4 || adaptive37) &&''')
# The dispatch slots are used only for the complete numeric path.
p.write_text(s)
p=g/'pearl_gemm_api.cpp'
s=p.read_text()
sub('bool exact36 = pipeline_stages==4 &&','bool exact36 = (pipeline_stages==4 || pipeline_stages==5) &&')
p.write_text(s)
p=g/'collective_epilogue.hpp'
s=p.read_text()
sub('    Tiled36 mma;', '''    bool third = true;
    if constexpr (KTraits::adaptive37) {
      // The upper planes occupy two contiguous physical slabs. Swizzling
      // changes their order, not the set of bytes in each slab.
      static_assert(bM == 128 && bN == 256 && R == 128 && KTraits::kNumMmaThreads == 256);
      uint32_t any_hi=0;
      auto* ha = reinterpret_cast<const uint4*>(a+bM*R);
      auto* hb = reinterpret_cast<const uint4*>(b+bN*R);
      CUTLASS_PRAGMA_UNROLL
      for(int k=0;k<4;++k) {
        auto v=ha[thread_idx+256*k];
        any_hi |= (v.x|v.y)|(v.z|v.w);
      }
      CUTLASS_PRAGMA_UNROLL
      for(int k=0;k<8;++k) {
        auto v=hb[thread_idx+256*k];
        any_hi |= (v.x|v.y)|(v.z|v.w);
      }
      // All 256 consumer threads, separate from producer and other barriers.
      unsigned value;
      asm volatile("{ .reg .pred p, q; setp.ne.u32 q, %1, 0; barrier.red.or.pred p, 11, 256, q; selp.u32 %0, 1, 0, p; }"
                   : "=r"(value) : "r"(any_hi) : "memory");
      third=value!=0;
    }
    Tiled36 mma;''')
sub('      for(int plane=2;plane>=0;--plane){','''      for(int plane=2;plane>=0;--plane){
        if (plane==2 && !third) continue;''')
p.write_text(s)
