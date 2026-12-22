"""A second isolated CUDA build. Same GEMMs with the same operand order.
Slots in this lab-only extension: 3 stock, 2 early load, 4 early load + grouped tail.
Both modified variants run with THREE actual mainloop stages on full joint kernels."""
from pathlib import Path
exec(compile(Path('../tma.py').read_text(),'tma.py','exec'))
p=g/'kernel_traits.hpp'
s=p.read_text()
sub('static constexpr bool early64 = kStages_ == 2 && !SkipDenoising_ && !SkipReduction_;',
    '''static constexpr bool early64 = (kStages_ == 2 || kStages_ == 4) && !SkipDenoising_ && !SkipReduction_;
  static constexpr bool grouped_tail = kStages_ == 4 && early64;''')
p.write_text(s)
p=g/'collective_epilogue.hpp'
s=p.read_text()
i=s.index('    // Y = -EAL * EARxBpEB')
j=s.index('    // Finally, reverse',i)
old=s[i:j]
assert old.count('gemm(tiled_mma_denoise,')==2
s=s[:i]+'''    if constexpr (KTraits::grouped_tail) {
      // All four source regions are disjoint. Wait for both loads, issue
      // Y and X in their original order, then wait before releasing either.
      EAxBpEB_pipeline.consumer_wait(EAxBpEB_pipe_read);
      AxEB_pipeline.consumer_wait(AxEB_pipe_read);
      warpgroup_fence_operand(tCrD);
      warpgroup_arrive();
      gemm(tiled_mma_denoise, tYrEAL, tYrEARxBpEB, tCrD);
      gemm(tiled_mma_denoise, tXrAxEBL, tXrEBR, tCrD);
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(tCrD);
      cutlass::arch::fence_view_async_shared();
      EAxBpEB_pipeline.consumer_release(EAxBpEB_pipe_read);
      ++EAxBpEB_pipe_read;
      AxEB_pipeline.consumer_release(AxEB_pipe_read);
      ++AxEB_pipe_read;
    } else {
'''+old+'''    }
''' +s[j:]
p.write_text(s)
