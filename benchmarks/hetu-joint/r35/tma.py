"""Patch private compilation sources only. All arithmetic, receipts & hash code stay unchanged.
In this test build only: dispatch 2 selects three stages + a disjoint 64 KiB region.
Dispatch 3 is untouched. Dispatch 4 uses stock four stages.
"""
from pathlib import Path
g=Path('csrc/gemm')
p=g/'kernel_traits.hpp'
s=p.read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('static constexpr int kStages = kStages_;','''static constexpr bool early64 = kStages_ == 2 && !SkipDenoising_ && !SkipReduction_;
  static constexpr int kStages = early64 ? 3 : kStages_;''')
# 64 KiB EARxBpEB begins at 144 KiB for the three-stage path.
start=s.index('        cute::array_aligned<ElementDenoise, cute::cosize_v<SmemLayoutEAL>,')
end=s.index('      };',start)
s=s[:start]+'''        // First 96 KiB of factor storage is unchanged.
        cute::array_aligned<ElementDenoise, cute::cosize_v<SmemLayoutEAL>,
                            cutlass::detail::alignment_for_swizzle(SmemLayoutEAL{})>
            smem_EAL;
        unsigned char pad_to_tma[early64 ? 16384 : 128];
        cute::array_aligned<ElementDenoise, cute::cosize_v<SmemLayoutEARxBpEB>,
                            cutlass::detail::alignment_for_swizzle(SmemLayoutEARxBpEB{})>
            smem_EARxBpEB;
''' + s[end:]
# Keep the default layout exactly intact. Only early64 uses the gap. Dispatch 4
# uses the original layout and loading order as a second control.
s=s.replace('unsigned char pad_to_tma[early64 ? 16384 : 128];','''[[no_unique_address]] std::conditional_t<early64,Gap16,EmptyGap> pad_to_tma;''')
sub('  struct SharedStorageDenoise :','''  struct Gap16 { unsigned char bytes[16384]; };
  struct EmptyGap {};
  struct SharedStorageDenoise :''')
p.write_text(s)
p=g/'collective_epilogue.hpp';s=p.read_text()
start=s.index('      // wait for mainloop mmas to finish before loading denoise factors')
end=s.index('      // no-op commit',start)
orig=s[start:end]
wait='      mainloop_pipeline.producer_tail(mainloop_smem_pipe_write);'
i=orig.index('      EAxBpEB_pipeline.producer_acquire')
j=orig.index('      copy(epilogue_params.tma_load_EAL.')
k=orig.index('      copy(epilogue_params.tma_load_EARxBpEB.')
s=s[:start]+'''      if constexpr (KTraits::early64) {
        static_assert(KTraits::kStages == 3 && bM == 128 && bN == 256 && R == 128);
        static_assert(offsetof(SharedStorage, smem_EARxBpEB) >=
            offsetof(SharedStorage, smem_B)+sizeof(shared_storage.smem_B));
        static_assert(sizeof(SharedStorage) <= 227*1024);
''' + orig[i:j]+orig[k:]+wait+'\n'+orig[j:k]+'''      } else {
''' + orig + '''      }
''' +s[end:]
p.write_text(s)
