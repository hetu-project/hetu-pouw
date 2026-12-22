"""Slot 6 computes high-digit flags when packing. No changes to primary multiplication."""
from pathlib import Path
exec(compile(Path('../adaptive.py').read_text(),'adaptive.py','exec'))
p=g/'kernel_traits.hpp';s=p.read_text()
sub('static constexpr bool integral36 = (kStages_ == 4 || adaptive37)', '''static constexpr bool marked37 = kStages_ == 6;
  static constexpr bool integral36 = (kStages_ == 4 || adaptive37 || marked37)''')
p.write_text(s)
p=g/'pearl_api_params.h';s=p.read_text()
sub('struct PearlAPIParams {','struct PearlAPIParams {\n  unsigned* flags37 = nullptr;')
p.write_text(s)
p=g/'pearl_gemm_api.cpp';s=p.read_text()
sub('bool exact36 = (pipeline_stages==4 || pipeline_stages==5)', '''at::Tensor marks;
  if (pipeline_stages==6 && !skip_denoising && !skip_reduction) {
    marks=at::zeros({m/128+n/256},AxEBL_int32.options());
    params.flags37=(unsigned*)marks.data_ptr();
  }
  bool exact36 = (pipeline_stages==4 || pipeline_stages==5 || pipeline_stages==6)''')
p.write_text(s)
p=g/'denoise_converter.cu';s=p.read_text()
sub('static __global__ void r36_planes(', 'template<bool Mark> static __global__ void r36_planes(')
sub('int8_t* mul_hi, const int len) {','int8_t* mul_hi, const int len, unsigned* f, int shift) {')
sub('  mul_hi[j+128] = int8_t(hi);','''  mul_hi[j+128] = int8_t(hi);
  if constexpr (Mark) {
    if (hi!=0) atomicOr(f+(i>>shift),1u);
  }''')
start=s.index('    r36_planes<<<')
end=s.index(',n);',start)+4
call=s[start:end]
s=s[:start]+'    if (p.flags37) {\n'+call.replace('r36_planes<<<','r36_planes<true><<<').replace(',n);',',n,p.flags37+(a?0:p.m/128),a?14:15);')+'\n    } else {\n'+call.replace('r36_planes<<<','r36_planes<false><<<').replace(',n);',',n,nullptr,0);')+'\n    }'+s[end:]
p.write_text(s)
p=g/'collective_epilogue.hpp';s=p.read_text()
sub('  struct Params {','  struct Params {\n    unsigned const* flags37;')
sub('  struct Arguments {','  struct Arguments {\n    unsigned const* flags37;')
sub('return {args.ptr_C,','return {args.flags37,args.ptr_C,')
sub('void exact36(Frag& raw,','void exact36(bool wide37, Frag& raw,')
sub('    bool third = true;', '    bool third = wide37;')
p.write_text(s)
p=g/'pearl_gemm_host.h';s=p.read_text()
sub('  typename CollectiveEpilogue::Arguments epilogue_args{','  typename CollectiveEpilogue::Arguments epilogue_args{\n      .flags37 = params.flags37,')
p.write_text(s)
p=g/'pearl_gemm_kernel.h';s=p.read_text()
sub('        collective_epilogue.exact36(tCrC,', '''        bool wide37=true;
        if constexpr (KTraits::marked37) {
          auto* flag = epilogue_params.flags37;
          int mtiles=get<0>(epilogue_params.problem_shape)/128;
          wide37=(flag[get<0>(block_coord)]|flag[mtiles+get<1>(block_coord)])!=0;
        }
        collective_epilogue.exact36(wide37,tCrC,''')
p.write_text(s)
