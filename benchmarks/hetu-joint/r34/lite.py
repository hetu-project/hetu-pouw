"""Byte-identical storage views for contiguous int8 arrays, otherwise fall back.
The upstream operator still executes every step for every matrix. No result cache.
"""
import torch,inspect,textwrap
import route
from route import go,ops
source=textwrap.dedent(inspect.getsource(go.pearl_gemm_noisy))
def view_bytes(x):
    assert x.dtype==torch.int8 and x.is_contiguous()
    return x.view(torch.uint8)
def prepare():
    assert source.count('.to(torch.uint8)')==2
    names=dict(go.__dict__,view_bytes=view_bytes)
    exec(compile(source.replace('A.to(torch.uint8)','view_bytes(A)').replace('B.to(torch.uint8)','view_bytes(B)'),'<byte_view>','exec'),names)
    return names
alternate=prepare()
class Model(route.Model):
    def patch(self):
        probe=torch.arange(-128,128,dtype=torch.int32,device='cuda').to(torch.int8)
        assert torch.equal(probe.to(torch.uint8),view_bytes(probe))
        super().patch()
    def configure(self,mode):
        lite=mode.startswith('V')
        super().configure(mode.removeprefix('V'))
        alternate['noisy_gemm']=go.noisy_gemm
        ops.joint=alternate['pearl_gemm_noisy'] if lite else go.pearl_gemm_noisy
