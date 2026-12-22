"""Use the published dense operators without importing the serving engine.
No gateway, no payouts, no block submission. Upstream module files are unmodified."""
import os,sys,types,pathlib,torch
root=pathlib.Path(__file__).resolve().parents[1] / 'deps/pearl/miner'
assert os.environ['MINER_NO_GATEWAY']=='true' and os.environ['MINER_SKIP_BLOCK_SUBMISSION']=='true'
from pearl_gemm.quantization import quantize
# Bypass plugin discovery, which depends on an entire vLLM process.
# Import the real operators and state from the pinned source directory.
package=types.ModuleType('vllm_miner')
package.__path__=[str(root/'vllm-miner/src/vllm_miner')]
sys.modules['vllm_miner']=package
from vllm_miner import mining_state
from vllm_miner.config import config
from vllm_miner.gemm_operators import pearl_gemm_noisy as joint,pearl_gemm_vanilla as ordinary

def start():
    assert config.settings.no_gateway and config.settings.skip_block_submission and not config.settings.no_mining
    mining_state.init_pinned_pool()
    mining_state.init_async_manager(config.settings)
    assert type(mining_state.get_async_manager()._client).__name__=='DummyMiningClient'
    assert config.settings.noise_rank==128
    return 'official-v1.6.3-dummy'
def finish():mining_state.delete_state()

def q7(x):
    x=x.contiguous()
    a=torch.empty_like(x,dtype=torch.int8)
    s=torch.empty((x.shape[0],1),device=x.device,dtype=torch.float32)
    quantize(x,a,s,smooth_scale=None,max_val=63,block_size=0)
    return a,s[:,0]
def mat(active,a,b,sa,sb):
    if active:
        return joint(a,b,sa,sb,torch.bfloat16,submit_block=False)
    return ordinary(a,b,sa,sb,torch.bfloat16)
def test():
    torch.manual_seed(17);start()
    try:
        for m,n,k in [(1024,6144,4096),(1024,24576,4096),(1024,4096,12288),(1024,4608,3584),(1024,37888,3584),(1024,3584,18944)]:
            x=torch.randn(m,k,dtype=torch.bfloat16,device='cuda')
            a,sa=q7(x)
            b=torch.randint(-63,64,(n,k),dtype=torch.int8,device='cuda')
            sb=torch.ones(n,dtype=torch.float32,device='cuda')*.001
            d=mat(False,a,b,sa,sb);j=mat(True,a,b,sa,sb)
            r=(d.float()-j.float()).abs()
            print('check',m,n,k,'max',r.max().item(),'changed',int((r!=0).sum()),'finite',bool(j.isfinite().all()),flush=True)
    finally:finish()
if __name__=='__main__':test()
