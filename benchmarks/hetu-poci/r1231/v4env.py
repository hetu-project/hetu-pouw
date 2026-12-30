"""装好 Pearl FP8 (v4) 的 Python 环境: 验证用官方编译好的 pearl_mining; 哈希树用同一模块里的 MerkleTree; 没用到的网关/日志模块用空壳代替。"""
import sys,types
R='/workspace/hetu-poci-claude/fp8/pearl/miner';sys.path[:0]=['/workspace/hetu-r31/deps/pylib',R+'/pearl-gemm',R+'/pearl-gemm/src',R+'/miner-base/src']
import pearl_mining as pm
def stub(n,**k):
    m=types.ModuleType(n);m.__path__=[];m.__dict__.update(k);sys.modules[n]=m
class MerkleTree:
    compute_leaf_indices_from_rows=staticmethod(pm.MerkleTree.compute_leaf_indices_from_rows)
    def __new__(c,data,key,chunk_len):return pm.MerkleTree(bytes(data),key,chunk_len)
stub('pearl_blake3',MerkleTree=MerkleTree,MerkleProof=pm.MerkleProof,chunk_cvs=None,parent_cvs=None,root_cv=None)
stub('miner_utils',get_logger=lambda n:None);stub('pearl_gateway');stub('pearl_gateway.comm');stub('pearl_gateway.blockchain_utils')
stub('pearl_gateway.comm.dataclasses',MiningJob=object);stub('pearl_gateway.blockchain_utils.blockchain_utils',target_to_bits=None)
