set -eu
source src/runtime.sh
export MAX_JOBS=14 NVCC_THREADS=3 PEARL_GEMM_FORCE_BUILD=TRUE CUDA_VISIBLE_DEVICES="${BUILD_GPU:-0}"
export PEARL_GEMM_DISABLE_R64=TRUE
mkdir r34/cluster
cp -R "$base/pearl-gemm"/{csrc,pyproject.toml,setup.py} r34/cluster/
mkdir -p r34/cluster/src r34/cluster/third_party
cp -R "$base/pearl-gemm"/src/pearl_gemm r34/cluster/src/
ln -s "$base/pearl-gemm/third_party/cutlass" r34/cluster/third_party/cutlass
cd r34/cluster
python - <<'PY'
from pathlib import Path
p=Path("setup.py")
s=p.read_text()
mark="NOISING_A_KERNELS = "
assert s.count(mark)==1
s=s.replace(mark,'''from pearl_gemm_build_utils.kernel_configs import MatmulKernelConfig
for cm, cn in [(2,1),(1,2),(2,2)]:
    MATMUL_KERNELS.append(MatmulKernelConfig(tile_size_m=128,tile_size_n=256,
        tile_size_k=128,R=128,pipeline_stages=3,cM=cm,cN=cn))

'''+mark)
s=s.replace('subprocess.run(["git", "submodule", "update", "--init", str(cutlass_dir)], check=True)','assert (cutlass_dir/"include").is_dir()')
p.write_text(s)
PY
timeout 660 python setup.py build_ext --inplace
