set -eu
source src/runtime.sh
export MAX_JOBS=14 NVCC_THREADS=3 PEARL_GEMM_FORCE_BUILD=TRUE CUDA_VISIBLE_DEVICES="${BUILD_GPU:-2}"
export PEARL_GEMM_DISABLE_R64=TRUE
mkdir r37/integer
cp -R "$base/pearl-gemm"/{csrc,pyproject.toml,setup.py} r37/integer/
mkdir -p r37/integer/src r37/integer/third_party
cp -R "$base/pearl-gemm"/src/pearl_gemm r37/integer/src/
ln -s "$base/pearl-gemm/third_party/cutlass" r37/integer/third_party/cutlass
cd r37/integer
python - <<'PY'
from pathlib import Path
p=Path("setup.py")
s=p.read_text()
mark="NOISING_A_KERNELS = "
assert s.count(mark)==1
s=s.replace(mark,'''from pearl_gemm_build_utils.kernel_configs import MatmulKernelConfig
for steps in (2,4,5):
    MATMUL_KERNELS.append(MatmulKernelConfig(tile_size_m=128,tile_size_n=256,
        tile_size_k=128,R=128,pipeline_stages=steps,cM=1,cN=1))

'''+mark)
s=s.replace('subprocess.run(["git", "submodule", "update", "--init", str(cutlass_dir)], check=True)','assert (cutlass_dir/"include").is_dir()')
p.write_text(s)
PY
python ../adaptive.py
timeout 660 python setup.py build_ext --inplace
