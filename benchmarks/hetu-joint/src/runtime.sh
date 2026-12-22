set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 RAY_USAGE_STATS_ENABLED=0
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=WARNING
export MINER_NO_GATEWAY=true MINER_SKIP_BLOCK_SUBMISSION=true PEARL_LOG_LEVEL=ERROR MINER_NO_MINING=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD/deps/pearl/miner"
export PYTHONPATH="$PWD/src:$PWD/deps/pylib:$base/pearl-gemm/src:$base/pearl-gemm-build-utils/src:$base/miner-base/src:$base/miner-utils/src:$base/pearl-gateway/src:$base/vllm-miner/src"
source env/bin/activate
