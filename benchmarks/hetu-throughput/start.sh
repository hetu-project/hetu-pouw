set -eu
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
for i in {1..1200};do
 if test -f ready && test "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512; then
    exec python study.py profile pilot all
 fi
 sleep 1
done
exit 1
