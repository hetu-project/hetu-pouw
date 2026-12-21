#!/bin/bash
set -eu
here="$PWD"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
wait_for_idle() {
    for i in {1..1200}; do
        if test "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512; then
            return 0
        fi
        sleep 2
    done
    return 1
}
monitor() {
    while true; do
        n="$(nvidia-smi -i 1 --query-compute-apps=used_memory --format=csv,noheader,nounits | wc -l)"
        printf '%s,%s,' "$(date +%s)" "$n"
        nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm --format=csv,noheader,nounits
        sleep 3
    done
}
for i in {1..900}; do
    if test -s study.err; then exit 1; fi
    if test "$(grep -c '"kind": "all"' study.jsonl)" -eq 3; then break; fi
    sleep 2
done
test "$(grep -c '"kind": "all"' study.jsonl)" -eq 3
wait_for_idle
monitor > matched.csv &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
python -c 'from study import run,t;
with t.inference_mode():
    run("32QR",64,64,"profile",True)
    run("32QR",0,1536,"all")' > same32.jsonl
wait_for_idle
. "$PEARL_ROOT/src/runtime.sh"
source venv_p/bin/activate
cd "$here"
export PYTHONPATH="$here:$PYTHONPATH" CUDA_VISIBLE_DEVICES=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
python pearl64.py
echo complete
