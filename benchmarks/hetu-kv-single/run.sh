#!/bin/bash
set -eu
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python instrument.py
nvcc -arch=sm_90 -O3 -Xcompiler -fPIC -shared single.cu -o monitor.so
python -c 'import single'
for i in {1..900}; do test -f ready && break; sleep 1; done
test -f ready
for i in 0 1; do
  python single.py "$i" >"gpu$i.jsonl"
done
touch done
