#!/bin/bash
set -eu
for name in trace check; do
    nvcc -std=c++17 -gencode arch=compute_90a,code=sm_90a -O3 -shared -Xcompiler -fPIC "$name.cu" -o "$name.so"
done
for i in 0 1; do
    python panel.py "$i"
done >results.jsonl
python summarize.py
