#!/bin/bash
# Report process counts, not names or identifiers.
while ! test -s study.err; do
    n="$(nvidia-smi -i 1 --query-compute-apps=used_memory --format=csv,noheader,nounits | wc -l)"
    printf '%s,%s,' "$(date +%s)" "$n"
    nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm --format=csv,noheader,nounits
    if test "$(grep -c '"kind": "all"' study.jsonl)" -eq 3; then exit; fi
    sleep 3
done
