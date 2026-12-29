#!/bin/bash
# 用法: rep.sh 起始种子 步长 结束种子 显卡
D=/workspace/hetu-poci-claude/r1229/step3; source /workspace/hetu-r31/src/runtime.sh; set +e
for s in $(seq $1 $2 $3); do [ -s $D/out/$s.json ] && continue; W=$D/run/$s; mkdir -p $W $D/out
SEED=$s GPU=$4 CUDA_VISIBLE_DEVICES= python $D/e2e.py $W /workspace/hetu-poci-claude/data/gsm8k.json $D/out/$s.json > $D/out/$s.log 2>&1 < /dev/null; echo "$(date +%T) $s gpu$4 rc=$?" >> $D/progress
cp $W/*.err $D/out/ 2>/dev/null; rm -rf "$D/run/$s"; done
