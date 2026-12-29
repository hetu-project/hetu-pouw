#!/bin/bash
# 第 1 步正式对照: 每张卡 2 轮, 每轮 Pearl / 混合内核进程 / FP8 内核进程, 顺序轮换
D=/workspace/hetu-poci-claude/r1229/step1; source /workspace/hetu-r31/src/runtime.sh; set +e; cd $D; mkdir -p main; sha256sum *.py *.cu prompts.u32 expected.json > main/SHA256SUMS
one(){ g=$1; r=$2; k=$3; n=main/g$g.r$r.$k; a=$((56+14*g)); T="taskset -c $a-$((a+13)),$((a+112))-$((a+125))"; export CUDA_VISIBLE_DEVICES=$g
 case $k in
 P) ( source /workspace/hetu-r31/venv_p/bin/activate; export PEARL_MODEL=/workspace/hetu-poci-claude/data/pearl8b VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=$D:$PYTHONPATH; $T python pearl64.py $n.jsonl ) ;;
 M) ( export PYTHONPATH=/workspace/hetu-r31/r37/marked/src:$PYTHONPATH; [ $(((g+r)%2)) = 0 ] && o=H0,H1p || o=H1p,H0; $T python heng.py mixed $n.jsonl $o ) ;;
 F) [ $(((g+r)%2)) = 0 ] && o=H2,H2p || o=H2p,H2; $T /workspace/hetu-poci-claude/fp8/venv/bin/python heng.py fp8 $n.jsonl $o ;;
 esac > $n.log 2>&1 < /dev/null; echo "$(date +%T) g$g r$r $k rc=$?" >> main/progress; }
card(){ g=$1; s=(P M F P M F); for r in ${RS:-0 1}; do for i in 0 1 2; do one $g $r ${s[$(((g+r)%3+i))]}; done; done; }
for g in 1 2 3; do card $g & done; wait; echo ALL >> main/progress
