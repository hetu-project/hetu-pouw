#!/bin/bash
# 新机器自检：只读，不安装、不下载、不占用显卡。用法: bash preflight.sh [数据盘路径]
DISK=${1:-/workspace}; bad=0
ok(){ echo "通过  $*"; }; no(){ echo "不符  $*"; bad=$((bad+1)); }
name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
n=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
[ "$name" = "NVIDIA H100 80GB HBM3" ] && ok "显卡 $name × $n" || no "显卡是「${name:-未找到}」，旧数据用的是 NVIDIA H100 80GB HBM3"
[ "${n:-0}" -ge 2 ] && ok "可测跨卡重放" || no "少于两张卡，跨卡重放测不了"
pw=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null | head -1 | cut -d. -f1)
[ "$pw" = 700 ] && ok "功率上限 700 W" || no "功率上限 ${pw:-未知} W，旧数据为 700 W"
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
[ "$busy" = 0 ] && [ "${used:-99999}" -lt 500 ] && ok "显卡空闲" || no "显卡有占用（进程 $busy，最多 ${used:-未知} MiB），测速前要空出来"
echo "信息  驱动 $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)，旧数据为 610.57.04"
free=$(df -Pk "$DISK" 2>/dev/null | awk 'NR==2{print int($4/1048576)}')
[ "${free:-0}" -ge 300 ] && ok "$DISK 剩余 $free GB" || no "$DISK 剩余 ${free:-未知} GB，至少要 300 GB"
c=$(nproc 2>/dev/null); [ "${c:-0}" -ge 32 ] && ok "CPU $c 线程" || no "CPU ${c:-未知} 线程，至少要 32"
m=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo 2>/dev/null); [ "${m:-0}" -ge 128 ] && ok "内存 $m GB" || no "内存 ${m:-未知} GB，至少要 128"
for x in python3 nvcc git gcc go rustc; do command -v $x >/dev/null && ok "已装 $x" || echo "待装  $x"; done
echo "共 $bad 项不符"; exit $((bad>0))
