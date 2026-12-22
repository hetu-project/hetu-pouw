# Benchmark 复核与复现

从仓库根目录运行 `bash scripts/check.sh`。该脚本检查协议算例、读取保存的验证密钥与证明、重算各组统计，不执行模型。验证密钥属于实验设置。脚本不会验证历史任务签名或证明实验在指定硬件上执行。

## 融合内核与 Pearl 同批量复测

[评审报告](hetu-throughput/README.md) · [原始记录](hetu-throughput/raw/) · [字段和复现条件](hetu-throughput/RUNBOOK.md)

从仓库根目录执行 `python3 -B benchmarks/hetu-throughput/verify.py`，核对新增归档、四次全量输出与检查点、两轮评分的四次回放以及两种批量下的结果。

## Pearl v1.6.3 首轮对照

[实验说明和字段字典](pearl-v1.6.3/README.md) · [评审结论](../docs/pearl-h100-review.md) · [原始记录](pearl-v1.6.3/raw/)

从仓库根目录执行 `python3 benchmarks/pearl-v1.6.3/verify.py`，即可离线核对 240 条记录、144 行 CSV 及主要比值。

## 联合推理实验与离线复核

[研究代码与 H100 复跑条件](hetu-joint/README.md) · [19 组配置](hetu-joint/analysis/tables/measurements.csv) · [调度回放](hetu-joint/analysis/budget.py)

在仓库根目录单独运行 `python3 -B benchmarks/hetu-joint/verify.py`。需要 Python 3.10 或更高版本。默认校验包含算术、实验顺序和汇总表，不调用 GPU。原始计量日志的复核方法见实验说明。

## GPU 测试

建议在独立 Linux 临时目录运行，避免覆盖归档的证明及计时。需要 H100、支持 sm_90a 的 nvcc、PyTorch 2.9.1+cu128、NumPy、safetensors。模型快照及分片哈希见 [runtime](runtime/weights.json)。自行确认模型访问和使用许可。以下命令从仓库根目录执行。

### 矩阵与算术样本

```bash
root="$PWD/benchmarks"
stage=$(mktemp -d)
cp "$root"/runtime/{engine.py,dma.py,fetch.py,weights.json} "$stage/"
cp "$root"/hetu-direct/ranges.py "$stage/"
python3 "$root/hetu-direct/inputs.py" > "$stage/inputs.json"
cd "$stage"
python3 ranges.py
```

这里使用固定种子的合成输入做功能测试。历史测量采用两轮归档输入，合成输入不会复现相同差异数。若要对照已有输入，inputs.json 形状为两组、每组四个请求、每请求 2,000 个 token。不要将实际数据提交到仓库。

- 矩阵实验需要两张卡。在上述目录执行 `cp "$root"/hetu-panel/{*.cu,panel.py,summarize.py,run.sh} .`，随后 `bash run.sh`。
- 直接算术证明另开临时目录重复准备步骤。需要 Go 1.26.10、CMake、C++ 和 curl。执行 `cp "$root"/hetu-direct/{*.go,go.mod,go.sum,*.sh,capture.py} .`，随后 `bash build.sh && bash run.sh`。本次生成使用修正后的顺序，新设置需使用新验证密钥。旋转子电路限制见[说明](hetu-direct/README.md)。

### 32 层单次核对

原始 cases.json 没有公开，无法从本仓库独立重放历史请求。该文件为两轮数组，每轮包括 epoch、25 条 inputs、35 个父索引 ids、35 条 seq、判分候选 expected、mask 和 targets。targets 对应 outputs、checkpoints、branches、loss 的归档摘要。

具备对应数据时，把 cases.json、runtime 下的 Python 文件和 weights.json、hetu-kv-single 下的 Python、CUDA 和 Shell 文件放在新的临时目录。先运行 `python fetch.py && touch ready`，再用 `bash run.sh`。只验证公开记录可直接在 hetu-kv-single 下执行 `python3 summary.py` 与 `go run . verify`。后者仅验证登记表组件。
