# H100 复测的复核与复现

## 在仓库根目录离线复核

```bash
python3 -B benchmarks/hetu-throughput/verify.py
```

需要 Python 3.9+ 标准库，保留断言。程序先检查 [SHA256SUMS](SHA256SUMS) 以及[首轮归档](../pearl-v1.6.3/raw/)的三个固定摘要，再核对每 32 条输出与检查点、合格数、监控采样和评分状态，重算表格各项。预期输出见 [summary.txt](summary.txt)。摘要无法还原原始答案或独立证明设备身份。逐条重新判分需要原始资料。

| 归档 | 字段与用途 |
| --- | --- |
| [原评审的 fpfull、full 和 gpu0](../pearl-v1.6.3/raw/) | Hetu 原始输出与检查点、Pearl 32 的 48 条 mode=P 记录、两轮 25 条评分的重复记录。原评审 mJ 为毫焦 |
| [study.jsonl](raw/study.jsonl) | 环境、预热、阶段计时、16 条小样本及 3 组 Hetu 全量运行。seconds 为秒，joules 为焦耳，times 逐批记录，整体时间另含末批收尾 |
| [same32.jsonl](raw/same32.jsonl) | 固定 32 条、同步检查点，只替换两个内核的复测 |
| [pearl64.jsonl](raw/pearl64.jsonl) | Pearl 64 环境、预热算子、全量计时、输出摘要、逐题判定及分类 |
| [monitor.csv](raw/monitor.csv)、[matched.csv](raw/matched.csv) | 无表头，依次为 Unix 秒、计算进程数、显存 MiB、GPU 利用率百分数、温度 °C、瞬时功率 W、SM 时钟 MHz。约每 3 秒采样，间隙活动无法排除。能量另取 NVML 累计值之差 |
| [scores.jsonl](raw/scores.jsonl) | 两轮各 25 条在批量 32 和 64 下的独立评分回放 |
| [hetu-labels.json](raw/hetu-labels.json) | 按任务顺序保存的 Hetu 错误分类，不含原文。first_correct 表示仅第一项正确，second_correct 表示仅第二项正确 |

variant 中数字表示批量，plain 关闭检查点，async 重叠传输与摘要，Q 融合激活量化，R 融合旋转位置编码。原始未加速的同步配置记作 32。评分回放的 batch 指解码时张量批量，真实样本每轮均为 25 条。

## 在有原始资料的 H100 环境复跑

沿用[首轮环境与模型修订](../pearl-v1.6.3/README.md)。H100 80GB HBM3，驱动 610.57.04，功率上限 700 W。整批用物理卡 1，评分回放用卡 0。Hetu 使用 PyTorch 2.9.1+cu128。Pearl v1.6.3 用 vLLM 0.20.2、eager、TRITON_ATTN、max_num_batched_tokens=16384、seed=42，关闭前缀缓存、网关和区块提交。

复跑使用 Python 3.10+。需另备以下未公开材料。

- 同一组 prompts.u32、expected.json、两轮 cases.json 及 inputs.py 分词器辅助模块。
- Hetu 环境可导入 nvenergy，提供物理卡号和 NVML 累计毫焦数。Pearl 环境包含 native.OfflineControl、src/runtime.sh 和 venv_p。设置 PEARL_ROOT 和 PEARL_MODEL 指向实验环境和本地 Pearl 模型。
- 如需重建分类，准备含 roster.json、result/visible.json、result/locked.json 和 result/plain.json 的原始归档。运行目录中可执行 `python quality.py "$HETU_ARCHIVE"`，与已有分类比较。

以下命令从仓库根目录运行。将 INPUT_DIR 指向存放四个外部输入文件的目录。请在独立目录运行，避免覆盖存档。fetch.py 获取并校验模型，编译时保留浮点舍入。

```bash
set -eu
bench="$PWD/benchmarks"
out=$(mktemp -d)
cp "$bench"/runtime/{engine.py,dma.py,weights.json,fetch.py} "$out/"
cp "$bench"/hetu-throughput/{fast.cu,fast.py,study.py,scores.py,start.sh,monitor.sh,matched.sh,pearl64.py,quality.py} "$out/"
cp "$bench"/pearl-v1.6.3/raw/{fpfull.jsonl,gpu0.jsonl} "$out/"
cp "$bench"/hetu-throughput/raw/hetu-labels.json "$out/"
cp "$INPUT_DIR"/{prompts.u32,expected.json,cases.json,inputs.py} "$out/"
cd "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python fetch.py
nvcc -std=c++17 -arch=sm_90 -O3 -shared -Xcompiler -fPIC fast.cu -o ops.so
python fast.py
python scores.py > scores.jsonl
touch ready study.jsonl study.err
bash monitor.sh > monitor.csv &
monitor_pid=$!
bash start.sh > study.jsonl 2>study.err
wait "$monitor_pid"
bash matched.sh
python -B "$bench/hetu-throughput/verify.py" --run-dir "$out"
```

使用 `--run-dir` 会对照固定的首轮基线复核新的计时和结果，跳过对新生成文件的归档哈希校验。模型加载与预热在计时外。快路径仅验证了所测模型形状与有限值样本，其他设备、特殊浮点值和驱动版本仍需验证。
