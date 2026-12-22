# Hetu 联合推理实验 · R31–R37

这组实验研究在保持相同量化推理结果的条件下，有多少投影计算能兼做辅助工作，以及精确恢复要多花多少显卡电量。工程入口是 [R37 下投影恢复](r37/mark.py)，结果见 [19 组历史配置](analysis/tables/measurements.csv)。原生引擎的生成吞吐对照另见 [Hetu 与 Pearl 同批量复测](../hetu-throughput/README.md)。

## 先在 CPU 上复核

在仓库根目录运行。使用 Python 3.10 或更新版本和标准库，保留断言。默认无需 GPU、网络、第三方依赖或模型权重。

```sh
python3 -B benchmarks/hetu-joint/verify.py
python3 -B benchmarks/hetu-joint/analysis/budget.py --run L36 --floor 92
```

第一条命令检查 32 道合成选择题和标签、交叉实验顺序、整数恢复、FP8 舍入、调度样本和汇总表的一致性。第二条按推理能效下限回放三种选择。以 L36 的 E24U4 为例，按请求数让 67.45% 的同规格批次走联合路径，其余走纯推理，估计保留 92.00% 推理能效，辅助折算为 35.85%。这个估计假设切换没有开销，未测线上排队或服务时延。

持有 Hetu Team 3.1 资料包时，可额外核对原始记录。将下面的 `TEAM` 指向解压目录。脚本在临时目录中重算三张调度表，与仓库 CSV 逐字段比较，并从 L36、K37、R37 的逐卡日志核对 8 组汇总值以及整模输出差异计数。

```sh
TEAM=/path/to/Hetu-Team-3.1
python3 -B benchmarks/hetu-joint/verify.py --verbose \
  --raw "$TEAM/03_Replication/P03-05/evidence/raw"
```

## 如何读结果

下表为 DeepSeek-R1-Distill-Qwen-7B 的两次 MM8T4 测量。每卡每批 128 条，每条预填充 512 个词元，计至首词分数。基线 D 使用相同的 7 位权重和 7 位激活量化。不同组的输入和卡数有别，分开报告。

| 记录 | H100 数 | 基线 J/请求 | 联合 J/请求 | 耗时增加 | 推理能效保留 | 辅助折算 | 两项之和 |
|---|---:|---:|---:|---:|---:|---:|---:|
| K37 | 2 | 5.2405 | 6.5333 | 25.08% | 80.21% | 68.50% | 148.71% |
| R37 | 1 | 5.1058 | 6.4395 | 25.26% | 79.29% | 69.50% | 148.79% |

* B 和 E 分别是基线、联合路径每请求的 GPU 能耗。按 NVML 累计能量差汇总，包含窗口内等待，未计入主机、制冷、权重加载、预热、后置校验和网络。
* V 是每请求纳入辅助计算的乘加数乘以 ZD32 历史标尺（每万亿次乘加约 1.501662 J）。投影只计一次，补算和复核不重复计分。推理能效保留为 B/E，辅助折算为 V/E。两项之和是工作量指数，不能解读为节电率、矿池接受率或收入。ZD32 是合成独跑样本，两个窗口合计记录 243,794 个差异元素，只用作历史换算参考。
* 调度回放按同规格请求的联合占比 q 计算平均耗电 C = B + q(E − B)。在 B/C ≥ a 的条件下，取 q = min(1, B(1/a − 1)/(E − B))，辅助折算为 qV/C。仅适用于 E > B 且 0 < a ≤ 1。完整输入见 [modes.csv](analysis/tables/modes.csv)。
* R37 另有四卡小批量数值检查。四卡各自运行模型，不能据此推算四卡能效。单卡复测中自适应方案相对固定三段的配对节电区间跨过零，仍需重复测量。19 组记录涉及不同模型、批量、输出长度与基线，不能直接按综合值排名。

## 按研究问题找代码

| 目录 | 用途 |
|---|---|
| [arithmetic](arithmetic/) | 论文 01、03 的 E4M3FN 有限字母表、整数分解及最终 binary32 舍入。码表校验用 94/9，`five.py` 独立验证 98/9 构造。 |
| [scheduling](scheduling/) | 论文 02 的历史调度样本和窗口回放，独立于 H100 能耗实验。 |
| [src](src/) | R31 起共用的模型、合成输入、随机交叉顺序、NVML 计量与离线算子接口。 |
| [r32](r32/) · [r33](r33/) · [r34](r34/) · [r35](r35/) | 批量与输出长度、融合投影、路由和流水线实验。保留各轮独立脚本。 |
| [r36](r36/) · [r37](r37/) | 固定三段整数恢复与打包时标记高位的自适应两段、三段恢复。另含 FP8、稀疏补算、尺度及预处理微测。 |
| [analysis](analysis/) | 论文 03–05 的算子、调度、配对能耗和灵敏度复核。论文 04、05 共享部分观测。 |

## 在 H100 上重跑 K37

从下列版本准备独立的 Linux 环境。仓库仅提供实验脚本和针对相应版本的修改程序。模型权重、FP8 原始切片、第三方源码、编译产物和原始日志需另行准备。K37 不依赖 FP8 原始切片。

1. 在 `benchmarks/hetu-joint` 下建立 Python 3.12 虚拟环境 `env`。归档环境使用 CUDA 13.0、PyTorch 2.11.0+cu130、Triton 3.6.0、Transformers 4.57.6、NumPy 2.3.5、safetensors 0.8.0 和 Ninja 1.13.2。另需相关算子的构建和运行依赖。
2. 将 [Pearl v1.6.3](https://github.com/pearl-research-labs/pearl/tree/18ef9a0f796bba988ff2ce7220854aa8ae09af6f) 放入 `deps/pearl`。初始化 `miner/pearl-gemm/third_party/cutlass`，版本为 `291300ffffa3533a78ee104f08a8490a29ce9ccb`。按该版本的说明构建 py-pearl-mining，确保 `deps/pylib` 可导入 `pearl_mining`。
3. 按模型许可将 [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/tree/916b56a44061fd5cd7d6a8fb632557ed4f724f60) 的权重和分词器放入 `models/d`。其他轮次使用的 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) 放入 `models/q`。
4. 在新工作副本中运行以下命令。示例沿用原实验的 GPU 1、2，请按机器调整 `BUILD_GPU` 和 `--gpu`。构建只修改 `r37/marked` 内的副本，已有构建目录或同名测量目录时停止，避免覆盖记录。

```bash
cd benchmarks/hetu-joint
mkdir -p raw logs
BUILD_GPU=2 bash r37/build_mark.sh
source src/runtime.sh
export FRESH34=1
export PYTHONPATH="$PWD/r37/marked/src:$PYTHONPATH"
python -B r37/confirm37.py K37 --gpu 1,2 --models d \
  --modes D,XM8T4,MM8T4,MM16T4 --seed 371821 --offset 1022711 \
  --pool 1 --aim 2.72 --warm 0.20 --solo-s 0 --cycles 2 --sizes 512x128x1
python -B analysis/audit36.py raw/K37 --control D --reference XM8T4
```

上述路径采用离线客户端并关闭网关和区块提交。运行后检查 `raw/K37` 中的参数、逐卡记录及完成标志。硬件状态和计量窗口会影响复测结果。
