# Hetu PoUW · Aurelia

A research proposal for rewarding useful AI inference. This branch includes a public-task protocol, H100 benchmarks and partial zero-knowledge proof experiments.

**评审结论**　公开任务协议以两个独立复核者的完整复算为计奖前提。隐私推理实验目前只验证了部分计算。尚未证明完整 32 层推理、随机评分和判档可用同一份零知识证明验证，也未实现这套联合证明的 10% 总开销目标。

[协议评审稿 PDF](docs/protocol/Hetu-PoUW-v1.0-rc.1.pdf) · [核心协议](docs/protocol/protocol.md) · [技术附录](docs/protocol/appendix.md) · [Pearl 协议对比](docs/protocol/pearl.md) · [复现说明](benchmarks/README.md)

## Hetu PoCI（新方向，研究原型）

把奖励发给真实跑完的推理：先登记并质押，再用事后随机数抽查，用零知识证明验证，作假罚没。单机全流程已跑通，还没有上链。

[白皮书 v3.0 草案](docs/hetu-poci/v3/whitepaper.md) · [与 Pearl 的详细对比](docs/hetu-poci/v3/pearl-comparison.md) · [v3 技术方案](docs/hetu-poci/v3/technical-design.md) · [子网结合方案](docs/hetu-poci/v3/subnets.md) · [v3 测试方案](docs/hetu-poci/v3/test-plan.md) · [12-29 测试记录](benchmarks/hetu-poci/r1229/README.md) · [12-30 抽查成本](benchmarks/hetu-poci/r1230/README.md) · [白皮书 v2.0](docs/hetu-poci/whitepaper-core.md) · [与 hetu-chain 的四套合并方案和抗量子](docs/hetu-poci/merge-options.md) · [详细设计](docs/hetu-poci/design.md) · [H100 实测数据](benchmarks/hetu-poci/README.md)

以下各节是此前 Aurelia 协议的实验，口径不同，不能与 PoCI 的数字直接相加。

## H100 同批量复测 · Pearl v1.6.3

[完整评审报告](benchmarks/hetu-throughput/README.md) · [原始数据](benchmarks/hetu-throughput/raw/) · [CUDA 内核](benchmarks/hetu-throughput/fast.cu) · [复核说明](benchmarks/hetu-throughput/RUNBOOK.md)

同一张 H100 分时处理相同的 1,536 条请求，每批 64 条。融合 FP8 激活量化和 RoPE 后，Hetu 每卡时合格产出高 **33.9%**，每千瓦时合格产出高 **22.2%**。合格率仍低 **1.50 个百分点**，相差 23 条。

| 生成阶段 | 耗时 | GPU 能量 | 合格数 | 合格率 | 合格条/卡时 | 合格条/kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pearl 开启挖矿算子 | 111.00 秒 | 68.60 kJ | 1,290 | 83.98% | 41,838 | 67,693 |
| Hetu 融合内核与异步检查点 | 81.44 秒 | 55.13 kJ | 1,267 | 82.49% | 56,004 | 82,743 |

Hetu 全部 98,304 个输出 token 和 32 层检查点的分组摘要与原版一致。两轮抽样评分另行回放通过。两套引擎使用不同权重及数值路径，每种全量配置各跑一次。测量范围为生成阶段，未计入后续评分、联合证明、网络和结算，不能据此推算实际奖励。

## 首轮对照 · 每批 32 条

[正式报告](docs/pearl-h100-review.md) · [144 行逐批 CSV](benchmarks/pearl-v1.6.3/batch.csv) · [原始 JSONL](benchmarks/pearl-v1.6.3/raw/) · [离线复核](benchmarks/pearl-v1.6.3/README.md)

首轮在同一张 H100 处理 1,536 条请求，优化前的 Hetu 原生路径合格 1,267 条，Pearl 开启挖矿时合格 1,292 条。Hetu 生成阶段的合格吞吐为后者的 **0.934 倍**，单位 GPU 电量合格产出为 **0.864 倍**。两套原生引擎的权重和精度不同，不能据此分离协议本身的影响。

单条中签推理的完整线性投影量估算为 14.3983 万亿 MAC，Pearl 实测进入挖矿算子的投影量为 9.3952 万亿 MAC。**1.5325 倍仅表示这两个范围之比**。本轮未提交区块或结算，无法比较挖矿收益。

## 方案

1. 先锁定任务批次和提交记录。公开信标从 1,536 票中抽取 25 票，再选 7 个上下文，各生成 5 条评分分支。
2. 两个复核者复算中签任务，核对原始推理结果和评分。整批通过验收后，同一条推理才具备基础档资格。应用任务还要通过预先固定的判分器才能升档。
3. 宿主链负责终局确认和去重入账。当前提供协议 v1.0-rc.1 和模拟算例，未接入生产结算。

## 证据与边界

| 实验 | 最新记录 | 能支持的结论 |
| --- | --- | --- |
| [公开任务计量](docs/protocol/README.md) | 单批 15.72%，连续批 9.64%，整队列 8.89% | 同机双 H100 的历史口径，跨机生产成本待验 |
| [32 层 KV 核对](benchmarks/hetu-kv-single/) | 两卡、两轮，增幅 5.91%–7.19% | 单次推理内核对缓存，外部验证者无法单凭它确认执行 |
| [首层直接算术证明](benchmarks/hetu-direct/) | 两个位置、六个投影，热运行约 280 ms | 仅局部算术。保留的证明与时间对应缩放顺序修正前的样本 |
| [998 行矩阵实验](benchmarks/hetu-panel/) | 每轮 2,043,904 个投影，精确乘法改变约 10.2% 的输出 | 直接替换原生分组累加会改变数值。这里的百分比是差异率，不是开销 |

各项采用不同基线，不能直接相加。当前实验凭证不得单独用于发放奖励。

## 快速复核

准备 Python 3.9+、Go 1.26.10 和 Bash。首次运行 Go 测试需下载依赖。无需 GPU 即可复核公开算例、随附证明和计时统计。

```bash
bash scripts/check.sh
```

完整 GPU 回放受原始测试档案可用性限制。仓库不含模型权重、私有见证或线上密钥。
