# H100 对照实验归档 · Pearl v1.6.3

[评审报告](../../docs/pearl-h100-review.md) · [逐批数据](batch.csv) · [原始文件校验值](SHA256SUMS)

## 无 GPU 复核

在本目录执行 `python3 verify.py`，仅需 Python 3.9+ 标准库。程序核对归档摘要、批次顺序、挖矿算子形状、144 行 CSV、业务通过数、整批增时和能耗、两轮评分及归档比对标记。它不能从摘要恢复答案或重新判分。文件校验用于检测归档变化，不证明设备身份。

| 未修改的原始文件 | 行数 | 每行的含义 |
| --- | ---: | --- |
| [full.jsonl](raw/full.jsonl) | 144 | 每批 D、P 各一次和一条 check，48 批 |
| [fpfull.jsonl](raw/fpfull.jsonl) | 48 | 每批 Hetu FP8 生成及检查点 |
| [measured.jsonl](raw/measured.jsonl) | 36 | 两轮各含单条与 25 条开关交替运行各 8 次，另有两次分支评分 |
| [gpu0.jsonl](raw/gpu0.jsonl) | 12 | 两轮各含单条和 25 条原生回放各 3 次 |

D 表示关闭挖矿，P 表示开启。sec 按秒计，mJ 按毫焦计。CSV 的 gpu_joules 已除以 1,000。passed 是业务判定，digest 是输出 token 的摘要。check.same 是同批完整输出一致的请求数。ops 记录矩阵形状和调用次数，mac 不含噪声或验证开销。measured 中仅 probe=true 采集算子次数，其余 mac=0 表示未采集。单请求 high=0 为脚本占位值，首条判档取 score.grades[0] 或原生 grades[0]。原生单条 matched=null 表示没有整组归档对照。CSV 的 Hetu mining_mac 留空，协议没有对应的逐乘加收益字段。

## 采集条件与限制

- Pearl 提交 `18ef9a0f796bba988ff2ce7220854aa8ae09af6f`，vLLM 0.20.2，模型 `pearl-ai/Llama-3.1-8B-Instruct-pearl`，修订 `5dcb348a9f6d26fc42c0db0d8fbab2a0708796c0`。使用离线客户端，禁用网关和区块提交。默认 GEMM 门槛为 m ≥ 1024、n ≥ 256、k ≥ 1024。
- Hetu [运行时](../runtime/) 使用 `unsloth/Meta-Llama-3.1-8B-Instruct`，修订 `a2856192dd7c25b842431f39c179a6c2c2f627d1`。整批输入 prompts.u32 为 1,536 × 2,000 个小端 uint32，SHA-256 为 `ce906f7acd67c0a7eaba356898a317eee67b50c30fab0b2557bcb932f2eadac2`。
- [采集驱动](drivers/) 供审查测量逻辑。pair.py 和 full.py 使用环境变量 PEARL_MODEL 指定本地权重，原测试机绝对路径已移除。pair.py 采集单条、25 条与评分，full.py 采集整批开关。hetu.py 和 fpfull.py 分别采集原生回放及整批。原始运行时指定 GPU 0 执行回放、GPU 1 执行整批。采集器会写同名文件，请在独立工作目录运行。
- 完整重跑需另备历史 cases.json、prompts.u32、expected.json、分词器辅助模块 inputs、NVML 封装 nvenergy、vLLM 工作进程扩展 native.OfflineControl 和模型环境。扩展在工作进程中切换 no_mining，按实际 noisy GEMM 的输入与权重形状计数。原始任务、模型权重、服务器配置和私有见证未公开。仓库支持独立复核记录，不能单独重建原始 GPU 环境。
