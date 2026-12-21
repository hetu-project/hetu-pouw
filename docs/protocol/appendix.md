# 技术附录与复验口径

本附录区分试验网新增消息与两轮历史测试记录。按第 09 节定义 H 和网络标识 N。下文等式给出字段顺序，逗号分隔的向量整体作为一个参数时用方括号表示。任务和分支编号从 0 起算。

## 17　试验网字段与签名对象

**试验网新增。** 摘要为 64 位小写十六进制字符串，Ed25519 公钥与签名分别为 32、64 字节的同格式编码。高度和余额使用非负整数并检查加乘不溢出。数组长度和顺序必须严格匹配。先验证语义，再对唯一编码求摘要。

### 计划、登记与锁定

定义 cfg、cat、rule 为模型配置、含题目与评分材料的目录、验收规则三份公开清单的文件 SHA-256。目录必须按位置固定类别、原始 token、两项目标、来源和背景行。下列符号仅用于消息编码。T、I、U、S 分别代表票号、输入、目的、来源。Go 任务中的 raw 是两条原始目标声明组成的数组。

    T = H("ticket/rc1", N, e, i)
    I = H("raw-prompt/v2", tokens)
    U = H("go-api-package-lookup", sorted(raw))
    S = H("source", sorted(raw))
    row[i] = [T, owner, kind, I, U, S]
    plan = H("plan/rc1", N, e, cfg, cat, rule, beaconChain, round,
             [reviewA,reviewB], [hLock,hOpen,hClose], B, P, rows)
    Y = H("original/greedy64/v1", y)
    C = H("original/checkpoint64/v1", pairs)
    L[i] = H("lock/rc1", plan, i, Y, C)
    root = H("finalized/rc1", L)

矿工签 L[i]。y 恰有 64 个整数，范围 0 至 128,255。pairs 为 32 对 BF16 张量摘要，每对按 Prefill 末行、63 个 Decode 行排序。轨迹键为 `H("trace/v1",Y,C)`。目的和来源按原始声明排序后计算，类别不参与去重键，防止同一题跨类重复登记。

### 终局约束

每个 N 和 e 只接受一个计划。指定的信标轮次也只分配给一个批次。宿主链必须在锁定终局之后才允许揭示，在揭示终局之后才允许复核。若无法证明按时终局，按失效处理。测试主机时钟没有这项权力。

## 18　揭示、复核与可复现的验收向量

按第 05 节得到有序的 25 个位置和 7 个上下文。以下 j 是入选顺序，i 是原位置。W 是信标随机字的固定宽度十六进制字符串。H 的域名与消息角色均区分大小写。

    O[j] = H("open/rc1", root, W, i, T, I, Y, C, arms)
    opened = H("opened/rc1", root, O)
    V = H("review/rc1", opened, states, grades)
    pay = H("settle/rc1", plan, root, W, opened, V, amounts)

每名中签者签署自己的 O[j]。非上下文票的 arms 取空数组。上下文票按分支号填五个 `[标识数组,层状态摘要,末层摘要,损失摘要]`。三项张量形状依次为 32×512×4,096、512×4,096 与 512，前两项 BF16，末项 FP32。

states 有 25 组 `[C,归一化状态摘要,全词表摘要]`，后两项形状为 64×4,096 和 64×128,256，均为 BF16。grades 对标准票固定为 0，对应用票使用 0 或 1 两种整数。两名复核者分别签 V。结算节点重新计算 amounts 中的 25 个整数，收款人由 plan 中对应位置决定。

### 互操作检查

| 输入变化 | 必须得到的结果 |
|---|---|
| 更改类别、模型、价格、收款人或截止高度 | 计划根改变，原锁定不可复用 |
| 抽签随机字落入拒绝区 | 终止，不能换轮次 |
| 合格答案改成围栏包裹的文本，模型复算仍一致 | 应用票降为基础档 |
| 未中签、证书不完整、已入账票再次提交 | 新增支付为零 |
| B = 10、P = 1,003，25 份全合格 | 支付 1,250，余 3 个单位 |

配套 `vectors.json` 包含历史抽签、分支标识和金额示例，`verify.py` 用整数复算。新消息使用独立的测试数据验证编码。历史签名不转为新签名。算例不执行链上交易。

## 19　证据清单与复验范围

### 可追溯的三组材料

| 编号 | 原始材料 | 可以复核的事项 |
|---|---|---|
| H1 | hetu-h100-accept 下的 evidence.json 与 stream/evidence.json | 两轮信标、样票、原文、检查点、评分与模拟判档 |
| H2 | 同目录 costs.json、paircheck.py、两轮 result/round | 基线、计时明细、数据包大小、双签与再次提交 |
| H3 | hetu-25-delivery 下的 history.json、tier_rules.py | 严格首次登记、历史样本及旧版升档行为 |
| P1 | pearl-pouw-analysis 下的 docs/problems/P01 至 P05 | 矩阵、覆盖、纯挖、规则一致性和精度实验 |
| P2 | 同项目 docs/mining-optimization-report.md | 历史整数版 H100 NVL 各负载和私有链验证 |
| P3 | [Pearl 白皮书](https://pearlresearch.ai/Pearl_Whitepaper.pdf)、[版本发布说明](https://github.com/pearl-research-labs/pearl/releases/tag/v1.6.2)、[改进提案库](https://github.com/pearl-research-labs/pips) | 协议目标、零知识见证与 FP8 版本边界 |

### 这次重新核对了哪些记录

在原工作区重新运行 H1 的 `check.sh`。账本合并后得到 15,360 个唯一登记键，50 条判级、42 条高档，重复新增 0，真实发行 0。两轮每轮六个文件各取一份合计 729,163 字节，其中最终证书 217 字节。复核还需要模型、目录及其他材料，证书长度不能代表全网流量。

历史 72 份旧登记再次提交全部被拦。另一组两批各 64 条的对照中，输入变化但目的相同，两次都合格的 23 份可避免重复计奖，也有 23 份第二次才合格的重试被挡住。这是严格去重的实际代价。

> 配套材料提供离线算例与本地证据文件摘要。摘要只确认核对的是同一份文件。真实 GPU 耗时、运营方独立性及主网终局仍需要新的外部证据。
