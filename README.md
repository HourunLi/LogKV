# SemanticLogKV（attach + Alpha + Beta + Gamma）

基于 LitGPT 的流式 KV 压缩。每次归档先用 attach 路由匹配旧簇，有空位时从未直连的 token（orphan）中选种开簇，
其余 orphan 按语义距离归簇。每个簇维护有界层级缓存。Alpha 在同一缓存预算内保留可替换的
短片段精确槽，尝试减少孤立事实被均值压缩的损失；Beta 在 Alpha 上增加旧簇新颖度评分，
以及簇内局部四进二的自适应切分，不增加持久 KV 预算。Gamma 修正 Alpha 延迟归档对旧内容的
重复压缩（只重排第 0 层），让饱和顶层合并最轻的相邻对，并在精确池选片段时给重复开头指令里
稀有 token 的片段加分（cue）。目标是固定簇数与窗口大小下 O(log N) 的推理 KV 存储。

本分支的 [8B Ulysses CPT 与评测](#ulysses-256k-cpt-与评测) 使用 attach 路由、Beta 自适应合并、
post-RoPE K 和组内共享顶层。K12 正式 CPT 使用零池。K24 正式 CPT 和随训长评使用 `per_token` 副本池。两份权重另用相同的 [K24 Alpha cache 配置](#k24-路由下的-checkpoint-对照)对照评测。

[1.7B 语义簇配置](exp/qwen1.7b-32k/arc_semantic_fast.yaml) 保留带 Alpha、Beta 和 Gamma 的 32K 实验路线。
它采用 K=12、2K recent/flush、256 个精确 token、64-token 片段上限、mid anchor 和一阶 attention。精确池从
原 B=128 的预算中扣除，实际阶梯宽度由代码计算。Beta 自适应合并与 Alpha 的新颖度打分有独立的开关。
精确池设为 0 时，Ulysses 的共享顶层配置仍通过 `log_kv_beta_adaptive_merge: true` 启用自适应合并。
`log_kv_semantic_unified_route: true` 用于 unified 路由对照，其他算法选项见 [共享算法规格](docs/algorithm-spec.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [共享算法规格](docs/algorithm-spec.md) | 缓存结构、attach / unified 路由、层级压缩、训推边界 |
| [Alpha 精确片段算法](docs/alpha-logkv.md) | 分段、打分、替换、预算，以及延迟归档 |
| [Alpha 精确检索定稿](#alpha-长评结果回收与研究计划) | [作业进度](#当前进度)、[只跑 main](#alpha-只跑-main-主评测)、[D/E/F/G/H 长评](#alpha-defgh-正式长评)、[P3 和 D11 正式长评](#p3-和-d11-正式长评)、[D18 正式长评](#d18-正式长评)、[8B 入池诊断 D1–D7](#8b-精确池入池诊断)、[128K 置换诊断 D8–D11](#128k-置换诊断)、[多目标检索 D12–D19](#128k-多目标检索)、[读取与解码 D20–D22-A](#多目标读取与解码)、[搜索对照 D22-B–D25](#多目标搜索对照)、[干预诊断 D26–D29-A](#greedy-路径干预)、[早期配对与重放记录（英文）](docs/alpha-predict-key-discussion.md)、[指标口径](docs/evaluation-metrics.md) |
| [Beta 算法与运行入口](docs/beta-logkv.md) | 新颖度评分、低失真切分、回放约束、训练与评测 |
| [Gamma 梯子修正与 cue](docs/gamma-logkv.md) | 延迟归档只重排第 0 层、顶层最轻对合并、同字节余量层、精确池的开头提示词与字面量选择、针的去向诊断 |
| [niahLogKV 学习保留打分](docs/niah-logkv.md) | 不看开头与问题的精确池打分头、合成检索数据、`train_retention.py`、惊异度准入与诊断、评测与 CPT 配置 |
| [分簇](#分簇) | [开簇结论与保留方案](#开簇结论与保留方案)、[P1 单卡实测](#离线标定与配对实验)、[实验 E 与双阈值实验 F](#实验-e-与双阈值实验-f)、[运行说明](docs/logkv-p1.md)、[32K B 交叉实验](#b-only-32k-交叉实验)、[结果判读](#如何判断是否需要留位或回收)、[Phase 2 B/E](#phase-2-32k-be-配对实验)、[Phase 2.6](#phase-26-七批影子阶梯)、[Phase 3](#phase-3-延迟开簇-231)、[Phase 3.1](#phase-31-留位成本与适应收益)、[Phase 3.2](#phase-32-跨文档留位验证)、[Phase 3.3](#phase-33-固定-23-簇对照)、[Phase 3.4a](#phase-34a-j-组离线容量复核)、[Phase 3.4b](#phase-34b-j-组真实影子阶梯)、[Phase 3.5](#phase-35-pair-2-跨文档验证)、[Phase 3.6a](#phase-36a-b-离线容量复核)、[Phase 3.6b](#phase-36b-pair-2-b-真实影子阶梯)、[Phase 3.7](#phase-37-pair-1-b-跨文档复核)、[Alpha F 与 B+ 正式长评](#alpha-f-与-b-正式长评)、[暂停方向与重启条件](#暂停方向与重启条件) |
| [统一路由实现](docs/semantic-unified-routing.md) | 可选 unified 路由的 Ward/半径公式、增量更新和数值约束 |
| [位置与注意力](docs/position.md) | pre-RoPE 内容、mid/multi 锚点、质量偏置 |
| [全程 SWA 对照](docs/swa-niah-comparison.md) | 同权重、同持久缓存字节预算的比较口径 |
| [评测指标与性能口径](docs/evaluation-metrics.md) | 常驻 KV 字节、显存峰值、训练吞吐和 prefill/decode 时延 |
| [Baseline 选型记录](docs/baselines.md) | 论文目标、候选分类、公开实现、优先级与公平比较 |
| [Ulysses 实现设计](docs/ulysses-implementation-plan.md) | 序列切分、KV head 交换、缓存重放和评测请求分配 |

## Ulysses 256K CPT 与评测

不同 Ulysses 组处理独立样本，训练继续使用 FSDP `FULL_SHARD`。

### 当前进度

**精确池与解码已定稿（2026-12-18）**　8B 精确检索采用 [P3 配置](#p3-和-d11-正式长评)，复用 K12 权重、K24 attach、P2048、`novelty_tok`、span32 和 2K recent/flush。正式长评沿用 `eval.sh` 的原有解码设置。128K RULER 均分从 F 的 43.67% 提至 P3 的 47.74%，主要收益来自多目标检索。[D29-A](#greedy-路径干预) 后停止本轮优化，D29-B 不启动。[定稿依据与适用范围](#alpha-长评结果回收与研究计划)

**8B 正式方案采用 [B 开簇](#开簇结论与保留方案) 和 [P3](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml) 精确池。** 复用 K12 零池 CPT 权重，推理用 K24 attach，不为换文留位。B+ 仅保留为共享层直写消融，正式方案关闭该开关。

下表记录 8B Ulysses 作业最近一次确认的状态。“已启动”表示有提交或运行记录，已结束作业的任务和长度覆盖以输出文件为准。

| 权重或训练 | 推理路由与任务 | 最近确认状态 | 入口 |
| --- | --- | --- | --- |
| K12 零池 CPT | 64 卡，256K，2,000 步 | 训练完成，权重可用 | [K12 训练](#k12-零池-cpt-与单机-smoke) |
| K24 副本池 smoke | 16 卡，训练 1 步并评测 | 已完成 | [K24 训评](#精确池运行命令) |
| K24 `P=1024 per_token` CPT | 64 卡，256K，2,000 步 | 训练完成，权重可用。随训 `per_token` 长评结果待确认 | [K24 训评](#精确池运行命令) |
| K12 | K12 零池 | 已结束 | [副本池命令](#精确池运行命令) |
| K12 | K12 P1024 `random` | 已结束 | [副本池命令](#精确池运行命令) |
| K12 | K12 P1024 `per_token`、`span` | 已有对照结果，1M 重跑完成情况待确认 | [per_token](#精确池运行命令) · [span](#副本池-span-长评) |
| K12 | K24 零池 | 已结束 | [迁移对照](#精确池运行命令) |
| K12 | K24 P1024 `per_token` | 已结束 | [迁移对照](#精确池运行命令) |
| K12 | K24 P1024 `span` | 已结束 | [span](#副本池-span-长评) |
| K12 | K12 P1024 Hybrid | 已有结果，初看优于同路由 `per_token` 和 `span` | [Hybrid](#alpha-hybrid-长评) |
| K12 | K24 P1024 Alpha `cache`、Hybrid | 两组已有结果，初看相近，`cache` 略占优 | [K24 配对](#alpha-hybrid-长评) |
| K12 | K24 Alpha P0，P2048 扩池 | 128K 之前的阶段结果明显提升 | [等预算对照](#k24-alpha-cache-等预算对照) |
| K12 | K24 Alpha P1，逐 KV group 独立选位 | 128K 之前的阶段结果下降 | [等预算对照](#k24-alpha-cache-等预算对照) |
| K12 | K24 Alpha P2，`span32` | 128K 之前的阶段结果明显提升 | [等预算对照](#k24-alpha-cache-等预算对照) |
| K12 | K24 Alpha D，P2048 `cache` span32 | 已有阶段结果，低于同预算 F | [D](#alpha-defgh-正式长评) |
| K12 | K24 Alpha E，P1024 `novelty_tok` span32 | 保留配置，未确认运行，不再排期 | [E](#alpha-defgh-正式长评) |
| K12 | K24 Alpha F，P2048 `novelty_tok` span32 | 128K 及以内优于 D 和 G，保留为全价置换和开簇对照 | [F](#alpha-defgh-正式长评) |
| K12 | K24 Alpha G，P2048 `novelty_tok` span16 | 已有阶段结果，低于 span32 的 F | [G](#alpha-defgh-正式长评) |
| K12 | K24 Alpha H，P1024 `cache` span16 | 保留配置，未确认运行，不再排期 | [H](#alpha-defgh-正式长评) |
| K12 | K24 Alpha F + P3，按实际用量计价 | **精确检索定稿**，32K–128K 已有结果 | [P3](#p3-和-d11-正式长评) |
| K12 | K24 Alpha F + D11，折价加单位得分约束 | 保留为消融，128K RULER 略低于 P3 | [D11](#p3-和-d11-正式长评) |
| K12 | K24 Alpha D18，P2048 局部联合置换 | 正式长评已反馈，与 P3 各有优劣，保留为对照 | [D18](#d18-正式长评) |
| K12 | K24 Alpha F + B+，早期成员直写共享层 | 仅用于存储消融，与 Alpha F 配对 | [F+B+](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_bplus.yaml) |
| K12 | 128K 多目标读取与搜索，P3 / D18 × Greedy / Beam 2 | D19–D25 已完成，Beam 2 仅用于诊断 | [搜索对照](#多目标搜索对照) |
| K12 | 128K P3 标准 Beam 2 与强制保留 Greedy | D26–D29-A 已完成，未采用自适应干预 | [干预诊断](#greedy-路径干预) |
| K24 | K24 P1024 Alpha `cache` | 已有阶段结果，较同推理配置的 K12 权重下降 | [更换权重](#k24-路由下的-checkpoint-对照) |
| K12 | K24 旧版 `seed_stop`，P1024 `per_token` | 已有同预算开关对照的阶段反馈，暂缓触发率核查和收益归因 | [复现命令](#精确池运行命令) |
| K12 | K24 旧版 `seed_stop`，P2048 `per_token` | 保留配置，启动情况未确认，暂缓追加验证 | [复现命令](#精确池运行命令) |
| K12、K24 | 8 卡跳过空共享顶层训练和评测 A/B | 待验证，正式权重均已可用 | [空顶层 A/B](#跳过空共享顶层与-8-卡-ab) |
| K24 | 8 卡共享题干评分 A/B | 待验证 | [共享题干 A/B](#共享题干评分与-8-卡-ab) |

K12 权重的 [K12 Alpha cache](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k12_p1024_alpha_cache.yaml) 和 [K48 Hybrid](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k48_p1024_hybrid.yaml) 保留为可选配置，未确认启动。表中 Alpha P1 指分组选位，与[单卡路由标定 P1](#离线标定与配对实验)分开记录。

- **K12 32K 首次合并诊断已完成。** 数字和 UUID 各筛 16 条，Dense 全部答对，各追踪 2 条零池 LogKV 错例。
  只有 `P=1024` 在两项任务里都达标。按 token 失真排序时，各有同层同 KV group 在两条错例上都保住至少
  三分之一的已合并答案 token，覆盖率至少是随机保留期望的 3 倍。数字有 3 个这样的层组，例如层 34、组 5
  保住 `2/5` 和 `4/6`；UUID 有 5 个，例如层 7、组 3 两次都是 `2/2`。分母只计该层组已合并的答案 token。[诊断判定](unused/niah_surprisal.py#L895)
- **K12 32K 端到端配对已完成。** 同一个 checkpoint、每项同样 32 条。三档常驻 KV 字节数与零池相差不到 0.1%。
  `P=1024` 合计救回 6 条、丢掉 2 条。失真排序相对随机入池的端到端收益仍待测。

| 任务 | P=0 | P=256 | P=1024 | P=1024 相对零池 |
| --- | ---: | ---: | ---: | --- |
| 数字 | 26/32 | 27/32 | 28/32 | 救回 3 条，丢掉 1 条 |
| UUID | 28/32 | 29/32 | 30/32 | 救回 3 条，丢掉 1 条 |

### Layer-major training at 256K

With eight Ulysses ranks, each rank projects Q/K/V for its 32K-token shard. One all-to-all gives each rank
one KV group and four query heads over the full 256K sequence. Each layer then runs 128 causal attention
blocks of 2,048 tokens. Once their outputs are assembled, a second all-to-all restores sequence sharding
for the output projection, residual and MLP. Both exchanges sit outside the 2K loop.
[Sequence-to-head exchange](litgpt/model.py#L1261) · [Output projection](litgpt/model.py#L1508)

Queries within a block run in parallel. Block B reads the cache left by block A, including A's routing
and merge decisions. Dense causal attention can submit both sets of queries together because all keys and
values are available and the mask determines visibility. LogKV reads individual recent entries and compressed
summaries for older history. During training, B's loss has gradients through its own Q/K/V. Reading A's
cached entries stops gradients even while those entries are still in the recent window. The Ulysses
exchanges themselves support backpropagation.
[Attention and cache commit](litgpt/log_kv_cache.py#L7911) · [Backward](litgpt/log_kv_cache.py#L7985)

### K12 零池 CPT 与单机 smoke

在 ModelArts 的仓库根目录运行启动脚本。运行环境使用 Bash 4+，沿用 `niahLogKV` 的 `torch218`、HF 缓存、CUDA 和 NCCL 设置。

| 作业 | ModelArts 资源 | 全局 batch | 优化器步 | 输出目录名 |
| --- | --- | ---: | ---: | --- |
| 正式 CPT | 8 节点 × 8 卡，8 个 Ulysses 组 | 8 | 2000 | `qwen8b-256k-ulysses-k12-gb8-2k` |
| 流程 smoke | 1 节点 × 8 卡，1 个 Ulysses 组 | 1 | 1 | `qwen8b-256k-ulysses-k12-smoke-batch1-eval` |

```bash
# 正式 CPT + 全量评测
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k12_gb8_2k.yaml

# 单机跑通训练、保存和六档长文本评测
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_smoke_batch1_eval.yaml
```

首次训练从 Qwen3-8B-Base 初始化，每组每个 microstep 读 1 条序列，梯度累积为 1。正式 CPT 支持从已有保存点续训。
正式 CPT 使用已有的 256K packed ProLong 数据，开训前检查 16,000 个不同数据块，训练预算约 41.94 亿 token。
第 400、800、1200、1600 个优化器步保存 `step_<步数>/`，同时更新根目录的续训 checkpoint。
第 2000 步在根目录保存最终 checkpoint。Smoke 读取 1 个数据块，在第 1 步结束后保存，关闭高频 `Host memory` 日志。
核对实际配置和输出路径可看启动日志中的 `Training batch` 和 `Training speed metrics`。流程 smoke 的输出目录以
`smoke-batch1-eval` 结尾，`profile-reuse-attention-u2-offload` 对应早期两卡一组的性能实验。

单机有三份只训练一步的 smoke 配置。8 卡组成一个 Ulysses 组，每个 microstep 共同处理一条 256K 序列。

| 配置 | 一次更新累计 | 用途 |
| --- | ---: | --- |
| [batch1](exp/qwen8b-32k/arc_ulysses_256k_smoke_batch1.yaml) | 1 条 | 最小前向、反向和优化器更新检查 |
| [batch4](exp/qwen8b-32k/arc_ulysses_256k_smoke_batch4.yaml) | 4 条 | 检查梯度累积、主机内存、CUDA 峰值和 offload 耗时 |
| [batch16](exp/qwen8b-32k/arc_ulysses_256k_smoke_batch16.yaml) | 16 条 | 验证单机 600 步 CPT 对照的单步负载 |

```bash
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_smoke_batch4.yaml
```

三份只训练的 smoke 均关闭 checkpoint 保存。验证训练、保存和评测联动时，使用上面的流程 smoke。
[单机 600 步对照](exp/qwen8b-32k/arc_ulysses_256k_k12.yaml) 使用全局 batch16 和 9,600 个不同数据块。
选块使用 LitData **全局索引**和固定 seed。三份只训练的 smoke 取 9,600 块清单的前缀，流程 smoke 单独选 1 块，
64 卡正式 CPT 单独选 16,000 块。只有对齐同一数据集、seed 和选择数量时，才比较启动日志的
`Ulysses block selection` SHA-256 与旧预计算的 `block_ids_sha256`。

Mac 可用 `python -m pytest -q tests/test_ulysses.py` 检查小模型的双进程通信、梯度和选块。
8 卡 CUDA 路径和 256K 峰值用 ModelArts smoke 验证。

`majob.sh` 检查最终 checkpoint 与 `checkpoint_meta.yaml` 的完成步数，再通过 `post_train_eval_config`
让 `eval.sh` 评测本次 `save_path` 下的权重。已有完成产物时，重跑同一命令直接进入评测。
单独运行 `eval.sh` 时可用 `EVAL_CHECKPOINT_DIR` 指向要评测的 CPT 目录。

### Qwen3-8B-Base 256K Dense CPT

在 ModelArts 的 `Ulysses` 仓库根目录，每个节点执行一次对应命令。两个入口都使用现有 `torch218`，关闭 TensorBoard，按步写入 `training_metrics.jsonl`。正式入口只训练。

```bash
# 单机 8 张 A800，比较 Flash 复用前后并更新一次，然后评测 32K、128K 和 256K
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_dense_smoke.yaml

# 4 节点 × 8 张 A800，正式训练 2,000 步
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_dense.yaml
```

正式配置继承 [P3 使用的 K12 零池 CPT](exp/qwen8b-32k/arc_ulysses_256k_k12_gb8_2k.yaml)，从原始 Qwen3-8B-Base 初始化。
复用 `longcontext/prolong/v2/8b_filtered` 的 256K LitData 缓存、seed 42 和按块 ID 确定的合成检索插入（概率 0.3，每次 2–8 个事实、1–3 个问题）。
两份配置都预检并选择 16,000 个不同块。可对照 P3 日志中的 `Ulysses block selection` 哈希核对选块顺序。
正式训练每 8 卡处理一条完整序列，4 组并行，累积 2 次梯度再更新一次参数。
每步仍处理 8 条序列，合计 2,097,152 个输入 token，2,000 步共 4,194,304,000 个。
使用 BF16、FSDP FULL_SHARD、逐层激活检查点和分块交叉熵。CUDA 上完整因果 GQA 仅允许 Flash SDPA，后端不可用时会报错。

Smoke 每次从 Base 开始，只取正式序列的第一条。先预热一次前向和反向，再用同一条 256K 样本和相同权重分别测量常规重算与 Flash 输出复用。
每次测量前清空梯度，只有最后一轮梯度用于唯一一次 AdamW 更新。若估算余量不足或检查点不支持复用，会告警并沿用常规重算的梯度。
在 `ckpt-logKV/qwen8b-256k-ulysses-dense-smoke/training_metrics.jsonl` 的最后一行查看 `dense_flash_probe`。
`baseline` 与 `reuse` 含最慢卡的前反向秒数、全局吞吐、GPU 分配和预留峰值、容器内存分段采样峰值、损失及梯度范数。
成功复用时 `reuse.saved` 与 `reuse.reused` 均为 36，`speedup` 只比较两次前反向。跳过时记录 `skipped`，不计算加速比。
Smoke 训练步计时只计一次取数、最终前反向和一次更新。单次对照未覆盖 32 卡正式训练的梯度累积和稳态吞吐。

Smoke 只保存更新后的模型权重和配置，供单卡 Dense 评测。每档只运行一条 `niah_turns`，不跑 main。
结果位于该目录的 `evaluate/dense_smoke/long32k`、`long128k`、`long256k`。重复启动会重写 smoke 权重，不要同时运行多个 smoke。
正式训练每 400 步保存一次，最终权重位于 `ckpt-logKV/qwen8b-256k-ulysses-dense/lit_model.pth`。
中断后用原命令续训，恢复时会核对 `checkpoint_meta.yaml` 中的 Dense 训练参数、LitData 索引和选块哈希。

**Dense 训练的速度与内存检查**

每组只由一张卡对应的进程读取并插入合成检索样本，随后广播含最后一个预测目标的完整 token 序列。
正式作业每次启动或恢复后先跑两步常规重算，让 AdamW 状态完成分配。第 2 步结束时，取所有卡中最小的估算显存余量。
若余量至少是全部 Flash 输出及反向所需 log-sum-exp 存储量的两倍，且逐层检查点支持选择性重算，
则从第 3 步开始保留这些张量，省去反向时的 Flash 前向重算。当前 36 层共约 9.14 GiB/卡，触发阈值约 18.28 GiB。
Smoke 在首次更新前额外为两份 AdamW 动量预留空间。实际峰值还受 CUDA 工作区、通信和分配器影响。

在 `training_metrics.jsonl` 中查看 `train/flash_reuse_layers`（0 或 36）、`train/step_time_s`、`train/tokens_per_sec`、
`train/peak_memory_reserved_bytes` 和 `train/min_estimated_cuda_headroom_bytes`。Linux cgroup 可读时，
`train/max_host_sampled_run_peak_bytes` 是各节点从启动至当前的最大容器内存采样值，采样间隔 1 秒。
加载和保存的耗时、峰值单独输出到日志。每个中间保存点只收集一次完整 FSDP 状态，复制为独立的最新权重。
单文件续训使用内存映射，要求挂载支持 mmap。映射的文件页也可能计入容器内存。

### K12 零池 CPT 自带的评测

正式配置先跑完整主线和主线 NIAH，再跑 32K、64K、128K、256K、512K、1M 六档。每档模型窗口为目标长度加
1,024 token，默认以 32K 为 YaRN 原始长度，32K 档使用原始 RoPE，其余五档的 YaRN factor 为 2、4、8、16、32。
长文本包括 RULER、BABILong、LongBench v2、逐轮问、总 PPL、Books PPL 和 InfiniteBench。
InfiniteBench 跑到 256K，RULER SQuAD 跑到 128K。主线使用完整样本，长文本每任务默认上限 100 条。
结果写入 `evaluate/ulysses_zero_pool_k12/`。 [正式评测配置](exp/qwen8b-32k/eval_ulysses_k12.yaml)

五组副本池主对照复用已完成的 K12 权重，使用 64K–1M 五档长评。[精确池运行命令](#精确池运行命令)

Smoke 的主线只取 PIQA 和 32K `niah_single_2` 各 1 条，六档长文本各评 1 条 `niah_turns`，验证长上下文预填充和
在同一份 KV 缓存上逐轮生成。结果写入 `evaluate/ulysses_zero_pool_k12_smoke_long/long<L>/`。
从结果 JSON 的 `inference_metrics.generate_until[0].context_len` 核对模型实际处理的上下文 token 数。
[Smoke 评测配置](exp/qwen8b-32k/eval_ulysses_k12_smoke.yaml)

### 分块预填充与 LogKV 缓存

K12 和 K24 训练按层执行，每 8 卡组成一组处理一条 256K 序列。训练后的评测使用 `ulysses_size: 1` 和
`eval_prefill_chunk: 32768`，每卡独立处理一条请求。每个 32K 块跑完所有层，再用各层已有的 KV 缓存处理下一块。
最后一块按实际长度运行。各层内部按 2K 块完成因果 attention 和缓存更新。
启动日志打印实际的外层块长。设置为 0 时，整段 prompt 在一次前向中按层执行。
未设置该字段时，评测读取 `LOGKV_EVAL_PREFILL_CHUNK`，缺省值为 0。
[评测入口](eval.py#L1738) · [单卡参考](exp/qwen8b-32k/eval_ulysses_k12_reference.yaml)

每层、每条序列、每个 KV group 都独立维护三部分历史。

1. **近期窗口。** 保留最近 2K token 的独立 K/V。窗口溢出时，最早的 token 经 attach 路由按语义距离和位置分到
   各簇，以质量 `w=1` 的条目进入簇的私有阶梯。空闲簇可接收远离现有簇的 token。
2. **私有阶梯。** 低层溢出时，Beta 按簇内顺序对四个条目选择切分，合成两个向上推。摘要保存按质量加权的
   K（已应用 RoPE）和 V，同时记录质量与位置统计。质量 `w` 是该条目代表的原始 token 数，attention 读摘要时给 logit 加 `log(w)`。
3. **共享顶层。** 同一 KV group 的簇共享顶层容量。最后一个私有层的溢出条目先写入空槽。顶层满时，在各簇的
   相邻条目对里选总质量最小的一对合并，腾一格放入新条目。刚到顶层的条目可以仍是 singleton。
   [Attach 路由](litgpt/log_kv_cache.py#L5324) · [阶梯和顶层](litgpt/log_kv_shared.py#L18)

### 跳过空共享顶层与 8 卡 A/B

K12 和 K24 的训练与评测默认在构造 attention 前缀时跳过尚未写入的共享顶层。每层首次写入共享顶层后恢复原有打包路径，
缓存重置后重新跳过。CPU 小模型已对照训练 loss、梯度、缓存状态，以及评测逐选项 log-prob 和 greedy 标志。
目标 GPU 上的端到端加速仍待实测。[前缀打包计划](litgpt/log_kv_cache.py#L6816)

在 ModelArts 单机 8 卡作业的仓库根目录运行所需的一行。K12 和 K24 正式 checkpoint 均已可用于评测 A/B。
脚本依次跑基线和优化版，日志、训练指标和逐选项结果写入 `empty_tier_*`。

```bash
bash logkv_empty_tier_ab.sh train k24
bash logkv_empty_tier_ab.sh eval k24
bash logkv_empty_tier_ab.sh train k12
bash logkv_empty_tier_ab.sh eval k12
```

训练每轮用 Ulysses 8 跑 3 个 256K 步，比较第 2、3 步的 `Time (slowest rank)` 之和。评测每轮用同一 checkpoint 和同一批 16 道
`longbench2_code` 题，保持一卡一条、32K 分块及共享题干评分，比较 `Loglikelihood wall time`。逐选项结果见
`baseline_samples.json` 和 `skip_empty_samples.json`，按 `doc_id` 核对 log-prob 和 greedy。加速比用基线耗时除以优化版耗时。
[A/B 脚本](logkv_empty_tier_ab.sh)

### 共享题干评分与 8 卡 A/B

单卡 LogKV 选择题默认在分卡前合并题干相同的单 token 选项。一次前向用题干加一个真实候选维持原输入长度，从同一行
logits 计算各选项的 log-prob 和 greedy 标志，再按原请求顺序返回。多 token 选项单独评分，`LOGKV_EVAL_SHARED_PREFILL=0`
可恢复逐选项前向。CPU 上用 8 个进程验证了 16 道合成题，零池和副本池均把评分前向从 64 次降到 16 次，逐选项分数和
greedy 标志一致。
[评分实现](eval.py#L2006) · [计时口径](docs/evaluation-metrics.md)

在 ModelArts 单机 8 卡作业的仓库根目录运行。脚本读取现有 K24 checkpoint，对同样 16 道 `longbench2_code` 题
依次跑逐选项基线和共享前向，使用 256K 档配置。

```bash
bash eval_shared_prefill_ab.sh
```

两轮日志和逐选项结果写入 `shared_prefill_ab.*`。用 `Loglikelihood wall time` 比较评分耗时。
在 `baseline_samples.json` 和 `shared_samples.json` 中按 `doc_id` 对齐，核对 `filtered_resps` 和由分数选出的答案。
正式评测可直接沿用原启动命令。[K12 启动入口](#k12-零池-cpt-与单机-smoke) · [K24 启动入口](#精确池运行命令)

### 1M 单卡显存与位置同步

按 BF16、batch 1 和 32K 分块核算，K12 零池与 K24 副本池的 36 层常驻 LogKV 均约 5.8 GiB。正常 Flash Attention 路径下，
prefill 和长文本 PPL 的张量峰值约 24–25 GiB，评测阶段可按 30 GiB 预算。若完整 checkpoint 含 BF16 权重和 AdamW
两份 BF16 动量，GPU 加载阶段约 61.5 GiB。以 80 GiB 容量计，评测预算余约 50 GiB，加载阶段的张量余量约 18.5 GiB。
这些是静态估算，目标卡的显存峰值和 A/B 耗时仍待实测。[评测加载代码](eval.py#L1435)

外层 32K 块中，每层保留位置连续性校验，每 2K 写缓存仍回读位置。单条 256K / 1M 输入的 36 层 prefill 分别有
288 / 1,152 次校验和 4,608 / 18,432 次写缓存回读。路由 overlap 的延迟写入分支要求单次前向至多 2K tokens，
完整 32K 块仍会执行这两条路径。位置优化待目标 GPU 计时后再评估。
[延迟写入条件](litgpt/model.py#L224) · [位置回读](litgpt/log_kv_cache.py#L6433)

### 精确副本池

选副本要回答的是“这次压缩把哪个 token 表示得最差”。query cue 和语言模型 surprisal 都可以给其他缓存方法选 token，
而且当前层更新时还没有最终层的 logits。用实际合并产生的失真评分，训练和评测都可以逐层做出相同规则的决定。

- **入池。** 私有层 Beta 合并和共享顶层实际合并时，若一个 singleton 首次进入多 token 摘要，就提名它原来的
  K/V。仅搬到顶层空槽时也保持 singleton。评分只用本次合并，`per_token` 把 token 的 K 和 V 到新摘要的平方残差
  分别按合并输入的质量加权平均能量归一化，再相加。Beta 用整个切分输入，顶层用被选中的一对。
- **保留和淘汰。** 每次 flush 结束时，新候选和已有副本在本层、本样本、本 KV group 内竞争 `P` 个槽。不同组可以保留不同位置。两个单位质量条目
  合成一个时共用失真分数，按位置和固定 seed 打破平局。`random` 用位置和 seed 排序，`one_per_pair` 在排序前对
  这种二元合并只提名一个成员。淘汰时直接回收槽位，阶梯继续保有原来的质量和位置统计。attention 同时读摘要和
  入池副本，因而给该 token 额外权重。
- **预算和训练重放。** `log_kv_copy_pool_tokens` 指每层、每个 KV group 的槽数。分配器缩小零池配置的阶梯宽度
  `B′`，为副本 K/V 和元数据腾出同一常驻字节预算。训练模拟 group-32 INT8，评测用实际 `direct_int8` 存储。
  前向记录写入的槽和副本，checkpoint 重算与反向重放这些写入。“精确”指缓存存储精度下保留单 token 的 K/V。
  [评分和选槽](litgpt/log_kv_copy_pool.py) · [字节分配](litgpt/log_kv_int8.py#L31) · [缓存重放](litgpt/log_kv_cache.py#L5732)

### 精确池运行命令

以下五组长评于 12-08 确认启动，最新状态见[进度表](#当前进度)。每条命令对应一个独立 ModelArts 作业，复用同一个 K12 CPT 最终 checkpoint，
跑 64K、128K、256K、512K、1M 各档支持的全部长文本任务。五组均为一卡一条，实际输入超过 32K tokens 时自动分块。两组迁移评测在推理时使用 K24 路由。
[长文本数据准备](docs/eval-512k-1m.md) · [评测指标](docs/evaluation-metrics.md)

```bash
# K12 路由，P=0 / P=1024 per_token / P=1024 random
EVAL_LENGTHS=64k,128k,256k,512k,1m EVAL_MAIN=0 \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_copy_pool_k12_p0_per_token.yaml
EVAL_LENGTHS=64k,128k,256k,512k,1m EVAL_MAIN=0 \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_copy_pool_k12_p1024_per_token.yaml
EVAL_LENGTHS=64k,128k,256k,512k,1m EVAL_MAIN=0 \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_copy_pool_k12_p1024_random.yaml

# K12 权重 + K24 路由，P=0 / P=1024 per_token
EVAL_LENGTHS=64k,128k,256k,512k,1m EVAL_MAIN=0 DIAG_ARGS='--log_kv_copy_pool_tokens 0' \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_cache_probe.yaml
EVAL_LENGTHS=64k,128k,256k,512k,1m EVAL_MAIN=0 DIAG_ARGS='--log_kv_copy_pool_tokens 1024' \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_cache_probe.yaml
```

回收结果时按任务、长度和样本配对，优先看 `niah_multikey_1/2/3` 的救回和丢失，核对 1M 的单卡峰值显存和实际输入长度。
`P=0 → 1024 per_token` 衡量精确池收益，`1024 per_token → 1024 random` 对照失真排序与随机准入。

**旧版 Seed Stop 长评（保留复现入口）。** 暂缓追加实验和调阈值，已有结果保留，已启动的作业可自然结束。
两份配置均使用同一个 K12 checkpoint、K24 路由和 `per_token` 副本池，均开启旧版 `seed_stop`。
P1024 的关闭组见上方同预算的 `cache_probe` 命令。P2048 同时改变副本池和阶梯宽度，须单独比较。
显式设置的 `EVAL_CHECKPOINT_DIR` 优先。否则先在训练作业的 `/home/ma-user/work/bucket-pangu-green/` 挂载查找权重，
再查 Notebook 的 `/data/` 挂载。两组结果分别写入选中 checkpoint 下的 `evaluate/` 子目录。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_seed_stop.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_seed_stop.yaml
```

K24 精确池训评另用以下入口。16 卡 smoke 已结束，配置为训练 1 步并评每任务 1 条。64 卡正式 CPT 已完成。训练配置在 2,000 步后接续 `per_token` 长评，其结果待确认。正式 checkpoint 写入 `qwen8b-256k-ulysses-k24-gb8-2k-copy-pool`，自动评测结果写入该目录的 `evaluate/ulysses_copy_pool_k24/`。

```bash
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k24_copy_pool_smoke_16gpu.yaml
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml
```

### 副本池 span 长评

两组复用 K12 CPT 最终权重。K12 路由已有对照结果，1M 重跑完成情况待确认。K24 路由评测已结束。
副本池 `span` 在实际合并后，以高失真 token 为锚点组段，按每个 KV group 的 `P=1024` 槽数保留副本。以下是 K12 的 256K–1M 命令和 K24 的默认六档入口。结果分别写入 checkpoint 下的 `evaluate/ulysses_copy_pool_k12_p1024_span/` 和 `evaluate/ulysses_k12_checkpoint_k24_p1024_span/`。

```bash
EVAL_LENGTHS=256k,512k,1m EVAL_MAIN=0 \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_copy_pool_k12_p1024_span.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_span.yaml
```

### Alpha Hybrid 长评

K12 权重配 K12 路由的 Hybrid 使用 `B′=728`。同一权重配 K24 路由的 Alpha `cache` 与 Hybrid 均使用 `B′=364`。三组均为 `P=1024`，配置覆盖 32K、64K、128K、256K、512K、1M，每张卡独立处理一条请求。

Alpha 在归档前按连续片段做准入。`cache` 用原生分数决定尝试顺序、换出对象和置换门槛。Hybrid 用 `predict_key` 决定尝试顺序，置换双方仍按 `cache` 分数估值。配对结果用来衡量同一个 Alpha 池中尝试顺序的影响。按任务和长度对齐结果，支持逐样本输出的任务按[检索策略诊断流程](#检索策略诊断流程)统计。

```bash
# K12 路由
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k12_p1024_hybrid.yaml

# K24 路由
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_hybrid.yaml
```

各组写入所用 checkpoint 的 `evaluate/<eval_tag>/long<长度>/`，按路由和策略分开保存。

#### K24 路由下的 checkpoint 对照

阶段反馈显示，使用 K24 权重时评测表现较 K12 权重下降。两组固定 K24、P1024、B′=364、2K recent/flush、64-token 片段上限、共享选位、32K 外层分块和六档长评任务。均关闭 Hybrid 和副本池。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k24_checkpoint_k24_p1024_alpha_cache.yaml
```

新配置从 `qwen8b-256k-ulysses-k24-gb8-2k-copy-pool` 读取权重，优先使用训练挂载，找不到时检查 Notebook 的 `/data` 挂载。若设置了 `EVAL_CHECKPOINT_DIR`，它会覆盖配置，请核对启动日志的 `Checkpoint` 行。

按任务、长度对齐两份权重各自的 `evaluate/ulysses_k12_checkpoint_k24_p1024_alpha_cache/` 和 `evaluate/ulysses_k24_checkpoint_k24_p1024_alpha_cache/`。有逐题记录时再核对样本 ID 或 prompt 哈希，统计 K12 → K24 的救回、回退与净增。K12 CPT 用零池，K24 CPT 用 P1024 `per_token` 副本池，因此差异反映整套训练配方产生的权重差异，无法单独归因于训练簇数。

#### K24 Alpha cache 等预算对照

以下三组分别与 **K12 权重 + K24 路由** 的 `alpha_cache` 比较，沿用 2K recent、2K flush 和原生入池评分。按 32K、64K、128K、256K、512K、1M 顺序，选择不超过同长度基线常驻 KV 字节数的最大整数 B′。核对结果时查看 `cache_budget.persistent_cache_bytes`。

| 组别 | 相对基线的改动 | B′ |
|---|---|---|
| P0 | 精确池从 1024 增至 2048，梯子相应缩窄 | 350、354、356、357、358、358 |
| P1 | 每个 KV 组独立选择 1024 个位置，计入额外的位置、有效位和偏移表 | 363 |
| P2 | 自然片段长度上限从 64 降至 32，P 保持 1024 | 364 |

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_cache.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache_per_group.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache_span32.yaml
```

#### Alpha 只跑 main 主评测

在 ModelArts 仓库根目录选择一条命令运行。`MAIN_ONLY=1` 让 [eval.sh](eval.sh) 只执行一次主评测，跳过独立 NIAH 阶段和 32K–1M 六档长评。五组都复用 K12 零池 CPT checkpoint，保留各自的 K24 路由、P2048、span32 和算法开关。

```bash
# F 全价置换基线
MAIN_ONLY=1 bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml

# P3 放宽置换成本
MAIN_ONLY=1 bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml

# D11 单位得分约束
MAIN_ONLY=1 bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d11.yaml

# D18 局部联合置换
MAIN_ONLY=1 bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d18.yaml

# B+ 在 F 上启用共享层直写
MAIN_ONLY=1 bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_bplus.yaml
```

- **任务选择。** 这五份 YAML 都继承了 `benchmark: none`。单设 `EVAL_MAIN=1` 会跳过空主线并继续长评。`MAIN_ONLY=1` 会恢复默认的 49 项主任务，其中 `niah_turns_32k` 和 `long_ppl_books_32k` 为可选项。主评测默认不限样本数。
- **指定子集。** YAML 已指定主任务时沿用该清单，也可以在文件名后追加 `piqa,boolq` 等逗号分隔的任务名。不要同时设置 `NIAH_ONLY=1`。
- **结果目录。** 主评测写入 checkpoint 下的 `evaluate/<eval_tag>/`，既有六档长评保留在各自的 `long<长度>/` 子目录。启动日志应显示 `MAIN_ONLY=1`。

#### Alpha D/E/F/G/H 正式长评

五组复用 K12 零池 CPT 的 `qwen8b-256k-ulysses-k12-gb8-2k`，使用 K24 attach，关闭旧版 `seed_stop`。保持 32K 外层 prefill 分块、2K recent 和 2K flush。每层在片段离开 recent 时统一选位，各 KV 组共享位置，未入池或被换出的片段才归档。关闭 Hybrid、cue 和归档后的副本池。

| 组别 | 评分 | 精确槽 P | 片段长度上限 | 主要对照 |
|---|---|---:|---:|---|
| D | `cache` | 2048 | 32 | 对 P0 看缩短片段的增益，对 P2 看等预算扩池的增益 |
| E | `novelty_tok` | 1024 | 32 | 对 [P2](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache_span32.yaml) 只切换评分，验证小池下的收益 |
| **F** | `novelty_tok` | 2048 | 32 | B+ 消融的全价对照。对 D 只切换评分，检验扩池后是否仍有收益 |
| G | `novelty_tok` | 2048 | 16 | 对 F 只降低片段长度上限，检验更细切分的收益与开销 |
| H | `cache` | 1024 | 16 | 对 P2 只降低片段长度上限，验证原生评分下更短片段的效果 |

以下命令用于在 ModelArts 仓库根目录复现各组。E 使用独立的 span32 配置，旧 P1024 span64 配置保留供复核。显式设置的 `EVAL_CHECKPOINT_DIR` 优先，否则先查训练挂载 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV`，再查 Notebook 的 `/data/lihourun/ckpt-logKV`。比较前确认启动日志里的 checkpoint 步数相同。

```bash
# D
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_cache_span32.yaml
# E
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_novelty_tok_span32.yaml
# F
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml
# G
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span16.yaml
# H
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache_span16.yaml
```

五组沿用同一套任务和样本设置，按 32K、64K、128K、256K、512K、1M 运行，分别写入 `evaluate/<eval_tag>/long<长度>/`。D、F、G 的 B′ 依次为 350、354、356、357、358、358，E、H 各档均为 364。核对输出配置中的 `log_kv_alpha_score` 和实际常驻字节。

`log_kv_alpha_score` 省略时为 `cache`。选择 `novelty_tok` 时，[D7 评分](#8b-精确池入池诊断)替换新旧片段的原生评分，不再叠加 Beta 新颖度。分段、未闭合尾段保护、旧闭合段 1.1 倍加成、整段置换和 Beta 自适应合并保持不变。尚无有效簇中心时评分全为零，沿用原有同分处理。P2048 可容纳整个首批，因此第二批评分时也可能还没有可用中心。

#### P3 和 D11 正式长评

两组都继承 [Alpha F](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml)，分别使用不同的[置换计价规则](docs/alpha-logkv.md#alpha-f-的置换成本对照)。固定 K12 零池 CPT 权重、K24 attach、P2048、`novelty_tok`、span32、共享选位和 2K recent/flush，关闭旧版 `seed_stop`。三组都整段换出，已闭合旧段保留 1.1 倍加成。

| 组别 | `log_kv_alpha_swap_policy` | 空位不足时如何决定是否置换 |
|---|---|---|
| F 基线 | `full`（默认） | 新段总分须严格超过所有拟换出段的总分 |
| [P3](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml) | `p3` | 从完整成本中扣除最后一个换出段多腾出的槽数乘以该段单位得分 |
| [D11](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d11.yaml) | `p3_guard` | 保留所有按 F 能通过的置换。仅当新段单位得分严格高于每个拟换出段时，才允许按 P3 折价 |

精确检索定稿使用第一条命令。第二条复现 D11 消融。两者在模型前向中执行置换，无需 D9 归档或证据位置。正式 P3、P3 Full、DH Exact First 和四档 DH Exact First No Log 均在 P2048 内固定保留开头 16 个 token，剩余 2032 个槽位用于片段选择。F、D11 和 D18 仍为 0 个 sink。下表历史结果均在 0 个 sink 下取得，当前 P3 与 F、D11 的差异还包括 sink 设置。

两个四档 DH Exact First 入口均优先借用共享页保留原始行，再[按需合并](docs/evaluation-metrics.md#p3-摘要质量与注意力消融)。No Log 仅去掉读取时的 `log(w)` 偏置。

```bash
# P3 精确检索定稿
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml
# D11 消融对照
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d11.yaml
```

- **长度与任务。** 32K、64K、128K、256K、512K、1M 的 B′ 依次为 350、354、356、357、358、358。沿用 F 的每任务 100 条上限，覆盖 Long PPL、Books PPL、BABILong、NIAH Turns、LongBench2、RULER 和 InfiniteBench。InfiniteBench 截至 256K，RULER SQuAD 截至 128K。
- **结果目录。** 在 checkpoint 目录下按 `evaluate/<eval_tag>/long<长度>/` 回收。F 的标签为 `ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32`，P3 和 D11 分别追加 `_p3_sink16`、`_d11`。上述四个启用 sink 的入口均给原标签追加 `_sink16`。同一档同时收集主任务和 RULER 的结果文件，核对启动日志中的 `alpha_swap_policy`。

**128K 正式结果。** 分数取自 `eval.sh`，下表以百分数表示。D13 按 `prompt_hash` 对齐 Multivalue、Multiquery 和 Single 2 各 100 题。两项多目标任务各有 400 个目标，括号内为四个目标全中的题数。

| 策略 | AVG_RULER | Single 2 | Single 3 | Multikey 1 | Multivalue（全中题） | Multiquery（全中题） |
|---|---:|---:|---:|---:|---:|---:|
| F | 43.67 | 36 | 87 | 32 | 36.00（4） | 34.25（0） |
| P3 | **47.74** | 33 | 98 | 43 | **60.25（23）** | **47.50（5）** |
| D11 | 46.93 | 32 | 96 | 42 | 56.75（20） | 44.75（3） |

相对 F，P3 和 D11 的 RULER 均分分别提高 4.07 和 3.26 个百分点，Single 2 反而下降 3 和 4 个百分点。Multikey 2/3 仍只有 6%–8%。[D8–D11](#128k-置换诊断)专门筛选了 Single 2，不能用这批题推断整套 RULER 的收益。

**其他任务的阶段反馈。** 32K 提升较全面，64K 的 NIAH Turns 以 D11 表现更好。已查看各长度的 PPL 数值略降，方向有利。64K、128K 的 BABILong 和 LongBench v2 略有回退。这里仅记录趋势，待按任务回收具体分数并区分两类 PPL。

#### D18 正式长评

[D18 配置](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d18.yaml)继承 [P3](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml)。D18 显式保留 `log_kv_sink_tokens: 0`，置换策略为 `p3_joint`。每次更新先执行 P3，再对本次成功置换涉及的片段和随后回填的片段做[局部联合选择](docs/alpha-logkv.md#d18-局部联合置换)。实际写回选中的整段，后续更新沿用新的池状态。

在 ModelArts 仓库根目录运行。复用 K12 零池 CPT checkpoint，固定 K24 attach、P2048、`novelty_tok`、span32、共享选位、2K recent/flush 和 P3 的解码设置。无需 D19 归档，也不启用 D22-B 的 Beam Search。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d18.yaml
```

- **范围。** 32K、64K、128K、256K、512K、1M 的 B′ 依次为 350、354、356、357、358、358。沿用 [P3 全套任务](#p3-和-d11-正式长评)和每任务 100 条上限，包括两类 PPL、BABILong、NIAH Turns、LongBench2、RULER 和 InfiniteBench。InfiniteBench 截至 256K，RULER SQuAD 截至 128K。
- **回收。** 核对启动日志的 `alpha_swap_policy=p3_joint`，在 checkpoint 下的 `evaluate/ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d18/long<长度>/` 收集主任务和 RULER 结果。直接复用相同条件下的 `_p3` 目录结果。

**正式长评结论（定性）。** D18 与 P3 在不同任务上各有优劣，未观察到足以替换 P3 的稳定增益。这里不推算各档分差或覆盖范围。[D19](#128k-多目标检索) 的 64 题和 [D22-B、D23](#多目标搜索对照) 的解码对照单列，不并入正式长评分数。

#### Alpha F 与 B+ 正式长评

[新配置](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_bplus.yaml)继承 [F](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml)，只增加独立输出标签和 `log_kv_alpha_bplus: true`。该开关默认关闭，原 F、P3、D11、D18 均沿用原路径。B+ 仅供推理评测，复用 K12 checkpoint、K24 attach、P2048、span32、`novelty_tok` 与 `full` 置换，保持 `seed_stop` 关闭。

**写入规则。** 每层、每个样本、每个 KV group 在首次有 token 离开精确池或未入池而归档时，按本批路由分配量选出最忙的簇，并列取编号最小者。首批全部留在精确池时继续等待。按归档批次、批内按原位置，累计将该簇前 B′ 个成员直接写入共享顶层，跳过私有阶梯。延迟换出的旧 token 按归档时机计入，不取回先前写入的行。额度用完后恢复普通写入，换样本重新计数。共享层按原规则在同簇内合并，直写不保证永久独占。开簇和中心更新规则不变，未新增 KV 槽。

两组配置覆盖 32K–1M 六档，B′ 依次为 350、354、356、357、358、358。以下为 ModelArts 复现命令。已启动的作业无需重复提交，已有同条件 F 结果可直接复用。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_bplus.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml
```

**对照与判读。** 核对启动日志的 `alpha_bplus=True` 和 `alpha_swap_policy=full`，按 `evaluate/<F 标签>_bplus/long<长度>/` 与原 F 目录配对。先看 32K–128K 的跨段问答、多文档推理和两类 PPL，再看 256K–1M 是否持续，同时检查检索回退、prefill、decode 和显存。按相同 checkpoint 步数、任务版本、样本 ID 或 prompt 哈希核对，逐题统计救回、回退和净增。B+ 提前启用共享层读出，槽位预算相同也可能改变耗时。

**B+ 仅作消融。** 用 [F+B+](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_bplus.yaml) 与 [Alpha F](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml) 配对，两者都用 `full` 整段计价，开簇和精确池相同，可单独检验共享层直写。直接与 P3 比较会同时改变置换计价和摘要写入，无法把分差单独归因于 B+。

[Phase 3.6b](#phase-36b-pair-2-b-真实影子阶梯) 和 [Phase 3.7](#phase-37-pair-1-b-跨文档复核) 在固定 B 输入、P1024 `per_token` 下每组最多直写 356 条。F+B+ 长评使用 P2048，32K 时每组最多直写 350 条。Alpha 会改变归档顺序和入选成员，模型也会直接读取 B+ 缓存。仅凭影子实验的重建改善，无法判断长文理解是否受益。

### Alpha 长评结果回收与研究计划

**精确检索采用 P3，解码沿用正式评测协议。** 本轮只确定 8B 精确检索的评测配置，训练和库默认值保持原样。复现使用[上方 P3 命令](#p3-和-d11-正式长评)，未指定评分和置换时仍为 `cache` 和 `full`。

- **入池。** 片段离开 recent 时，各层先用 `novelty_tok` 衡量 Key 相对已有簇中心的新颖度，跨 KV 组共享选位。选中的片段只占精确池，落选或淘汰后才进入梯子。[D5–D7](#8b-精确池入池诊断) 在 P1024、span64 下验证了评分收益。128K 及以内的[正式对照](#alpha-defgh-正式长评)支持 P2048 的 F 组，评分优于同预算 D，span32 优于 G 的 span16。
- **置换。** P3 整段换出，只对实际占用的腾出槽位计价。在 128K 正式长评中，相比全价 F，Multivalue 和 Multiquery 分别提高 24.25 和 13.25 个百分点，Single 2 下降 3 个百分点。F 保留为全价对照，D11 和 D18 保留为消融。池内总分、局部救回和完整留存层数用于解释结果，选型看真实生成的总召回、全中率、错误输出和成本。
- **解码。** [Beam 2](#多目标搜索对照) 能提高部分检索成绩，也增加了解码开销。[保护 Greedy 和首次决策](#greedy-路径干预)未能稳定兼顾总召回、全中与错值控制。保持各方案的正式解码条件一致，避免把额外搜索收益计入 KV 压缩。
- **收束范围。** 当前 `eval.sh` 支持的四种置换规则均已有正式长评反馈。E、H 属于已有评分和容量、段长的对照，不再追加精确池长评。分层分配 P、加入 V 残差和调整旧段加成均未纳入定稿。分簇与语义中心继续以 [Alpha F](#alpha-f-与-b-正式长评) 为独立对照，B+ 检验共享层写入，单独判断长文理解收益。

**结果边界。** 32K–1M 是配置覆盖范围，256K、512K、1M 未核实的分数不外推。整理已有结果时按权重、实际常驻 KV 字节、解码、任务、长度和样本对齐，区分不支持、缺结果与零分。PPL、速度和显存按[指标口径](docs/evaluation-metrics.md)分列。

下表四组均与 [K12 权重、K24 路由、P1024 Alpha cache](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml) 比较。
P0–P2 的阶段反馈来自 128K 之前已看到的结果。各任务分数和其余长度的覆盖情况按 `evaluate/<eval_tag>/long<长度>/` 核对。

| 早期对照 | 定性阶段反馈 | 比较范围 |
|---|---|---|
| P0 扩池 | P=2048 明显提升 | 总字节预算不变，梯子宽度随精确池容量调整 |
| P1 分组 | 每个 KV group 独立选择 1024 个位置后表现下降 | 同时改变组内评分和位置共享，[留存重放](unused/niah_needle_trace.py)只支持共享选位 |
| P2 短片段 | `span32` 明显提升 | 固定 P1024，缩短片段上限 |
| K24 权重 | 同一 K24 推理配置下，K24 权重较 K12 权重表现下降 | 训练时的簇数与副本池也有差异 |

### K12 32K 精确池诊断

**已完成。** 数字和 UUID 的首次合并诊断，以及三档池容量的端到端配对，结果见 [当前进度](#当前进度)。首次合并记录为
`first_merge_32k_numbers.jsonl` 和 `first_merge_32k_uuid.jsonl`。端到端结果按池容量写入 `evaluate/ulysses_copy_pool_k12_niah_32k/`。
三组 `eval_copy_pool.sh` 命令均使用 32K 的外层块长。32K NIAH 的 prompt 通常用一次 prefill 处理完，再逐 token 生成。

```bash
# 首次合并诊断
bash niah_diag.sh niah_single_2
bash niah_diag.sh niah_single_3

# K12 copy pool 32K NIAH
bash eval_copy_pool.sh 0
bash eval_copy_pool.sh 256
bash eval_copy_pool.sh 1024
```

**已完成。** 数字和 UUID 的 Gi 对照、Multikey 的 Gi 生成配对、oracle 和留存重放，以及 QA2 Dense 与 `Answer:` 对照已有结果。
Multikey oracle 救回 7/8 条筛出的错例。QA2 加 `Answer:` 前后均为 0/8，QA2 机制诊断暂缓。
[启动器](niah_diag.sh) · [诊断主程序](unused/niah_surprisal.py) · [Gi 评分](unused/niah_copy_gain.py) · [证据定位与优先级](unused/niah_evidence.py) · [QA2 标注](unused/babi_qa2_test.txt)

```bash
bash niah_diag.sh niah_single_2 gi
bash niah_diag.sh niah_single_3 gi
bash niah_diag.sh niah_multikey_1 paired
bash niah_diag.sh niah_multikey_1 oracle
bash niah_diag.sh niah_multikey_1 retention
bash niah_diag.sh babilong_qa2_32k dense
bash niah_diag.sh babilong_qa2_32k dense-answer
```

在 ModelArts 节点上可给任一命令追加 `--check`，用作业的离线环境读取样本和 tokenizer，检查 checkpoint 路径和
同名结果。检查只用 CPU。QA2 使用 `BABILONG_DIR/data/qa2/32k.arrow` 或 `32k.json`，也支持已准备的 Hugging Face
`RMT-team/babilong-1k-samples` 的 `32k/qa2` 缓存。重跑已有结果的作业可用 `NIAH_OUTPUT_TAG` 指定新后缀。

Gi 首次合并与 oracle 筛 Dense 答对、LogKV 答错的样本。结果写入 K12 checkpoint 的 `evaluate/`。

| 模式 | 默认每任务筛选与追踪上限 | 比较内容 | JSONL |
| --- | --- | --- | --- |
| 数字 `gi` | 筛 16 条，最多追踪 2 条 | 零池前向固定合并轨迹，模拟 `P=1024` 的 Gi 与 `per_token` 选槽 | `first_merge_32k_numbers_gi.jsonl` |
| UUID `gi` | 筛 16 条，最多追踪 2 条 | 同一组候选比较两种评分保住的答案 token | `first_merge_32k_uuid_gi.jsonl` |
| Multikey 1 `oracle` | 筛 32 条，最多重跑 8 条 | 固定 `P=1024`，优先保留被问到的 key 和 value 后重新生成 | `first_merge_32k_multikey_1_oracle.jsonl` |

`gi` 用固定 seed 重新筛样本。旧首次合并记录缺少完整 prompt，无法原样重放。从 `evaluate/` 目录读最后一行汇总。

```bash
tail -n 1 first_merge_32k_{numbers_gi,uuid_gi,multikey_1_oracle}.jsonl
```

- `gi` 看 `gi_only` 与 `per_token_only`，分别是改用 Gi 后多保住和丢掉的答案 token。汇总按层和 KV group
  累计，逐错例记录可查具体位置。`insufficient_misses: true` 表示筛到的错例少于两条。
- `oracle` 看 `rescued / oracle_replayed`，分母是实际重跑的错例数。对照是普通 `P=1024 per_token`，
  `unmatched_evidence` 记录因证据无法唯一定位而未重跑的错例。[汇总代码](unused/niah_surprisal.py#L895)

#### Multikey `span` 诊断

**已完成。正式精确池训评继续用 `per_token`，原锚点排序的 `span` 可单独做评测对照，`span-mean` 暂停迭代。**
配对复用 K12 checkpoint，在 32K、逐层 prefill、每层每 KV group `P=1024` 下运行。`span` 用 8-token 窗口收集锚点附近
已提名的位置，整段准入和淘汰。`span-mean` 沿用片段构造、Beta 切分规则和预算，按成员的平均失真给片段排序。
生成沿用记录 prefill 留存时的缓存。[片段实现](unused/niah_span.py)

| 样本 | 配对 | 答对数 | 救回 | 回退 | 净增 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原 32 条 | `per_token` → Gi | 20/32 → 21/32 | 4 | 3 | +1 |
| 原 32 条 | `per_token` → `span` | 20/32 → 22/32 | 6 | 4 | +2 |
| 独立 64 条 | `per_token` → `span` | 45/64 → 47/64 | 8 | 6 | +2 |
| 同一批 64 条 | `per_token` → `span_mean` | 45/64 → 45/64 | 8 | 8 | 0 |
| 同一批 64 条 | `span` → `span_mean` | 47/64 → 45/64 | 5 | 7 | −2 |

原 32 条中，oracle 救回但 Gi 仍错的 5 条里，`span` 答对了第 4 和 20 条。独立 64 条中，以 `per_token` 缺失的
目标位置数为分母，邻居补回率在救回、回退和其余样本间接近。第 22 条在两种旧策略下的 288 个层组都保住了
完整 key 和 value，但原 `span` 仍回退。完整层组数和答案正确率的变化只在部分样本上同向。

`span_mean` 保住原 `span` 的 5/8 条救回，挽回 2/6 条回退（22、33），同时让两种旧策略都答对的 4 条样本回退
（3、20、23、42）。

```bash
bash niah_diag.sh niah_multikey_1 span
bash niah_diag.sh niah_multikey_1 span-paired
bash niah_diag.sh niah_multikey_1 span-mean
```

追加 `--check` 可先做 CPU 检查。`--checkpoint` 优先于 `NIAH_CHECKPOINT` 和默认路径，历史 JSONL 记录了同一份权重的
另一挂载路径时，可用 `--checkpoint-alias` 提供该路径。三个入口分别写入该 checkpoint 的 `evaluate/` 目录下
`first_merge_32k_multikey_1_{span,span_paired,span_mean}.jsonl`。最后一行是配对汇总。`span-mean` 按 `prompt_hash`
对齐已有 `span_paired` 结果，只生成均分策略的答案。[重放与汇总](unused/niah_surprisal.py)

#### Multikey 副本权重、摘要校正与 CPU 回放

原 32 条按 `prompt_hash` 复现，固定 K12、32K、逐层 prefill 和每层每 KV group 的 `P=1024 per_token`。
α-sweep 在 prefill 和 decode 给有效副本加 `log(α)`。Re-center 固定 α=1，读取时从摘要的 K/V 和质量中扣除
当前有效副本，两组使用相同的 Torch pack 后端。结果来自 `alpha_dev_v1` 和 `trace_full_dev_v2`。

| 生成配对 | 答对数 | 救回 | 回退 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 普通基线 → re-center | 24/32 → 21/32 | 2 | 5 | −3 |
| α=1 → 0.5 | 23/32 → 22/32 | 3 | 4 | −1 |
| α=1 → 0.25 | 23/32 → 17/32 | 2 | 8 | −6 |
| α=0.5 → 0.25 | 22/32 → 17/32 | 1 | 6 | −5 |

两套普通基线只有 #5 的回答和正确性不同。#6、#11、#31 在普通基线已分别有 111、110、83 个层组同时保住
完整 key 和 value，三条在 re-center 下均回退。#6、#31 在三档 α 下都正确，#11 在 α=0.25 时回退。
#9、#12 同时被 re-center 和 α=0.5 救回。

CPU 回放复用普通 `per_token` 分支的候选 token 位置和 K/V 失真分数。A 复现原始排序并通过 **17,280 次 prefill flush、
138,240 次层组校验**。B 加指数遗忘（τ=16,384 token），C 再用已读的相同 token 二元组刷新活跃副本。

| 回放 | 完整 key | 完整 value | 两者同时完整 |
| --- | ---: | ---: | ---: |
| A | 3,571 | 4,430 | 3,051 |
| B | 3,729 | 4,456 | 3,274 |
| C | 3,585 | 4,415 | 3,144 |

每列分母是 9,216 个层组。A→B 全体净增 26 个 value 层组、223 个联合留存层组，8 条基线错例上却分别净减
26 和 40，只有 #29 两项净增。B→C 净减 144 个 key、41 个 value 和 130 个联合留存层组。
本轮保留 `per_token` 和 α=1。Re-center 阶段拆分取消，A/B 真实生成暂缓。

已有 `first_merge_32k_multikey_1_paired.jsonl` 放在 checkpoint 的 `evaluate/`。跨挂载复跑时，
`checkpoint` 指向实际权重，`recorded_checkpoint` 填历史 JSONL 的原路径。重复运行使用新标签。

```bash
NIAH_OUTPUT_TAG=alpha_v1 bash niah_diag.sh niah_multikey_1 alpha-sweep \
  --checkpoint "$checkpoint" --checkpoint-alias "$recorded_checkpoint"
NIAH_OUTPUT_TAG=trace_v1 bash niah_diag.sh niah_multikey_1 re-center --save-pool-trace \
  --checkpoint "$checkpoint" --checkpoint-alias "$recorded_checkpoint"
python -m unused.niah_pool_replay "$checkpoint/evaluate/first_merge_32k_multikey_1_recenter_trace_v1.jsonl"
```

`pool-replay-smoke --save-pool-trace` 可用第一条验证采集与回放。`pool-replay` 在同一作业内跑 32 条配对和 CPU 回放。
独立回放读取 JSONL 和同名 `.traces/`，每次重新校验 A，可用 `--tau` 和 `--reuse-ngram` 改策略。
采集会增加基线 prefill 耗时。生成配对见 JSONL 最后一行，CPU 留存汇总打印到 stdout。
[诊断入口](niah_diag.sh) · [配对汇总](unused/niah_surprisal.py) · [独立回放](unused/niah_pool_replay.py)

复用 K12 CPT checkpoint，分别以 K12 和 K24 路由做 `P=1024 span` 对照。两组都用 32K 外层 prefill，跑 32K、64K、
128K、256K、512K、1M 的全部已注册长文本任务。各组使用独立的输出目录和同步标签，按作业分配自动选卡。

```bash
bash eval_copy_pool_k12.sh 1024 span
bash eval_copy_pool_k24_long.sh 1024 span
```

片段成员和槽位索引在 CPU 上维护，每层每个 KV group 至多记录 `P` 个常驻成员。
`persistent_cache_bytes` 统计模型缓存张量的存储字节，片段的 Python 对象占用额外的主机内存。

### 检索策略诊断流程

1. **先用配对生成评估答题效果。** 固定 checkpoint、prompt、上下文长度、KV 预算和解码设置，让新策略实际执行缓存决策。按样本 ID 或 prompt hash 对齐，报告两组答对数、答题救回、回退和净增。即使答对数相同，也核对两组答对的样本是否一致。
2. **用 Answer NLL 检查正确答案的概率变化。** 对有唯一答案的诊断，按[指标口径](docs/evaluation-metrics.md)分别检查原错、原对、救回和回退样本。给定正确前缀时的概率改善不保证贪心生成答对。
3. **再追踪留存和缓存事件。** 优先检查救回和回退的样本，并选答题结果一致的样本作对照。用完整答案留存层数、候选排名和逐次入池、淘汰记录定位变化。验证某一层或某条规则时，重放相同 prompt，每次只改一个因素。
4. **区分证据留存、读取和输出。** 多目标检索先看总召回与全中率，再看每题命中数分布、错误答案和重复。用固定前缀比较共同完整层的读取和各目标 NLL，用自由生成检查首次分叉。按结果挑选的样本只解释机制。候选规则须有通用依据，不按题型、目标位置或个别层调参。

### Alpha 精确片段池的配对诊断

在 Qwen3-1.7B K12 checkpoint、32K `niah_single_2`、每层每样本 P=1024、cue 关闭的配置下，两轮配对生成均支持继续以 `cache` 为基线。Alpha 按连续 span 竞争，遇到自然边界提前切分，单个 span 最长 64 tokens。[实验配置](exp/qwen1.7b-32k/arc_gamma_k12_b128_p1024_2k.yaml) · [Alpha 片段算法](docs/alpha-logkv.md)

| 每轮 32 条，同一轮内共用 prompt | 答对数（cache → predict_key） | 答题救回 / 回退 | prefill 结束时完整答案留存（样本×层，共 896） | 新增 / 丢失 |
| --- | ---: | ---: | ---: | ---: |
| 第一批 | 8 → 4 | 0 / 4 | 187 → 126 | 52 / 113 |
| 第二批（seed 42） | 4 → 4 | 0 / 0 | 169 → 119 | 39 / 89 |

**首次排名为什么看起来更好。** 较早的独立 trace 在 `cache` 产生的候选集上按分数排序。29 条样本提供了 812 个可比的首次竞争点。估算能排进 P1024 的比例为 `predict_key` 31%、`cache` 18%、`variance` 10%。当 needle 跨多个 span 时，排名取其中得分最高的一段。这个估算跳过了实际置换，衡量的是 needle 首次竞争的排序，单独的答案数字可能落在另一段。

**实际置换如何使用分数。** `cache` 同时考虑段内 K/V 被平均后的归一化失真，以及片段平均 Key 相对于已有聚类的新颖度。`predict_key` 用本次 flush 中位置更早的候选 Key 做指数加权预测，按 Key 能量归一化平方误差，每组取段内误差最高四分之一的均值，再平均分数最高的两个 KV 组。选择器给池中已闭合片段 1.1 倍加成，保留必留片段，按有效分数尝试新候选。需要腾空间时，新片段的“有效分数 × 长度”必须严格超过拟换出整段的总分。因此，排在旧片段前面只说明单位分数较高，一个较短的新片段仍可能支付不起整段换出成本。[评分与置换](litgpt/alpha_log_kv.py) · [排序与同状态重放](unused/niah_needle_trace.py)

**第二批的 89 个留存损失。** 在 `cache` 保住完整答案而 `predict_key` 丢失的样本×层中，73 个仅发生首次未入池，16 个仅发生后续淘汰，混合为 0。73 个首次拒绝均有足够的可释放空间，全部卡在整段分数门槛。答案片段的中位排名为候选的前 41%，中位差额为 7.96 个 `predict_key` 分数单位，拟换出的已入池 token 数中位数为 33。固定每次更新开始时的候选、K/V、聚类和池状态，改用 `cache` 评分后，62/73 个样本×层在对应更新中保住所有被追踪的答案 token，11 个仍被拒绝。这是选定失败案例的当次入池结果。后续生成仍由端到端配对评估。

**Hybrid 只改变新候选的尝试顺序。** 换出对象和双方价值仍由 `cache` 决定。下表按各自批次配对，样本编号只在本批有效。

| `cache` → Hybrid | 答对数 | 救回 / 回退 | 净增 | prefill 完整答案留存（样本×层） |
|---|---:|---:|---:|---:|
| 1.7B K12，seed 42 | 4 → 6 / 32 | 2 / 0 | +2 | 169 → 127 / 896 |
| 8B K12 权重、K24 路由，32K 小样本 | 52 → 47 / 64 | 5 / 10 | −5 | 321 → 282 / 2304 |

1.7B 救回的 #3、#28 完整留存层数分别从 11 降到 9、17 降到 14。两题均新增第 20 层，但两例不足以判断因果。8B 小样本上 Hybrid 净回退 5 题。长评中 K12 路由的 Hybrid 与旧副本池还同时改变了选择时机、分段和信息归属，单凭该比较无法确认排序收益。

**局部放宽 10% 暂停扩大。** 1.7B seed 42 的 39 个 `predict_key` 独有留存样本×层中，35 个所需 token 更少，20 个从超出 P1024 变为预算内。固定原池状态重放这 20 个和 3 个对照，救回 3 个答案片段、挤出 237 个原有 token。对选出的 15 条 prompt 从头生成，两组均答对 0 条。3 个片段在目标 flush 结束时已全部缺失，现有结果无法区分首次未入池与同次更新内被挤出。

[英文实验记录、归档文件与重放命令](docs/alpha-predict-key-discussion.md) · [8B 精确检索定稿](#alpha-长评结果回收与研究计划)

### 8B 精确池入池诊断

**已完成 D1–D7。** 使用 [8B K12 checkpoint 和 K24 Alpha cache 配置](exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml)，
固定 B′=364、P=1024、recent/flush=2048、片段上限 64、跨 KV 组共享选位。Alpha 在压缩前选位，选中片段留在精确池，落选或淘汰后才进入梯子。
[诊断脚本](unused/niah_needle_trace.py)在同一 prompt 上比较实际生成。[分组、评分和重放口径](docs/evaluation-metrics.md)

#### D1–D4 首次入池与置换

- **D1/D2 估计可改善空间。** 32K `niah_single_2` 的 64 题中，持续保护关联词和答案所在片段的 Oracle 将答对数从 50 提至 64，原错 14 题的平均 Answer NLL 从 0.790508 降至 0.002254。Oracle 使用已知答案，仅用于诊断。
- **D3 隔离首次入池。** 只重放这 14 条错题，首次强制入池后恢复原生置换，仍救回 14/14，平均 NLL 为 0.004464，恢复持续保护 NLL 收益的 99.72%。平均完整留存 19.29/36 层。该组没有覆盖原正确题，无法估计回退率。
- **D4 定位损失。** 原生 `cache` 首次更新后只保住 25/504 个目标片段。最终丢失的 483 个中，334 个受整段置换门槛限制，127 个评分不足，18 个在同次更新内被挤出，4 个后来被淘汰。

| D4 同状态重放 | 首次救回片段 | 首次回退片段 | 净增 |
| --- | ---: | ---: | ---: |
| `predict_key` | 18 | 23 | −5 |
| `novelty_tok` | 155 | 12 | +143 |
| P3 按实际消耗槽位计价 | 74 | 12 | +62 |

D4 每次都从原生池状态出发，重放结果不传入下次更新。P3 沿用原生评分和整段换出，仅扣除末个换出片段多腾出槽位的成本。在 479 个首次落选片段中，两种方法共同救回 41 个，仅 `novelty_tok` 救回 114 个，仅 P3 救回 33 个。固定 `novelty_tok` 试换时的候选和拟换出片段，剩余 324 个中有 288 个改用 P3 计价可过门槛。真实连续置换的结果见 [D9](#128k-置换诊断)。

#### D5–D7 纯 token 新颖度的配对生成

`novelty_tok` 在每层用 token 的 Key 到最近有效簇中心的归一化平方距离给新旧片段打分。每个 KV 组取段内最高四分之一的 token 分数求均值，再平均最高两个有效组的分数。分段、旧段加成和整段置换沿用原规则。
D5 复用 D1/D2 的 prompt 和基线，D6 用 seed 123 另采 64 条并排除 D5 的 prompt 哈希。两轮各净增 12 题，原错题分别有 14/14、12/12 条 NLL 改善。
D7 沿用 seed 123，四组各 64 条，续跑后校验 256 个哈希互异，样本无缺失。D6、D7 两种策略均重新生成，未运行 Oracle。

| 批次 | 任务与长度 | 答对数（cache → novelty_tok） | 救回 / 回退 | 净增 | 平均 Answer NLL（cache → novelty_tok） | NLL 改善题数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| D5 | `niah_single_2` 32K | 50 → 62 | 13 / 1 | +12 | 0.196172 → 0.021044 | 56 |
| D6 | `niah_single_2` 32K | 52 → 64 | 12 / 0 | +12 | 0.150674 → 0.011301 | 51 |
| D7 | `niah_single_3` 32K | 58 → 63 | 5 / 0 | +5 | 0.054358 → 0.041704 | 44 |
| D7 | `niah_multikey_1` 32K | 45 → 55 | 13 / 3 | +10 | 0.401132 → 0.106219 | 55 |
| D7 | `niah_single_2` 64K | 26 → 47 | 21 / 0 | +21 | 1.045870 → 0.293616 | 53 |
| D7 | `niah_single_2` 128K | 11 → 14 | 3 / 0 | +3 | 2.186610 → 1.712676 | 50 |
| D7 合计 | 256 题 | 140 → 179 | 42 / 3 | +39 | 0.921992 → 0.538554 | 202 |
| D5–D7 合计 | 384 题 | 242 → 305 | 67 / 4 | +63 | 0.6725 → 0.3644 | 309 |

六组净收益均为正，合计准确率从 63.02% 提至 79.43%。D5 用于筛选方案，各组难度也不同，合计仅描述这批样本。D7 的 42 条救回题 NLL 全部改善，3 条回退题中也有 1 条 NLL 改善。

- **跨任务。** UUID 救回 5/6 条原错题。D7 的三条回退均在 Multikey（#3、#6、#30）。#3 完整留存从 29 层降至 0 层，#30 从 5 层增至 22 层且 NLL 从 0.4310 降至 0.0746，仍由对转错。
- **跨长度。** 数字任务原错题救回率从 D6 的 12/12 降至 64K 的 21/38、128K 的 3/53。64K 的 38 条原错题 NLL 全部改善。128K 仍有 50 条两组都错，其中 39 条 NLL 改善，但平均 NLL 仍达 2.1824。固定精确池的竞争、整段换出成本和模型利用远处证据的能力都可能影响结果，现有数据无法分离这些因素。

**复核入口。** D7 用 `--d7-from d6_cache_vs_novelty_tok_8b_k24_p1024_seed123_64.jsonl` 锁定权重，结果为 `d7_cache_vs_novelty_tok_8b_k24_p1024_256.jsonl`。每卡只加载一次权重，切换长度时重建 RoPE 和 KV 缓存。中断后用原 `--out` 和 `--resume-d7` 校验并跳过已完成组。

#### 128K 置换诊断

D8–D11 使用 [F 配置](#alpha-defgh-正式长评)和 D7 的 `niah_single_2` 128K 原始 prompt。固定 8B K12 checkpoint、K24、B′=356、P2048、recent/flush=2048、span32、`novelty_tok` 和解码设置。按 `prompt_hash` 配对。D7 使用 P1024、span64，本轮重新用 F 判定对错。D–H 正式长评均未启用 P3。

**D8 持续保护 Oracle。** 从 D7 的 64 条 prompt 按证据深度交错筛出 16 条 F 错题。持续保护关联词与答案所在整段，救回 14/16，#50、#62 仍错。平均 Answer NLL 从 1.986995 降至 0.081137，16 题均改善。F 的 576 个目标片段首次更新后留下 123 个，随后淘汰 59 个。其余 453 个中，197 个评分不足、254 个受整段成本限制、2 个在同次更新被挤出。Oracle 用了已知证据，仅用于估计改善空间。

**D9 真实生成。** 复用 D8 的 16 条 F 错题，另取 16 条经 F 验证的对题。P3 对所有候选按实际消耗计价，仍整段换出。答对数从 16/32 降至 15/32，救回 #15，回退 #6、#14。平均 Answer NLL 从 1.009301 升至 1.295698，10 题改善、22 题变差。这组按 F 对错筛选，不能估计总体准确率。

| 策略 | 首次更新后留住 | 同次更新被挤出 | 后续淘汰 / 首次留住 | prefill 结束仍保留的参选片段 |
|---|---:|---:|---:|---:|
| F | 305/972 | 2 | 113/305 | 192/972 |
| F + P3 | 385/972 | 331 | 247/385 | 138/972 |
| F + D11 | 374/972 | 5 | 237/374 | 137/972 |

5 题证据留在最近窗口，未进入这 972 个片段的分母。P3 首次多救回 147 个、丢失 67 个。新增的 147 个仅 19 个留到 prefill 结束，双方首次都保住的片段又多淘汰了 45 个。#15 完整答案留存从 10 层降至 7 层却答对，不能用留存层数代替答题结果。

**D10 固定状态检查。** 读取 D9 的 578 个目标淘汰事件，577 个有触发记录，其中 434 个由更低单位得分的候选触发。仅限制依靠 P3 折价才能通过的置换，估计可拦下同次 259/331、后续 82/246。再排除目标自身也无法入池的情况，分别剩 124 和 74 个。在 P3 新增后又淘汰的片段中，可拦下 41/127 个有触发记录的事件，在两组共同入池后 P3 额外淘汰的片段中可拦下 16/45 个。首次新增救回会被直接挡掉 15/147，均属后来被淘汰的片段。最终保留的新增片段中直接受阻 0/19，全部最终保留片段中为 0/138。池状态会随每次决策变化，198 个机会不能当成真实净增。

**D11 单位得分约束。** [折价约束](#p3-和-d11-正式长评)将同次挤出从 P3 的 331 个降至 5 个，但后续淘汰率仍为 63.37%，最终留存 137 个，较 P3 少 1 个。D11 答对 14/32，平均 Answer NLL 为 1.423050。相对 F 仍救回 #15，未挽回 #6、#14，额外回退 #31。限制一次置换能改变后续竞争，D10 的单步拦截数不能累加为留存或答题收益。

以下命令仅用于 128K 配对诊断。八卡各处理不同 prompt，读取 D9 归档，复用 F 和 P3 的生成、NLL 与逐层记录。六档评测使用[正式长评命令](#p3-和-d11-正式长评)。

```bash
bash diag.sh --torchrun --standalone --nproc_per_node=8 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml \
  --d11-from d9_novelty_tok_vs_p3_8b_k24_p2048_128k_32.jsonl \
  --out d11_p3_guard_8b_k24_p2048_128k_32.jsonl
```

#### 128K 多目标检索

**D12 为什么放宽置换有效？** [8 条 Single 2 的 prefill](docs/evaluation-metrics.md#d12-精确池动态)中，三组池占用率都接近 100%。按 F / P3 / D11 排列，末次更新的 token 平均年龄为 42.45 / 38.74 / 38.87 次更新，首批 2048 个 token 最终留存率为 18.35% / 9.43% / 9.48%。两种折价规则都释放了部分首批占位，但池中仍有约 69% 的 token 已保留至少 32 次更新。

只看依靠折价才通过的置换，P3 / D11 的直接回填价值仅兑现折价的 36.14% / 48.46%。从同一个 F 池独立试算，更新后池总分相对 F 分别变化 −0.06% / +0.17%。P3 在正式检索中领先 D11，池内总分的排序却相反。现有证据不足以把提升归因于更准确的空位估值。

**D13–D14 正式逐题结果。** 相对 F，P3 在 Multivalue 救回 127、丢失 30 个目标，在 Multiquery 救回 89、丢失 36 个。净增的 97 / 53 个中，双方均至少命中一个目标的题贡献了 58 / 27 个。D11 分别净增 83 / 42 个。[全中题数](#p3-和-d11-正式长评)也有提升。

- 按原文位置看，首批内的目标三组全中，但两项任务分别仅 10 个和 5 个。首批后至 25%、25%–50%、50%–75%、末四分之一，P3 净增分别为 Multivalue **+17 / +29 / +22 / +29**、Multiquery **+14 / +25 / +14 / 0**。收益跨越多个位置，单纯偏向近期解释不了这一分布。
- 两项任务合计，非目标七位数输出次数从 F 的 413 降至 P3 的 255、D11 的 243。Single 2 则分别净少答对 3 / 4 题，全部错误数字从 55 次增至 70 / 70 次。同 checkpoint 的 128K Dense 对照缺失，不能将该项错误全部归因于压缩。

**D15–D17 追踪真实置换。** [D15](unused/niah_d15.py) 从两个任务各选改善 3、退化 3、持平 2 题，仅重放 F 和 P3 的 prefill。D16、D17 复用这 16 题的轨迹与压缩置换明细。

- 各组首批最终占池均从约 19% 降至约 10%，重复片段占比和 K/V 最近邻相似度均升高。改善组和退化组同层至少保住两个目标的平均层数都增加，分别为 16.17 → 20.33 和 15.17 → 16.83。退化组仅 3/6 题的留存集中度升高。首批占位、去重和共同留存均不能单独解释答题变化。
- 15 个救回目标平均完整保留 12.47 → 17.47 层，9 个丢失目标为 10.33 → 10.44 层（仅精确池）。前者新增的 **102 个目标×层** 来自全价置换 65、折价置换 32、折价后回填 3、直接空位 2。后者丢失的 **29 个目标×层** 中，折价触发同次挤出 10、后续淘汰 10，其余 9 个由全价置换触发。两组目标不同，不能相减。
- L19–22 共有 20 个新增、9 个丢失，其中折价直接贡献 7 个新增并触发 7 个丢失。全层 352,724 笔折价置换中，换入段有 19.56% 留到当次更新结束，4.52% 留到 prefill 结束，直接回填价值为折价的 36.32%。这些数字描述当次决策，之前的折价也可能改变后来全价置换的机会。

**D18 离线试算。** [局部联合置换](docs/alpha-logkv.md#d18-局部联合置换)只重选当次 P3 成功置换涉及的片段与后续直接回填段，锁定其他已选段。每次从 P3 真实状态独立试算，不跨更新传播。触发时可避免 8/20 个折价丢失、合计 11/29 个丢失，原新增中 2/102 个有风险。L19–22 对应为 4/7、4/9、0/20。36,288 次试算的池总分提高 0.2678%，单看最后一次更新仅净增 3 个完整目标×层。

**D19 独立配对生成。** [两项任务各 32 条新题](docs/evaluation-metrics.md#d19-多目标配对生成)，排除 D13 的 200 条旧 prompt，不按答题结果筛选。D18 每次更新实际写回，随后用 Greedy 生成。以下均为 P3 → D18。

| 任务 | 命中目标 | 救回 / 退化 / 净增 | 全中题 | 平均 prefill |
|---|---:|---:|---:|---:|
| Multivalue | 67 → 65 / 128 | 14 / 16 / −2 | 4 → 3 | 93.36 → 92.50 s |
| Multiquery | 61 → 53 / 128 | 10 / 18 / −8 | 4 → 0 | 94.61 → 93.69 s |
| 合计 | 128 → 118 / 256 | 24 / 34 / −10 | 8 → 3 | 93.98 → 93.10 s |

至少命中一个目标的题从 53 增到 58，但至少命中三个的题从 27 降到 20。总召回率 50.00% → 46.09%，全中率 12.50% → 4.69%。错误数字 492 → 380 次，数字重复 191 → 235 次。平均 prefill 缩短 0.94% 尚不足以确立速度优势。[正式长评](#d18-正式长评)的跨任务结论单独记录。

#### 多目标读取与解码

**D20 生成长度与重复。** D19 中全中后退化的 6 题共命中 24 → 14 个目标，正确目标重复 11 → 6 次，触顶 2 → 1 题。平均长度从 82 降至 65.5 token，去掉 Multivalue #18（128 → 11）后为 72.8 → 76.4。零命中后改善的 6 题共命中 0 → 13 个目标，触顶均为 4 题。两组都没有新增触顶，统一延长生成或惩罚重复缺乏依据。

**D21–D22-A 固定前缀与自由生成。** [D21](docs/evaluation-metrics.md#d21-多目标留存注意力与固定前缀-answer-nll) 按 D19 结果选 21 题，两个策略均复现原输出。下表只看各组丢失或救回的目标。完整层要求线索和答案同时完整。固定前缀读取只比较双方共同完整层，NLL 取目标对应步骤。末列为 D22-A 自由生成中，首次分叉当步及分叉后双方共同剩余步的答案注意力均差（D18 − P3）。

| 分组 | 重点目标 | 平均完整层 P3 → D18 | 固定前缀读取 ppm | Answer NLL | 分叉当步 / 之后 Δppm |
|---|---:|---:|---:|---:|---:|
| 全中后退化 6 题 | 丢失 10 | 20.00 → 19.60 | 9,210 → 8,551 | 0.601 → 0.743 | −238 / −2,693 |
| 零命中后改善 6 题 | 救回 13 | 17.69 → 18.46 | 12,840 → 14,085 | 0.532 → 0.327 | −541 / +2,085 |
| 命中三个后退化 9 题 | 丢失 12 | 16.92 → 17.75 | 9,075 → 10,097（11 个可比） | 0.658 → 0.638 | −530 / −2,246 |

22 个丢失目标中仅 6 个完整层数减少，13 个固定前缀 NLL 反而降低。分叉后共同剩余步中，20/22 个丢失目标读取减弱，12/13 个救回目标读取增强。分叉后的生成历史已不同，读取变化也可能是输出选择的结果。固定给出三个答案后，已答目标在四个候选中的概率份额在三组分别为 24.6% → 30.7%、87.0% → 75.2%、48.8% → 40.9%。竞争存在，变化方向不一致。

#### 多目标搜索对照

**D22-B 和 D23 实际生成。** [D22-B](docs/evaluation-metrics.md#d22-b-多目标检索与解码成本)复用 D19 的 64 题，两组 Greedy 均复现原输出。[D23](docs/evaluation-metrics.md#d23-独立样本验证)排除 D13 和 D19 的旧题，以种子 2301、2302 生成独立的 Multivalue、Multiquery 各 32 题。两批均固定 128K、K24、P2048、B′356、span32 和 128 个生成 token 上限。下表每行从 Greedy 切换到标准 Beam 2，每题按平均生成对数概率选一条。时间和显存为每题解码的平均增量。

| 批次 | 置换 | 命中 / 256 | 救回 / 退化 | 全中 / 64 | 错误七位数次数 | 耗时增量 | 峰值显存增量 |
|---|---|---:|---:|---:|---:|---:|---:|
| D22-B | P3 | 128 → 139 | 26 / 15 | 8 → 9 | 86 → 72 | +15.29 s | +90.64 MiB |
| D22-B | D18 | 118 → 142 | 35 / 11 | 3 → 13 | 75 → 67 | +16.20 s | +92.33 MiB |
| D23 | P3 | 137 → 145 | 20 / 12 | 6 → 9 | 64 → 37 | +16.48 s | +93.41 MiB |
| D23 | D18 | 113 → 139 | 37 / 11 | 5 → 9 | 122 → 64 | +16.43 s | +93.76 MiB |

Beam 2 在两批都提高了目标召回和全中率，但多花约 15–16 秒解码。固定 Beam 2 后，D18 相对 P3 从多命中 3 个目标、全中多 4 题，变为少命中 6 个目标、全中持平。D18 的 Greedy 相对 P3 丢失的目标中，Beam 分别找回 16/34 和 23/41，原全中退化题分别恢复 4/6 和 0/3。D18 的领先未在新题上复现。

**D24–D25 候选互补性。** 两批共 128 道不同题。下表为知道答案后，每题从指定候选中选一条的上限，单元格为命中目标数 / 全中题数。候选并集不计分。

| 批次 | 置换 | 标准 Beam 实际第一名 | 两条 Beam 单选 | Beam 第一名与 Greedy 单选 | 三条单选 |
|---|---|---:|---:|---:|---:|
| D22-B | P3 | 139 / 9 | 149 / 11 | 154 / 10 | 161 / 12 |
| D23 | P3 | 145 / 9 | 149 / 10 | 156 / 11 | 158 / 11 |
| D22-B | D18 | 142 / 13 | 143 / 13 | 151 / 13 | 151 / 13 |
| D23 | D18 | 139 / 9 | 146 / 12 | 145 / 10 | 151 / 13 |

P3 的两条 Beam 在 53/64、52/64 题上命中集合相同，首次分叉步中位数为 60.5、63。Greedy 与 Beam 第一名在有分叉时分别为 3、2.5 步，独自找回两条 Beam 都遗漏的 12、10 个目标。用 Greedy 替代第二候选后，两批单选上限合计多 12 个目标，全中均为 21 题。候选互补值得检验，但提前分叉本身不保证提高召回。

#### Greedy 路径干预

**D26 实际生成。** [D26](docs/evaluation-metrics.md#d26-固定两条活跃路径的-p3-解码对照)复用 D23 的 64 题和 P3。保护组在 Greedy 的非终止延续落选时，用它替换第二条活跃路径。Greedy 生成 EOS 后进入已完成候选排序，释放的槽位恢复常规搜索。两组均最多保留两条活跃路径，生成上限 128 步，早停和最终排序相同。50 题发生 634 次干预，另外 14 题命中不变。平均每题解码 27.17 → 27.36 秒，前向次数 221.78 → 223.22。

- **D27 错值与目标来源。** 持续保护多报 40 次错误七位数，其中逐题去重后净增 31 个（新增 34、消失 3），重复净增 9 次。救回的 15 个目标中，8 个仅原 Greedy 命中，7 个原三条候选全漏。新增和丢失全中各 3 题。改善和退化题的干预次数中位数为 18 和 17。
- **D28-A 改选第二名。** 34 个新增错值中，21 个在原 Greedy 中出现过，13 个在原三条候选中均未出现。若预知答案，8 题可在保住第一名全部正确目标的同时减少 35 次错误七位数，消除 15/34 个新增错值，未多找回目标。11 个退化目标中有 4 个仍在第二名，另外 7 个两条候选均遗漏，其中 6 个来自丢失全中的 3 题。
- **[D28-B 路径追踪](docs/evaluation-metrics.md#d28-b-追踪-p3-强制保留-greedy-的代价)。** 10 题改善、6 题退化及 2 题错值对照均复现 D26。活跃路径替换的对数概率代价中位数依次为 1.451、1.755、1.181 nat。11 个退化目标中，9 个在标准 Beam 生成该目标之前就失去了原路径（直接挤出 6、常规剪枝 3），另 2 个的原路径留在第二名。按每题每值首次出现及之前的获胜前缀统计，5/15 个救回目标、22/32 个新增错值关联到保护干预。3 道新增全中题的 5 个救回目标均无此关联。前缀关联无法证明单次干预的因果贡献。

**D29-A 离线首次决策。** 同一题首次需要干预之前，两种搜索共享相同状态。此时决定整题沿用标准 Beam 或持续保护，直接取 D26 对应输出。以被替换路径减 Greedy 的对数概率差为信号，累计差 `C` 等于父路径历史差 `H` 加当前 token 条件差 `L`。在一个任务的命中变化题上按平衡准确率选方向和阈值，到另一任务验证，再交换。两道错值对照不参与选阈值。

| P3 解码方案 | 命中 / 256 | 救回 / 退化 | 全中 / 64 | 全中且无错误七位数 / 64 | 新增错值 | 错误七位数次数 |
|---|---:|---:|---:|---:|---:|---:|
| 标准 Beam 2，实测 | 145 | — | 9 | 8 | 0 | 37 |
| 持续保护，实测 | 149 | 15 / 11 | 9 | 8 | 34 | 77 |
| 首次按 C 选择，离线 | 145 | 6 / 6 | 8 | 7 | 28–30 | 67–70 |
| 首次按 H 或 L 选择，离线 | 147 | 12 / 10 | 9 | 8 | 30–32 | 68–71 |

救回、退化和新增错值均相对标准 Beam 2。新增错值按题去重。D28-B 覆盖全部命中变化题，另有 32 题发生干预但未采集首次分差。已核对这些题两组的命中集合一致，故召回和全中可确定，错误输出按两组结果给出上下界。

**跨任务验证。** 16 道命中变化题的合并 AUC 依次为 C 0.483、H 0.425、L 0.667。三个信号从 Multivalue 到 Multiquery 的验证平衡准确率均为 0.500，反向均为 0.458。H 和 L 在已追踪的 18 题上做出相同选择，均保护了 15 题。全部 18 题里，11 题的首次三项分差显示为零（保留五位小数），合计净增 4 个目标，也产生 29 个新增错值。该分组包含后续干预，无法将收益归因于同分处理。

**停止优化的依据。** 总召回和四目标全中优先，同时检查全中且无错误七位数的题数。若只保留部分召回收益，要求全中不降且错值明显减少。H、L 只保留一半净增目标，仍有 30–32 个新增错值。本轮到 D29-A 结束，未实施动态保护，也不启动 D29-B 同分候选诊断。

### 重放与训练计时

训练反向用前向记录的路由、Beta 切点和共享顶层合并决定恢复历史 KV。
正式 CPT 和流程 smoke 都开启 `checkpoint_reuse_attention_output`，用前向保留的 attention 输出和打包计划省去 Block checkpoint 重算中的
一次流式 attention。实际 attention backward 仍重建所需缓存。每卡有 12 层 checkpoint 输入和 18 层路由记录留在 GPU，
其余对应张量走 CPU offload。保留的 BF16 attention 输出在 256K、36 层、u8 下约占 9 GiB/卡。
[Checkpoint 实现](litgpt/log_kv_checkpoint.py)

共享阶梯每层把范围索引、`order` 和 Beta layout 打包，通过一次非阻塞上传送入 GPU。小型 CPU 对照的缓存、loss 和梯度逐元素一致。
合并上传前的基线来自单机 8 卡 u8 的第 2 步，整步 **141.57 秒**，`replay_shared_append` **4608 次、主机 6.339 ms/次**。
在单节点 8 卡上用 `bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_profile_reuse_attention.yaml` 可采集第 2 步。
CUDA 事件计时只在 `log_kv_profile_steps` 指定的步启用。合并上传的端到端收益待同配置 CUDA A/B 确认。
[共享阶梯实现](litgpt/log_kv_shared.py)

训练日志的 `Time (slowest rank)` 是当前步的耗时，`run` 是本次作业已完成各步的累计时间。
`logKV_host` 是 rank 0 的阶段计时，包含在前向和反向总时间内。一份 64 卡作业日志记录第 1 步 **754.23 秒**、
第 2/3 步 **126.64/137.94 秒**，前三步累计 **1018.81 秒**。这些日志覆盖起跑和热步，后续出盘和全量评测需要各自的完成记录。
用 `training_metrics.jsonl` 的热步及相同 GPU 分组做性能比较。

## 分簇

**研究目标。** 精确池优先解决捞针等精确检索问题，重点看 NIAH 等任务能否找回指定证据。开簇、语义中心和摘要分配优先服务长文本理解，重点看跨段信息整合、多文档问答和推理。评估分簇方案时固定精确池预算与选位规则，按相同样本和长度比较 LongBench v2 等理解任务，另查精确检索有无回退。摘要行数、K/V 重建误差和 Books PPL 用于诊断，不能单独证明语义理解改善。

### 开簇结论与保留方案

**B 开簇。** 8B 评测采用 K24 attach。每层、每个样本、每个 KV 组最多 24 个中心。每批先用冻结的旧中心做直连，有空位时对孤立 token 做最远点采样（FPS），沿用 `legacy` 播种，关闭 `log_kv_semantic_seed_stop`。孤立 token 足够时可在首批归档开满，满簇后其余孤立 token 归入语义距离最近的中心。每批分配完成后增量更新中心。总字节预算固定，每簇私有阶梯等宽、不可借用，同组共享顶层。

**为什么不预留簇位。** 一个主题可以对应多个中心。基线 B 在首批 2,048 个归档 token 上开满 24 簇。[32K 交叉实验](#如何判断是否需要留位或回收)中，两对文档换文首批的孤立比例分别比续写高 42.12 和 7.46 个百分点。换文压力确实存在，但提前留位会闲置相应的私有阶梯，后期开簇也无法恢复已压缩的细节。现有证据支持保留 B 的开簇规则，尚不足以断言 24 是最优簇数。

| 实验 | 关键结果 | 对方案的影响 |
|---|---|---|
| [Phase 2.7 选种复核](phase27.py) | Pair 1 中，第 21–24 簇在后七批前缀的累计流入中位数为 498.5，前 20 簇为 412。 | 末位种子持续接收成员，保留现有 FPS。 |
| [8K E/F](#实验-e-与双阈值实验-f) 与 [32K B/E](#phase-2-32k-be-配对实验) | 8K 中 E 的 K/V SSE 比 B 高 26.92% / 6.89%。F 后两批用掉 2,033 个预留位中的 1,680 个，误差比 E 仅低 1.27% / 0.38%。32K Pair 1 中 E 的换文后缀 K/V 误差到末批仍高于 B。 | 后续加快开簇未能补回早期损失。 |
| [Phase 2.6 负载均衡](#phase-26-七批影子阶梯) | Pair 1 换文末批，分散孤立 token 后总 V 误差下降，总 K 误差上升。 | 保留原有孤立 token 分配。 |
| [23+1](#phase-3-延迟开簇-231)、[选择性留位](#phase-32-跨文档留位验证) 与 [固定 23 簇](#phase-33-固定-23-簇对照) | Pair 1 在边界释放第 24 簇优于始终只开 23 簇，但相对首批开满的 B，换文总 V 误差仍上升。两对文档的 34、38 个首批代价候选阈值均未实现换文 K/V 同时改善。 | 有空位时开簇有用，提前为它留位缺乏稳定净收益。 |
| [J](#phase-35-pair-2-跨文档验证) 与 [B+](#phase-37-pair-1-b-跨文档复核) | J 临时使用预留阶梯再迁移，相对 B 在 Pair 2 的混合 V 误差略有上升。B+ 沿用 B 的分配，把最忙簇的早期成员直写共享层。八条序列的总 K/V 误差均下降，换文后缀几乎不变。 | 收益集中在前缀重建，B+ 仅作存储消融。 |

**适用范围。** 上述 8K 和 32K 诊断沿用 P1024 `per_token`。Phase 2.6 和 Phase 3 系列的影子阶梯固定 B 前向输入，在第 0、8、16、24、32 层测摘要重建。8K 双阈值 F 与正式长评的 Alpha F 分属两套实验。下文保留实验记录和复现入口，见[暂停方向与重启条件](#暂停方向与重启条件)。

### 距离标定与路由诊断

**旧版 `legacy` Seed Stop。** 旧版保留首个种子，后续只检查本批种子的覆盖距离。下列 8K 样本中开关两侧首批均开满，不能据此外推正式长评的触发率。P1024 长评已有初步正面反馈，尚未确认实际分配是否改变，暂不将表现归因于提前停止。保留代码、配置和结果，暂缓逐题追踪、收益归因与旧阈值调优。

[8K E/F](#实验-e-与双阈值实验-f) 在距离停止条件上增加了分层分组标定、独立播种阈值和历史中心覆盖检查。`historical_aware` 保留为实验对照。

[8K GPU 测试](logkv_8k_smoke.py)固定 K12 CPT 权重、K24 路由、recent=2048、`P=1024 per_token` 和 `post_rope_mean`。旧版 `seed_stop` 关闭和开启时各跑两条序列，每条归档 3 次。[汇总脚本](analyze_logkv_8k.py)按 36 层 × 8 个 KV 组 × 2 条序列统计，共 576 个独立分簇单元。两次记录的位置对齐，旧日志没有 prompt token 哈希。

| 实测项 | 关闭 | 开启 |
|---|---:|---:|
| 首次归档开满 K24 | 576/576 | 576/576 |
| 首次 / 末次平均活跃簇数 | 24 / 24 | 24 / 24 |
| 后续新增簇数 | 0 | 0 |
| 已有中心时的直连率，按 token 加权 | 0.003984% | 0.003984% |
| 观测层单步路由与生产分配完全一致 | 491,520/491,520 | 491,520/491,520 |

**为什么合成测试有效，真实输入却开满？** 旧规则保留第一个种子，后续最远点采样（FPS）只看候选到本批最近种子的平方距离。[32 个相同 key](tests/test_log_kv_orphans.py) 的后续距离为零，开簇数从 24 降到 1。对真实输入，排除冷启动后，各层组、各批次的胜者平方距离中位数再取中位数为 **103.32**，首批第 24 个候选的覆盖平方距离中位数为 **316.13**。直连和播种共用的阈值 1 在这批数据上几乎不起作用。

固定首批输入和 FPS 顺序，回放已记录的覆盖距离，可以单独估算播种阈值对首批开簇数的影响。

| 播种平方半径 | 1 | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|
| 平均开簇数 | 24.00 | 24.00 | 23.81 | 21.63 | 7.07 | 2.03 |
| 开满比例 | 100% | 100% | 97.7% | 76.4% | 6.8% | 1.7% |

首批开簇数改变后，后续中心和模型状态也会改变，完整增长曲线需重新前向。两次 GPU 测试均确认满簇时执行了 Triton `_attach_assign`。第 0、8、16、24、32 层的独立生产路由副本均无分歧，post-RoPE K 构造最大绝对误差为 0。这些结果只覆盖旧配置。

### P1-A 标定与开簇

每层、每条序列、每个 KV 组独立维护中心。最近 2K token 保留独立 K/V，窗口溢出时照常归档。本轮固定 K24。每簇有私有阶梯，同组共享顶层。合并摘要不会释放持久簇编号，未启用簇的私有槽也不会自动借给其他簇。

1. **标定直连和播种。** [路由](litgpt/log_kv_cache.py)使用 QK-Norm 后、RoPE 前的 K。先按语义平方距离加位置代价选旧簇胜者，再单独检查到胜者的语义平方距离。对每层每组，排除空缓存首批，取各次归档胜者距离中位数的中位数作为 `s_h`。记录跨批和批内四分位距，36 × 8 个 FP32 尺度共 1,152 字节。第 0 层重复 token 可使最近邻距离中位数为 0，因此不用该值定标。
2. **检查历史覆盖。** `R_attach² = λ_a × s_h`，`R_seed² = λ_s × s_h`，要求 `λ_s ≥ λ_a > 0`。每次归档前按各组是否已有活跃中心选择倍数，空组使用 `--seed`，已有中心的组使用 `--warm-seed`（省略时沿用 `--seed`）。同一批内选出新中心后仍沿用该组归档前确定的倍数。空缓存仍以原规则选出首个种子。已有中心时，`semantic_seed_mode=historical_aware` 从第一个候选起检查所有活跃旧中心和本批种子。只有最远候选到最近中心的平方距离严格大于 `R_seed²` 且有空位时才开簇，允许整批零开簇。未直连的 token 仍按纯语义距离归入最近旧簇或新簇。位置代价只参与直连胜者选择。
3. **跳过无效 FPS。** 启用 `semantic_novelty_dispatch` 后，已有历史中心且有空位的批次先复用 [Torch 参考分配](litgpt/log_kv_cache.py)。仅当有空位的组内存在未直连且到最近旧中心的平方距离严格大于播种阈值的 token 时，才用 `-2` 标记并整批回退到完整 FPS。否则直接提交，混合容量批次中的满载组也沿用 Torch 的直连胜者。`-1` 仍表示 padding。空缓存直接走完整规划，全部满载时沿用 C 的分派。标记不进入提交或回放。

### P1-B 压缩感知分簇

**路由空间的选择取决于阶梯存什么。** Ulysses 256K 配置沿用 `post_rope_mean`，路由使用 pre-RoPE K，阶梯合并旋转后的 K 和原始 V。远距离的相同 key 旋转后可能相互抵消。`mid` / `multi` 合并 pre-RoPE K，读取时按锚点旋转，需要另测锚点误差。

旧 8K [双路模拟](litgpt/log_kv_dual_route_sim.py)在五个观测层关闭位置代价，对比 pre-RoPE 路由 S1 与 post-RoPE 路由 S3。末次归档按样本汇总的簇内平方误差比 `ΣSSE(S3) / ΣSSE(S1)`，K 为 **0.87605**（下降 12.4%），V 为 **1.0425**（上升 4.25%）。平均有效簇数从 13.615 增至 15.501。第 0 层 K 比值为 0.73956，需单列。每个簇实际保留多条摘要，不能据此推断阶梯 K 误差下降 12.4% 或检索质量提高。

[PROD 影子阶梯](litgpt/log_kv_r2_ladder.py)把生产实际提交的分配送入独立缓存，逐次核对私有层、按 `tier_cluster` 识别的共享顶层及副本池。成员按簇与位置还原，必须互斥、覆盖所有归档位置且逐簇质量等于 `n_total`，副本不重复计数。K/V 分别报告精确成员均值的理想误差、实际 INT8 重建误差及差额，汇总全体观测层、第 0 层和排除第 0 层三种口径。对每个已归档 token，分别将其旋转后的 K、原始 V 与所属摘要的解量化向量作差，按维度和成员累加平方误差。审计会在 CPU 暂存原始样本，仅用于短诊断。

### 离线标定与配对实验

在原单卡评测环境运行 [P1 入口](logkv_p1.py)。[实验说明](docs/logkv-p1.md)列出数据要求、旧日志复用与复核方法。

```bash
python logkv_p1.py run --fresh --with-timing
```

共 9 次短评，每次两条样本。用 `niah_multikey_1` 标定一次，再用 `niah_single_2` 跑四组诊断和四组关闭探针的独立计时。核对截断后的 token 哈希，确保校准与评测不重复、四组输入相同。本轮使用 `--attach 1.0 --seed 3.5`。下表编号仅适用于 P1，与[旧版 Seed Stop 长评](#精确池运行命令)分开记录。

#### 单卡 8K 实测

固定 K12 CPT 权重、K24 路由、recent=2048、`P=1024 per_token`。活跃簇数按 36 层 × 8 组 × 2 条样本取平均，直连率只统计后两次归档。K/V 列为第 0、8、16、24、32 层末次归档的 PROD 实际重建平方误差和（SSE，单位为百万）。

| 组别 | 路由设置 | 首次 → 末次活跃簇 | 直连率 | K SSE | V SSE |
|---|---|---:|---:|---:|---:|
| A | 平方半径 1，关闭 `seed_stop` | 24 → 24 | 0.0008% | 6.681 | 18.796 |
| B | 标定直连，播种同 A | 24 → 24 | 50.37% | 6.679 | 18.802 |
| C | 同 B 的直连，历史覆盖，完整 Torch FPS | 14.43 → 14.46 | 42.06% | 11.450 | 27.273 |
| D | 同 C，Torch 预判零开簇，必要时回退 | 14.43 → 14.46 | 42.06% | 11.450 | 27.273 |

- **留位代价（B → C）。** C 三次归档分别新开 8,309、7、13 个簇。K/V 重建 SSE 分别增加 71.42% 和 45.05%，增量主要来自按成员精确均值重建时的误差。检索准确率和 PPL 仍需单独评测。
- **严格一致性（C → D）。** D [复用 Torch 选簇](litgpt/log_kv_cache.py)后，216 次分配哈希全部一致，原有 3 处差异消失。两组各通过 240 条 PROD 阶梯核查，汇总相同。两组与独立参考各有 3/491,520 次 `nearest_tie`，镜像各有 3 次分歧，故 `report.json` 仍标为 `REVIEW`（退出码 2）。见[边界测试](tests/test_log_kv_p1.py)与[旧矩阵复评命令](docs/logkv-p1.md#用修复后的-d-复评旧矩阵)。
- **耗时（C → D）。** 除 72 次冷启动外，D 跳过 126/144 次 FPS（87.5%），另 18 次回退。诊断中全部 216 次决策含读回共 958.74 → 745.82 ms。关闭探针后，`prefill_s_without_probes` 两条样本分别为 7.232 → 5.695 s、4.286 → 4.299 s。收益集中在含首次执行开销的第一条，不能据此外推长上下文吞吐。

**两种分歧要分开看。** 对旧 `matrix_jpw1m7mp` 的第 5、10 层回放 8 批，均复现原 D。相同状态下，旧 `novelty_fused` 在两处改变了直连胜者。按 Torch → Triton 记录，L5/flush 2/位置 5351 为 19 → 9，L10/flush 1/位置 3498 为 10 → 6。两处都仍直连，零开簇判断无分歧。L10/flush 2 在 D 的历史状态上用 Torch 也得到 D，说明第三处哈希差异已受前序分配影响。修复在同级 `matrix_jpw1m7mp_torch` 重跑 D 和计时，保留原结果及严格检查。L0 的三次 `nearest_tie` 属于独立参考与生产路径的比较。

#### 首批播种阈值回放

固定 B 组首批输入和 FPS 顺序，将记录的 `seed_cover` 与 `λ_s × s_h` 比较。`--seed` 调节播种平方半径，随机种子和直连倍数（1.0）不随之改变。下表是 576 个分簇单元的 **CPU 首批回放**，后续开簇和阶梯误差需重新前向。

| `--seed` | 2.0 | 2.5 | 2.75 | 3.0 | 3.5 |
|---|---:|---:|---:|---:|---:|
| 平均开簇数 | 24.00 | 23.73 | 22.67 | 20.47 | 14.43 |
| 开满 K24 | 100% | 95.14% | 77.78% | 50.69% | 16.84% |

**回放能回答什么。** `s_h` 来自有历史中心时的胜者距离，冷启动测的是本批候选间的覆盖距离。可按层和组用 `1 + count(seed_cover > λ_s × s_h)` 反查首批目标簇数对应的阈值范围。距离并列时有些簇数不可达。调到相同簇数也不保证相同重建质量。

若只考察首批 pre-RoPE K 到固定种子的最近距离，记第 j 个种子选入前的最大剩余平方距离为 `c_j`（首个无穷值已剔除，`c_2 = seed_cover[0]`）。前 m 个种子的 SSE 至多为 `n_orphan × c_(m+1)`，前提是记录了下一项。从 m 个补到 24 个，SSE 至少下降 `Σ_{j=m+1..24} c_j`，因为每个补入种子自身的残差降为零。上下界不能直接用于更新后的均值或实际阶梯。判断被拒种子是否只覆盖自身，仍需看逐簇成员数，不能用界的松紧或有效簇数替代。

#### 实验 E 与双阈值实验 F

**8K E/F 已完成，G 暂缓。** 以下 8K 入口用于核对开簇机制和回退成本。E/F 每次都跑 C（完整 FPS）和 D（预判跳过 FPS）。同一实验内要求 C/D 的所有分配哈希和 PROD 汇总严格相同。跨实验固定输入、直连阈值和标定表，允许播种策略改变分配。下文的 flush 从 0 开始，`report.json` 里原有的 `growth.flush` 从 1 开始。

**E 使用统一的 3.0。** 在 3.5 实验的同一 checkpoint 下复用标定表，复现命令如下。已有 E 目录时直接跳到 F。

```bash
ROOT=out/logkv_p1/matrix_jpw1m7mp
python logkv_p1.py run --table "$ROOT/winner.json" --arms C D \
    --task niah_single_2 --attach 1.0 --seed 3.0
```

`matrix_a2d50f8_` 通过 216 次 C/D 分配及每组 240 条 PROD 核查，状态为 PASS，复核列表为空。

- **容量。** 三次归档分别新开 11,791、4、13 个簇。平均活跃簇数 20.4705 → 20.4774 → 20.5000，满载率 50.69% → 50.69% → 51.04%。首批预留 2,033 个位置，后两批只用掉 17 个（0.84%），末次仍有 50/576 个单元最多使用 12 个簇。后续直连率 47.75%，五层末次平均有效簇占比 56.81%。
- **误差。** 五层末次 K/V 实际 SSE 为 8.478 / 20.097 百万，较 B 增加 26.92% / 6.89%，较 3.5 下降 25.96% / 26.31%。相对 B，K 增量约 179.84 万，其中约 179.72 万来自按精确均值重建的误差。优先检查成员如何分组。
- **开销。** D 有 72 次冷启动、10 次满载 fused，另有 120 次跳过 FPS、14 次回退，符合预判条件的批次跳过率为 89.55%。C → D 的 216 次诊断决策总耗时 1,008.96 → 757.05 ms（1.33×），其中回退批次 49.98 → 72.92 ms。两组都走 fused 的批次也有明显计时波动。E 未另测关闭探针的 prefill。

**新增误差集中在中间层。** 以下只比较五个观测层，每层合并两条样本的 16 个 KV 分簇单元。“增幅”按该层 B 的末次 SSE 计算，“贡献”按五层 E 减 B 的末次 SSE 总差计算。

| 层 | E 末次平均活跃 | 首批空位 | 后两批新增 | K 增幅 | K 增量贡献 | V 增幅 | V 增量贡献 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23.50 | 10 | 2 | 0.87% | 0.99% | 0.78% | <0.01% |
| 8 | 19.38 | 74 | 0 | 59.79% | 38.92% | 49.87% | 2.73% |
| 16 | 18.12 | 95 | 1 | 52.60% | 24.62% | 57.32% | 7.46% |
| 24 | 17.12 | 110 | 0 | 63.34% | 35.43% | 89.23% | 87.50% |
| 32 | 24.00 | 0 | 0 | 0.05% | 0.04% | 0.17% | 2.31% |

第 8、16、24 层合计贡献新增 K 的 98.96% 和新增 V 的 97.69%，后两批只用了 279 个空位中的 1 个。第 32 层占 B 五层 V 总误差的 91.97%，自身几乎没有变化。先算每层相对增幅再等权平均，K/V 为 **+35.33% / +39.48%**。两种口径都要保留，尤其单列第 24 层的 V。

E 和 3.5 的首批簇数相对 B 少约 14.7% 和 39.9%，对应末次 K 增幅约为缺口的 1.8 倍。簇数覆盖 36 层，误差只测 5 层，两个点不能推出每个空位的代价。若需细查，可在相同的 5 层 × 8 组内合并两条样本，逐组对照首批簇数缺口与末次相对误差，检查趋势是否由少数组主导。

| 三层合计，E 减 B 的累计 SSE | flush 0 | flush 1 | flush 2 |
|---|---:|---:|---:|
| K | 201,050 | 1,015,625 | 1,779,719 |
| V | 193,598 | 763,151 | 1,264,935 |

三层首批差额仅相当于末次的 11.3%（K）和 15.3%（V），但第 24 层首批 K/V 已分别增加 304.59% / 798.77%。五层合计的首批增幅为 32.67% / 7.07%。相邻快照相减得到累计误差的净变化，包含旧成员经历合并后的变化。首批中心也会影响后续分配，不能把剩余差额都归因于后续阈值。

**先用 E 的日志回放后续阈值。** 固定各次归档前的历史中心和 FPS 顺序，统计 `stage1` 的 `seed_cover` 中严格大于 `fp32(λ_warm × s_h)` 的个数。已有中心时不额外加首个种子。原阈值回放通过全部 1,152 条后续记录，共 17 个新簇。下表只看 flush 1 的 2,033 个空位。一个组需要开簇就会触发整批回退。

| 后续倍数 | 新增 | 空位使用率 | 平均活跃 | 满载率 | 整批跳过 FPS | 第 8 / 16 / 24 层新增 |
|---:|---:|---:|---:|---:|---:|---:|
| 3.00 | 4 | 0.20% | 20.477 | 50.69% | 63/67 | 0 / 0 / 0 |
| 2.50 | 54 | 2.66% | 20.564 | 51.74% | 41/67 | 0 / 0 / 5 |
| 2.25 | 171 | 8.41% | 20.767 | 55.38% | 19/67 | 1 / 8 / 6 |
| 2.00 | 535 | 26.32% | 21.399 | 65.62% | 5/67 | 9 / 28 / 14 |
| 1.75 | 1,301 | 63.99% | 22.729 | 84.38% | 2/67 | 32 / 63 / 71 |
| 1.50 | 1,974 | 97.10% | 23.898 | 98.78% | 0/67 | 74 / 95 / 110 |

**F 固定冷启动 3.0，后续降到 1.75。** 选择这个点是为了让三个重点层有机会使用 166/279 个空位，同时检验跳过率可能降至 2.99% 的代价。按 E 的旧状态单独回放 flush 2 得到的 1,559 个新增簇不能与 1,301 相加。真实 F 的 flush 1 会改变后面的状态。

```bash
E=out/logkv_p1/matrix_a2d50f8_
python logkv_p1.py resume "$E" --warm-seed 1.75
```

命令只读 E，在同级 `${E}_warm1.75` 复用配置和标定表，只跑 F 的 C/D。程序从旧日志还原权重路径，若日志没有记录，先用 `EVAL_CHECKPOINT_DIR` 指定原 checkpoint。末尾打印五层 × 三次归档的对比，完整数值见 F 的 `report.json` 中的 `comparison.rows`。每行是该次归档后的累计 SSE，差值为 F 减 E，负数表示改善。跨 flush 不相加。详见[运行和复核方法](docs/logkv-p1.md)。

**F 实测。** 冷启动与 E 一致，后两批用掉 1,680/2,033 个空位，末次满载率 92.53%。五层末次 K/V SSE 较 E 下降 1.27% / 0.38%，L32 始终满簇且未改善。D 有 110 次 FPS 回退、5 次跳过，未在探测层观察到部分容量 CUDA 快路径与混合容量零开簇分派，状态为 REVIEW。F 较早消耗空位，暂缓 32K F 和统一 2.75 的 G。

### 文档边界路由压力门控

#### B-only 32K 交叉实验

[采集入口](logkv_boundary_gate.py)沿用 P1 的 K12 CPT 权重、K24、P=1024 per-token、INT8 共享顶层和已有 `winner.json`，固定直连平方半径 `s_h`，关闭提前停止播种。只跑 B，8 次 prefill，不解码。先用两个各 16K 的片段观察一次切换，留出足够的切换前后观测点。四篇各 8K 的多边界对照放到后续。

**复现 B。** 从仓库根目录运行一次，输出使用新目录。`run` 采集完成后自动校验并生成报告。已有结果时只运行 `report`，无需加载模型。

```bash
OUT=out/gate_b32k_8gpu
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash diag.sh logkv_boundary_gate.py run --gpus 8 \
  --table out/logkv_p1/matrix_jpw1m7mp/winner.json --out "$OUT"
cat "$OUT/gate_report.txt"
```

若只有一张卡，改用以下串行入口。

```bash
CUDA_VISIBLE_DEVICES=0 bash diag.sh logkv_boundary_gate.py run \
  --table out/logkv_p1/matrix_jpw1m7mp/winner.json --out out/gate_b32k
```

仅用 CPU 复核已有结果时，运行 `python logkv_boundary_gate.py report out/gate_b32k_8gpu`。单卡结果改用 `out/gate_b32k`。

`--gpus 8` 直接用 `diag.sh` 启动一次，不加 `--torchrun`。主进程统一选文、分词和解析 checkpoint。
每张卡加载完整模型，按可见设备顺序分别处理一条完整序列。原始日志保存在 `gpu0` 到 `gpu7`，
全部成功后按序列编号合并，沿用单卡的前缀分配哈希、路由状态、满簇和 Shadow Ladder 校验。
这是样本级并行，每卡 batch=1，单条序列不切分。八卡模式在未指定时把 OMP、MKL 和 OpenBLAS 的线程数设为 1。
这些校验覆盖本次实验内部配对。跨运行逐位一致性需另与相同输入、权重和标定表的单卡结果比对，实际加速比待测。

默认读取 `LONG_PPL_BOOKS`，未设置时用评测 YAML 的 `long_ppl_books`。支持离线 Parquet、JSONL 或目录。
按文件名和记录顺序取最多 8 篇满足长度的不同长文，按前 32768 个 token 的加权词频余弦相似度，先取相似度最低的一对，
再从剩余文档取最高的一对。词汇相似度只能近似反映主题。已有指定材料时，在 run 命令后加
`--texts A.txt B.txt C.txt D.txt`，UTF-8，每篇至少 32768 tokens，依次配成两对。分词后从 16384 切分，
直接拼接 token，不插分隔符。每对按 AA、AB、BB、BA 构造前半篇与后半篇的组合，AA 和 BB 也在相同位置标记对照切点。
`boundaries.json` 记录来源、片段哈希、输入哈希和 checkpoint。每对独立编号，AB 表示 A 的前 16K 接 B 的后 16K。

每条归档 15 批，0 为冷启动，1–7 为前缀基准，8–14 对应 d=0–6，最后 2048 个 token 留在 recent。
完整采集应有 4,320 条分配、34,560 条 Stage 1 和 4,800 条影子阶梯记录。[校验](tests/test_logkv_boundary_gate.py)要求每批归档后均满 K24，同前缀的 0–7 批分配哈希、路由指标及阶梯统计一致，进入第 8 批的 `centroid/n_total/p_hi_c/alive` 哈希相同。影子阶梯须匹配生产缓存，前后缀的成员数和实际 SSE 分别对齐总量。校验失败先排查输入或执行路径，暂停解释效应。

36 层逐组记录 Torch 参考路由的 pre-RoPE K 几何，入口固定 `LOGKV_ROUTING_DIAG_NN_STRIDE=1`，同一层、同一批次在各序列用相同的查询偏移采样 NN。四类互斥事件依次为赢家未变、
换赢家仍直连、失去直连、换赢家且原本也无法直连。`threshold_band` 为最近语义平方距离落入
`(s_h − η, s_h]` 的比例。`novel_frac` 统计超过 `1.75 s_h` 的比例，`conditional_excess` 为超出部分除以
`s_h` 后的条件均值，无超限成员时记 NA。这些指标描述满簇时的压力，不能直接预测 F 的开簇数。

- `gate_report.txt` 分两对列出各指标随 d 的变化，末列检查 AA、BB 在 d=0 相对本身前缀中位数的变化。
- `crossed.csv` 按文档对、层和 d 汇总，`crossed_lane.csv` 保留每组原始四值、两个方向及交叉效应。
  路由和旧成员误差比较 AB 对 AA、BA 对 BB，新成员误差按相同后缀比较 AB 对 BB、BA 对 AA。
  正距离及每 token SSE 取两个比值的几何平均再报相对变化（%），非正值不做对数比较。比例用百分点（pp），
  超额距离用归一化差（delta）。先在组内算交叉效应，再取中位数，n/total 为有效组数与总数。组间相关，只作描述。
- `ladder_by_source.csv` 记录 0、8、16、24、32 层每次归档后的累计快照。按实际摘要成员拆分前后缀质量、
  post-RoPE K 与 V 的实际重建 SSE 和每 token SSE，副本池不重复计入。混合摘要另报数量、覆盖质量和
  `mix_k/v`，即按切点拆成两组真实均值可减少的理想 SSE，逐摘要计算
  `n1 n2 / (n1+n2) × ||μ1−μ2||²` 再求和。`mix_*_share` 为其占理想 SSE 的比例。该量未计额外槽位成本。

#### 如何判断是否需要留位或回收

**先看对照。** 在 `gate_report.txt` 看 AA、BB 相对本篇前缀的变化，再看 `crossed.csv` 中第 0 层和中间层。如果同篇切点本身就有突变，先检查章节、排版或体裁变化。第 0 层同一 token 的 pre-RoPE K 和原始 V 不随上下文变化，可用来提示词汇和格式差异，不能据此判定深层效应全由词汇造成。

**再看交叉效应。** 每个层、组和 d 上计算 `Δ = [(m_AB − m_AA) + (m_BA − m_BB)] / 2`，正距离和每 token SSE 的 m 取对数，展示时转回百分比。新成员 SSE 调换两个对照以匹配后缀。平均可抵消可加的前缀和后缀主效应，单方向差仍含文档差异，无法单独识别两种切换方向谁更难。d=0 进入归档时同前缀状态已核对，d=1–6 包含不同历史更新的累积影响。文档对才是独立复现单位，层和组只用于定位。当前入口固定两对文档，结果仅供初筛。

**区分位置偏好和语义覆盖。** [Torch 诊断](litgpt/log_kv_routing_diag.py)复用直连的 FP32 距离矩阵。设最近语义中心为 s，联合代价胜者为 w，位置代价 `τ = η × gap/(gap + g₀)`。在 B 无容量惩罚且 η > 0 时，理论上有 `0 ≤ s_winner − semantic_min ≤ τ(s) − τ(w) < η`。

- `semantic_admission − admission_rate = lost_admission ≤ threshold_band`。用实测带内质量判断位置项可能改变多少直连决策。以中位数标定不保证该处密度最大。若只有 `orphan_frac` 上升，优先看 `lost_admission` 和 `semantic_min_p50_n`。
- `mean_excess = novel_frac × conditional_excess`（有超限成员时）。结合 `nn_nonzero_p50_n`、`nn_zero_frac` 和 `winner_over_nn`，区分大量邻近的新候选和少量远离群点。样本到中心与样本到样本的距离受中心更新和重复率影响，不能单凭比值断定出现了新模式。F 是否开簇取决于其自身历史覆盖的最大残差和空位。B 与 F 的中心更新后不保证嵌套，B 的超限比例也不能充当 F 的下界。

**最后核对存储代价。** 路由压力很快恢复也可能伴随旧成员受损。同簇不一定进入同一摘要，纯前缀摘要继续压缩也会改变误差。先查 `prefix_k_per_token` 和 `prefix_v_per_token`，再用 `ladder_by_source.csv` 对照 `mixed_frac` 与 `mix_k_share`、`mix_v_share`。相同后缀 token 在不同前缀下的深层 K/V 也会变化。

**Phase 1 和 1.5 复核。** Pair 1 的 d=0 孤立比例按全部分配汇总，从续写 40.18% 升到换文 82.31%，d=6 仍高 13.02 个百分点。Pair 2 对应差值仅 7.46 和 2.66 个百分点。Pair 1 在 d=6 的五层 V SSE 前缀约减少 1,160 万，后缀约增加 1,089 万，总量掩盖了后缀损失。L32 的原始误差尺度很大，不能凭绝对占比决定扩容。E 首批回放中 L32 的 32/32 个单元开满，末段覆盖上界降幅为 3.44%，单凭冷启动轨迹也无法判断换文新簇的价值。

#### Phase 2 32K B/E 配对实验

**问题。** E 能否把预留位用在换文时，降低新文档的重建误差，同时控制前缀和续写代价？只测 Pair 1，一次运行 8 条 32K prefill，不解码。B 是首批满簇的 legacy，E 是历史感知的完整 FPS（冷、热均为 `3.0 × s_h`）。两组的直连平方半径都是 `s_h`，关闭 novelty dispatch 和容量惩罚。固定 K12 CPT 权重、K24、P=1024 per-token、INT8 共享顶层及相同 recent。只改变播种策略，不单独识别某个新簇的因果贡献。

在 ModelArts 仓库根目录启动一次。保留旧 B 的 `boundaries.json`、`winner.json`、原文、tokenizer 和权重原路径。程序按记录的来源重读两篇文档，核对四个片段及四条完整输入哈希，复用原 B 的 LogKV 参数。模型架构和覆盖项沿用同一 probe YAML。输出目录必须不存在。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase2.py run --gpus 8 \
  --reference out/gate_b32k_8gpu \
  --out out/gate_be32k_pair1_8gpu
```

[入口](logkv_phase2.py)在 GPU 0–3 跑 B、4–7 跑 E，各自按 AA、AB、BB、BA 排列。每卡一份模型、一条序列，不加 torchrun。保留各卡原始日志并合并。两组分别校验相同前缀的分配哈希、切点前路由状态、阶梯快照，以及真实缓存与副本的一致性。只要求 B 开满。跨组匹配输入和物理预算，允许缓存状态不同。计数和重放会增加耗时，不能用该运行测吞吐。

```bash
cat out/gate_be32k_pair1_8gpu/phase2_report.txt
# 仅在需要重新汇总时运行，无需 GPU 或原文
python logkv_phase2.py report out/gate_be32k_pair1_8gpu
```

**先读主表。** d=−1 为切点前，d=0–6 覆盖累计 2K–14K 新成员，末尾 2K 仍在 recent。五个观测层为 0、8、16、24、32。每层、每条输入、每组策略内，按实际成员分别计算前后缀的 post-RoPE K 和 V 的 `NMSE = Σ_g SSE_g / Σ_g Σ_i ‖x_gi‖²`，分母用该群体本次前向的原始向量能量。五层等权平均，不跨层合并分母。精确副本不重复计入阶梯。快照不可跨 d 相加。

- `phase2_report.txt` 显示 `(E−B) × 10⁶`，负值表示 E 误差更低。先看 d=0 和 6 的 `suffix_k/v` 在 AB、BA 是否下降，再看同篇 AA、BB 和前缀是否付出代价。`paired.csv` 保留各层和 ALL5 的未缩放差值。交互项为换文差值均值减续写差值均值。方向上，后缀 AB 对 BB、BA 对 AA，前缀 AB 对 AA、BA 对 BB。交互项为负也可能来自续写恶化。
- `ladder.csv` 保留各组原值、能量、绝对 SSE、前缀相对切点的 SSE 净变化、占用和当批合并数。总 SSE 仅供参考。`cache_bytes` 统计观测层去重后的缓存 buffer，排除 cos/sin 与诊断副本，不代表峰值显存。`shadow.jsonl` 按组记录私有 Beta 多子合并及共享层同簇合并，`*_prefix` 只计切点后涉及旧成员的合并。简报累计统计 d=0 至当前批的前缀合并数。按同层、同组和同簇对照 `prefix_k/v_by_cluster` 的快照变化，用合并减少解释可能的历史冻结，不能直接计作新内容收益。
- `load.csv` 汇总 36 层当批实际空位、新开数、流入新簇的成员数、d=0 所开簇在本批收到的成员数、孤立成员数，以及流量的有效簇数 `exp(H)`、top1/top4 份额和活跃但无流入的簇数。计数按层和 KV 组累加，集中度按有定义的组等权平均。简报中 new、d0mass、orphan、moved 的分母都是当批总分配数。unfed 为切点前已经活跃、切点后截至当前仍无流入的簇数。`dispatch.jsonl` 的 `loads[g]` 按簇保留实际、直连、孤立及影子计数，按同层事件序号除以 15 获取序列号。
- [负载影子](litgpt/log_kv_phase2.py)只读真实决策。融合路径额外重放，分配 ID 不一致即失败。固定本批直连和实际种子，以旧中心和本批新种子为候选。每个其余孤立 token 只向本批实际流入量更低且语义距离最近的簇提议一次，按额外平方距离从小到大处理，当前流量差至少 2 才模拟移动。`next_gap/lower_gap` 为次选和较轻候选相对实际簇的平方距离差除以 `s_h`，组内中位数后取均值。`extra_per_move` 为每次模拟移动的平均归一化代价。影子不写缓存、不更新下一批、不能预测 V 或任务收益。

**Phase 2 与 2.5 的结果。** Pair 1 的两个换文方向平均，E−B 后缀 K/V NMSE（×10⁶）在 d=0 为 +1,794/+7,636，d=6 仍为 +3,260/+19,917。E 没有抵消前期代价。空簇也不能接收私有摘要，AB 和 BA 切点前可用的私有阶梯槽分别只有 B 的 75.4% 和 93.3%。到 d=6，AB 的前缀共享层合并从 B 的 0 增到 E 的 21,509。保留空位会同时限制私有存储，做容量实验需一起核算。

[Phase 2.5](phase25.py) 离线复核在 d=0 发现，排除 L0 后，流入占比与历史 V 误差增量的斜率在 AB 的 32/32、BA 的 31/32 个单元为正。但 BA 上 state 和 carry 模型对影子分配的历史 V 误差变化预测分别为 +2,875 和 −1,358（NMSE ×10⁶）。相近的留出误差无法确定干预方向，旧日志也没有记录替代分配下的成员向量与摘要。

#### Phase 2.6 七批影子阶梯

**目标。** 在固定 B 前向产生的 K/V 上，测量通用负载分散规则对历史和新成员重建的净影响。只跑 Pair 1 的 B，GPU 0–3 依次为 AA、AB、BB、BA。每卡一个 32K prefill，不解码。保留 Phase 2 目录里的 `boundaries.json`、`winner.json`、`prompts.jsonl`、`dispatch.jsonl` 以及原路径的权重、tokenizer 和原文。在仓库根目录执行一次，不加 torchrun，输出目录须为新目录。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase26.py run --gpus 4 \
  --reference out/gate_be32k_pair1_8gpu \
  --out out/gate_lb32k_pair1_4gpu
```

[入口](logkv_phase26.py)复用 Phase 2 的 B 配置、标定表和输入哈希，核对 36 层每条输入的 15 批分配哈希及 d=0 负载。五个观测层继续用 PROD 副本逐批核对生产阶梯，另建独立 LB 副本。前八批重放 B 分配并核对中心、阶梯和副本池。d=0 从相同状态开始，核对初始分配后提交影子分配，汇总时与 Phase 2 的影子流量对照。d=1–6 按 LB 自己更新后的中心和位置重算直连和孤立分配，沿用同一移动规则，连续更新 LB 阶梯和副本池。模型只读取 B，LB 不影响注意力、后续层输入或生产路由。该模拟不测任务得分、实际吞吐或针对压缩压力的新策略。

```bash
cat out/gate_lb32k_pair1_4gpu/phase26_report.txt
# 可选，重新汇总只需 Python 标准库和本次合并日志
python logkv_phase26.py report out/gate_lb32k_pair1_4gpu
```

- **主判据**看 d=6 的 AB、BA，结合 d=0–6 轨迹和 AA、BB 续写代价。简报每行给出五层等权的 LB−B NMSE（×10⁶），负值有利于 LB。K、V 分列，每层总量为前后缀 SSE 之和除以两者能量之和，先在层内汇总八组。不能直接加两个 NMSE，也不能跨批累加快照。若仅前缀改善而后缀受损，需看总量和方向一致性。分层结果单列词汇对照 L0。简报末尾另按 Phase 2.5 口径报告 d=0 的前缀变化，排除 L0 后对 32 个单元等权计算 NMSE 差值均值、其中从零激活簇的贡献和改善单元数。
- `phase26_paired.csv` 按层和 ALL5 给出未缩放 NMSE、原始 SSE、能量、各级条目数、累计合并和缓存 buffer 字节。简报列出 d=0、6 的私有两级、共享层、精确副本占用，前缀 Beta 和共享层累计合并。相同分配预算允许实际占用不同，字节数不含额外实验副本和工作区。精确副本不计入阶梯 SSE。
- `lb.jsonl` 保留每层每组的 LB 决策和阶梯统计。`orphan` 和 `moved` 基于 LB 当批自己的初始分配，`changed` 比较 LB 最终分配与 B，简报三项均除以当批全部分配数。`extra_per_token` 和 `extra_per_move` 以 `s_h` 为单位，只衡量移动引入的语义平方距离增量。
- `phase26_cohorts.csv` 按 d=0 净流量将簇固定分为流出、已有流入后增收、从零激活、净流量不变四组。记录累计流入、底层私有压缩涉及的历史和新增输入行数、共享层插入数、实际 SSE 和对同层 NMSE 差值的贡献。按簇归属分解时，新成员可跨组迁移。该分解用于定位代价来源，不能单独解释因果。

#### Phase 3 延迟开簇 23+1

**问题。** 只把最后一个簇推迟到已知的 16K 边界，后缀收益能否抵消前缀代价？Phase 2.6 的通用负载分散在 Pair 1 换文 d=6 时，平均总 K 变差、总 V 改善。用 [Phase 2.7](phase27.py) 复核同一对文档，B 的第 21–24 个簇在后七批前缀中的累计流入中位数为 498.5，前 20 个为 412。末位种子有持续流量，仍需实测推迟开簇的净影响。

**对照。** 生产 B 首批开满 24 簇。独立影子 G 在 f=0 用相同的 legacy FPS 开 23 簇，f=1–7 保留最后一个槽位。f=8（d=0）起恢复原规则，有孤立 token 时才开第 24 簇，未开则后续批次仍可开。AA、BB 续写也按同一时刻解锁。K24、每簇私有宽度 356、共享层和 P1024 per-token 精确池预算不变，预留期间空簇的私有容量闲置。全程不回收、合并语义簇或重分配历史 token。

在 ModelArts 仓库根目录启动一次，输出目录须为新目录。保留**原始 B 实验**的 `boundaries.json`、`winner.json`、`prompts.jsonl`、`dispatch.jsonl` 和原路径的文档、tokenizer、checkpoint。GPU 0–3 跑 Pair 1，4–7 跑 Pair 2，每对依次 AA、AB、BB、BA。每卡一次 32K prefill，不加 torchrun。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase3.py run --gpus 8 \
  --reference out/gate_b32k_8gpu \
  --out out/gate_23plus1_32k_8gpu

cat out/gate_23plus1_32k_8gpu/phase3_report.txt
# 可选，使用合并日志和 Python 标准库重新汇总
python logkv_phase3.py report out/gate_23plus1_32k_8gpu
```

[入口](logkv_phase3.py)核对原始片段、八条输入和 B 在 36 层的 15 批分配哈希。L0、8、16、24、32 逐批复核 PROD 阶梯，G 从首批开始按自己的中心、阶梯和精确池连续更新。两臂使用同一批 B 前向的 K/V，检查各自的配对前缀、成员质量、输入能量、缓存字节和分级占用。模型只读取 B。该诊断使用已知边界，不能证明在线检测能力、端到端生成质量或吞吐收益。

- `phase3_report.txt` 给出 G−B 累计 NMSE ×10⁶，负值有利于 G。层内汇总八组，前后缀的 SSE 和能量分别相加再相除，五层等权，K/V 分列。d=−1 看留位成本，d=0 看首次响应，d=6 看七批后的总量。第 24 簇的 active、fed、load% 分别为已开簇的组数、当批接收成员的组数和当批全部分配中的占比。末尾对照共享层占用和边界后涉及前缀的累计合并。
- 每对分别计算 switch=(AB+BA)/2、control=(AA+BB)/2、interaction=switch−control。优先看 d=6 换文总 K、V 能否同时改善，再核对两个方向、第二对文档和续写代价。仅交互项为负或仅后缀改善均不足以判定净收益。
- `phase3_paired.csv` 记录每批分层和 ALL5 的未缩放 NMSE、SSE、能量、槽位使用、合并与缓存占用。快照不能跨批相加。精确副本不计入阶梯 SSE，缓存字节按单臂统计，不含诊断副本及工作区。`delayed.jsonl` 保留 G 各组实际开簇编号（从 0 开始）、成员数和分配哈希。

#### Phase 3.1 留位成本与适应收益

Phase 3 的 d=6 换文结果（G−B 总 NMSE ×10⁶，K/V）为 Pair 1 −91.6/+753.8、Pair 2 +220.7/+2554.2。相对续写，两对的换文差值均改善，但统一留位未使 K、V 同时获益。[Phase 3.1](phase31.py) 离线检查代价何时出现、哪些组有机会获益，以及首批信息能否选中它们。生产路由、每簇宽度和总预算保持不变，组间不借用容量。

在 ModelArts 仓库根目录执行。只需 Python 标准库和 Phase 3 合并日志，无需 GPU、权重、原文或重跑 prefill。保留输入目录中的 `boundaries.json`、`winner.json`、`reference.json`、`prompts.jsonl`、`dispatch.jsonl`、`shadow.jsonl`、`delayed.jsonl` 以及 `stage1/routing_diag_rank0.jsonl`。输出目录须在输入目录外且尚不存在。省略 `--out` 时仅打印简报。

```bash
CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh phase31.py out/gate_23plus1_32k_8gpu \
  --out out/gate_23plus1_phase31

cat out/gate_23plus1_phase31/phase31_report.txt
```

**口径。** 简报 NMSE 乘 10⁶，CSV 保留原值。差值以首批满簇 B 为基准。四个唯一前缀各计一次，分别配对 AB 与 AA、BA 与 BB。P 是 f=7 的边界前差值，C 和 W 是同一 d 的续写和换文差值，负值表示误差下降。适应收益 A=C−W，换文净收益 N=−W，二者为正才表示对应收益。C 包含边界后更新，不能替代 P。仅 C>10⁻¹² 时列 A/C。先在层内按输入能量归一化，再等权平均各层。ALL5 包含 L0/8/16/24/32，EXCL0、EXCL32 分别剔除一层，MID3 只含 L8/16/24。

**选组。** 每个观测层内，S 按 B 首批第 24 簇的成员数（含种子）升序选择两个组，并列取组号较小者。选中组全程使用 G 的轨迹，其余组用 B。R 为均匀随机选两组的精确期望，R−B=(G−B)/4。各组对层差值的贡献为该组 SSE 差除以全层输入能量，不能直接加各组 NMSE。所有组合使用固定 B 前向输入，仍在已知的 f=8 解锁，无法测量改变前向后的生成质量或在线边界检测能力。

**事后上限。** 每个换文方向和层范围独立求解，所有层联合选择同一套用于 K、V 的组，最小化 d=6 的 max(W_K, W_V)。`free` 每层允许 0–8 组，两项不能同时低于 −10⁻¹² 时回到零留位。`two` 每层恰选两组。同一选择原样用于对应的前缀和续写，报告由此产生的代价。事后选择使用未来信息，仅衡量可达空间，不用于 S。

| 文件 | 复核内容 |
| --- | --- |
| `phase31_paired.csv` | 各批、各层和四种汇总口径的前缀、后缀和总误差。G−B 的原始 SSE 差、每成员差、理想均值与存储残差的 NMSE 差、占用差和累计合并差。每成员按层、组、token 计。快照不跨批相加。 |
| `phase31_costs.csv` | 各方向 d=0–6 的 G、S、R 分解，分别记录 P、C、W、A、N。 |
| `phase31_lanes.csv`、`phase31_layers.csv` | d=6 的 160 个配对组及 20 个前缀×层。分开记录组内 NMSE、对整层的贡献、G 第 24 簇流量、合并及共享层压力。每层每前缀在八组内计算 Spearman 相关，常量或不足三组留空。简报给有效相关的中位数。 |
| `phase31_oracle.csv` | 每种约束下的事后选择、组数、K/V 是否同时改善及对应代价。mask 使用从零开始的“层号.组号”。 |

先看四个前缀 f=0–7 的每成员误差和 NMSE 是否持续扩大，避免将原始 SSE 随样本数增长直接外推到长上下文。再看事后共同改善空间、续写损失与 S 相对 B 和 R 的表现。理想 SSE 来自实际成员到簇内各摘要精确均值的偏差，存储残差包含 INT8 和更新误差。相关性不能单独确定损失来源。

#### Phase 3.2 跨文档留位验证

Phase 3.1 中，四个前缀的平均 K/V 留位损失（NMSE ×10⁶）从 f=0 的 +110.8/+505.6 升至 f=3 的 +831.5/+4493.5，f=7 回落到 +681.2/+3935.4。事后按换文选组能让四个方向的 K、V 同时改善，但用首批第 24 簇成员数选两组，40 个选中组里仅 10 个双赢，随机期望为 9.5 个。[Phase 3.2](phase32.py) 检查首批少开一簇的实际重建代价能否预测留位价值。

在 ModelArts 仓库根目录运行。直接读取 [Phase 3.1 所列的原始 Phase 3 合并日志](#phase-31-留位成本与适应收益)，只用 CPU 和 Python 标准库。无需 Phase 3.1 的 CSV、模型或原文。输出目录必须在输入目录外且尚不存在。省略 `--out` 可只打印简报。

```bash
CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh phase32.py out/gate_23plus1_32k_8gpu \
  --out out/gate_23plus1_phase32
```

**双向留出。** Pair 1 定阈值、Pair 2 验证，再交换两对文档。脚本校验文档、16K 片段哈希及 Phase 3 原有的输入、分配、前缀、预算和阶梯轨迹。主规则 `cost=max(dk,dv)`，其中 dk、dv 是首批 2,048 个 token 在组内的 G−B 总 K、V NMSE 差。仅使用 f=0 选组，一个阈值覆盖五层所有组，分数 ≤ 阈值时留位，并列一起选。同一前缀的换文与续写共用一套选择，K、V 共用，所有批次不变。选中组采用 G 的整条轨迹，其余组采用 B。

**判据。** 各组 SSE 差除以整层输入能量后求和，五层等权，再对 AB、BA 两方向等权。P 为 f=7 的前缀差。主判据使用 d=6 的累计总 NMSE 差，W 表示换文，C 表示对应续写，M=(W+C)/2。K 和 V 均须满足 W < −10⁻¹² 且 M ≤ 10⁻¹²，容差仅用于舍入。训练对枚举各个不同分数，合格阈值中依次最小化 max(W_K,W_V)、max(M_K,M_V)、留位数。无合格阈值就保留 B。验证对直接应用冻结阈值，退化也如实保留。零留位记为 OFF，不计成功。

**读简报。** `phase32_report.txt` 的 P/W/C/M 按 K/V 列出，乘 10⁶，负值更好。n 为留位组数，每对共 80 组。训练列 `candidates/joint/eligible` 依次为阈值总数、换文双赢数、兼顾续写后剩余数。先看两次留出是否都 PASS，再检查方向、排除 L0 或 L32 的结果，以及同数量随机对照。所有对照与分层结果只用于诊断，不据此重新选主规则。

- `matched` 按主规则在每个前缀、每层的留位数计算均匀随机选择的精确期望。`cost2`、S 分别按 cost、B 首批第 24 簇负载选最小两组，并列优先小组号。R2 是随机两组的期望，G 是全留位。
- `layers` 在训练对枚举整层子集，沿用主判据。`static` 只保留在训练对两方向均值上单独达标的固定层号和组号。另给出 dk、dv、Beta 合并数增量、私有条目减少数、最大簇流量占比增量、B 第 24 簇负载各自的单阈值结果。
- CSV 保留原始单位。`phase32_train.csv` 记录训练选择，`phase32_test.csv` 给出留出结果和主规则 d=0–6 轨迹。`phase32_lanes.csv` 列出 160 个组的首批特征、组内误差差值、整层贡献和各规则选择权重。`phase32_ranks.csv` 记录每个前缀、每层八组内的 Spearman 相关，常量留空。简报给出有效相关的中位数及数量，A=C−W。

此复核沿用 B 前向、固定私有容量和已知 f=8 解锁时刻。主信号需要同时观测首批 B、G 两种重建。只有两对文档，结果只用于筛选研究方向，无法验证在线触发、额外计算开销或生成质量。

#### Phase 3.3 固定 23 簇对照

Phase 3.2 的主规则在两对文档的 34、38 个候选阈值中均未找到换文 K/V 双赢的选择。整层留位也未选出合格组合，固定组号在两个留出方向都失败。先用 [Phase 3.3](logkv_phase33.py) 回答一个更直接的问题。前八批历史完全相同时，在 16K 解锁第 24 簇对换文的帮助有多大，续写时能否获得相同收益？

| 方案 | f=0–7 | f=8–14 | 本轮来源 |
|---|---|---|---|
| B | 24 | 24 | 生产前向，逐批核对 Phase 3 |
| G | 23 | 解锁最后一簇，沿用原开簇规则 | 直接读取 Phase 3 的 Pair 1 影子记录 |
| H | 23 | 23 | 独立影子阶梯，始终禁止使用第 24 簇 |

三个方案都分配 K24、每簇两级等宽私有阶梯（每级 356）、相同共享层和 P1024 per-token 精确池。H 不借用空簇容量，不合并语义簇。H 自己更新路由中心和阶梯，模型始终读取 B。所有方案仍按 16K 切分前后缀。

在 ModelArts 仓库根目录执行一次。保留 [Phase 3 合并日志](#phase-31-留位成本与适应收益) 和原路径的 checkpoint、tokenizer、Pair 1 原文。四卡依次运行 AA、AB、BB、BA，每卡一次 32K prefill，无需 torchrun 或 Phase 3.1/3.2 的 CSV。输出目录须在原目录外且尚不存在。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase33.py run --gpus 4 \
  --reference out/gate_23plus1_32k_8gpu \
  --out out/gate_h23_32k_pair1_4gpu

cat out/gate_h23_32k_pair1_4gpu/phase33_report.txt
# 可选，合并完成后用标准库从新目录重新出报告
python logkv_phase33.py report out/gate_h23_32k_pair1_4gpu
```

**核对。** 运行前恢复原配置、标定表及四个 prompt，检查原文片段和输入哈希。新目录保存 G 的 `delayed.jsonl`、H 的 `held.jsonl` 和原实验校验值。汇总时核对 B 全 36 层 15 批分配哈希、五个观测层的 B/G 记录指纹、H 与 G 前八批的全部已记录字段、H 各批活跃簇及末槽流量、输入能量、阶梯占用和缓存字节。任一不匹配即报错。

**判读。** 简报按 K/V 列出累计 NMSE 差 ×10⁶，先在层内按能量归一化，再等权平均 L0/8/16/24/32。H−B 衡量全程少用一簇的影响，G−H 为负表示解锁有利，G−B 衡量延迟方案相对首批全开的净效果。三者满足 G−B = (H−B) + (G−H)。换文 W 取 AB、BA 均值，续写 C 取 AA、BB 均值，混合 M=(W+C)/2。重点看 d=6 的总 K/V 及 d=0–6 的变化。换文额外收益 `gain=(H−G)换文−(H−G)续写` 为正表示解锁在换文时更有利，还须检查换文本身有无改善。

- `phase33_paired.csv` 给出 15 批的各层及 ALL5 前缀、后缀、总误差和三组差值，含各级条目数、累计合并、末簇负载与缓存字节。缓存字节按各方案分别计算，不含额外实验副本和临时工作区。
- `phase33_contrasts.csv` 给出 d=0–6 的 AB 对 AA、BA 对 BB 和两方向平均，含 W、C、M 和换文额外收益。CSV 的 NMSE 未缩放。快照不能跨批相加。

**Pair 1 实测。** d=6 换文总 K/V NMSE 差（×10⁶）为 G−H −520.6/−1836.5、G−B −91.6/+753.8。与全程只开 23 簇相比，边界解锁同时改善 K、V。与首批开满相比，V 仍有损失。解锁同时增加语义中心和可用私有存储，无法把收益单独归因于语义适应。

#### Phase 3.4a J 组离线容量复核

Pair 1 在 d=6 的总 NMSE 差 ×10⁶（K/V）中，G−H 换文为 −520.6/−1836.5，续写为 −130.4/−628.2。释放第 24 簇对换文更有帮助，但换文 G−B 仍为 −91.6/+753.8。[phase34a.py](phase34a.py) 固定 G 的语义分配，检查提前使用闲置阶梯能多保留多少摘要，以及这部分收益会被后续共享层合并抵消多少。

在 ModelArts 仓库根目录执行。只需 Python 标准库和 Phase 3.3 合并目录，无需 GPU、模型、原文或原 Phase 3 目录。保留 `boundaries.json`、`winner.json`、`reference.json`、`phase3_checks.json`、`prompts.jsonl`、`dispatch.jsonl`、`shadow.jsonl`、`delayed.jsonl`、`held.jsonl` 和 `stage1/routing_diag_rank0.jsonl`。输出目录须在输入目录外且尚不存在，省略 `--out` 只打印简报。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh phase34a.py out/gate_h23_32k_pair1_4gpu \
  --out out/gate_h23_32k_pair1_phase34a
```

**唯一对照。** 复用 Phase 3.3 的 B/G/H 指纹、前缀和逐批阶梯检查。对 AA、AB、BB、BA 的 L0/8/16/24/32 各 8 组分别回放 15 批。每个物理簇独占两级各 356 槽，组内共享顶层 8,544 槽，精确池 P1024 不变。

1. 每组只用 G 首批计数选负载最大的语义中心，并列取最小编号。最早 356 个成员按原时间顺序跨批存入第 24 条物理阶梯，其余成员写原阶梯。语义归属不变。
2. 在 G 实际开出第 24 个中心的那批写入前，按已存数量把这一段单成员行一次性计入本组共享层，保留原归属。空槽不足即报错。此后第 24 条阶梯只接收新中心的成员。若始终未开簇则不迁移。
3. 按[占用公式](logkv_phase26.py)回放各物理簇。累计 Beta 减行数等于第二级私有行数加自然溢出行数，迁移行单独计入共享层。每组累计共享合并数为 `max(0, 累计进入共享层的行数 − 8544)`，逐批核对 G 的实际共享合并数。

**输出与判读**

- `phase34a_report.txt` 对比 B/G/J 私有与共享摘要总行数，不含精确副本。f=0、7 的相同前缀各列一次，f=8、14 对应 d=0、6。`saved` 为 G 的累计 Beta 减行数减去 J 的对应值（每组至多 178），`extra` 为 J 比 G 多做的共享合并次数。`gain = saved − extra` 给出 J 相对 G 净增的摘要行数，`+/-` 给出净增和净减的组数。
- `phase34a_lanes.csv` 逐组记录中心编号（从 0 起）、分段长度、开簇批次、迁移数量、迁移后且本批写入前的空槽、各级占用及首次满载批次。未发生的事件留空。`phase34a_paired.csv` 按层及 ALL5 汇总。`earlier` 和 `max_lead` 仅在 G 和 J 都已满载的 KV 组中统计 J 提前写满的组数与最大提前批数，只有一方满载的组单列。快照不可跨批相加。
- 先看 f=7 的增量到 d=6 还剩多少，分别检查换文和续写。若共享层基本抵消了额外行数，先复核迁移代价。若仍有净增，再考虑用真实影子阶梯测 K/V。Beta 输出包括单成员行，无法从计数还原非单成员合并次数。此回放不执行迁移，也不测量 J 的 NMSE、映射与工作区字节或生成质量。

#### Phase 3.4b J 组真实影子阶梯

Phase 3.4a 在 d=6 的 AA、AB、BB、BA 上预计 J 比 G 分别多保留 7,100、7,120、5,944、6,143 行。160 个观测组中 149 个增加，11 个持平。[logkv_phase34b.py](logkv_phase34b.py) 用真实 K/V 检查这些行能否降低重建误差。生产 B 提供模型输入和路由基线，G、H 复用 Phase 3.3 的记录。J 只在 L0/8/16/24/32 的独立副本运行，不参与模型注意力。

在 ModelArts 仓库根目录启动一次，每卡一条序列，依次为 AA、AB、BB、BA。保留 Phase 3.3 合并目录、其中记录的原文、tokenizer、checkpoint 和 Phase 3.4a 的两个 CSV。输出目录须在两个输入目录之外且尚不存在。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase34b.py run --gpus 4 \
  --reference out/gate_h23_32k_pair1_4gpu \
  --replay out/gate_h23_32k_pair1_phase34a \
  --out out/gate_j_32k_pair1_4gpu
cat out/gate_j_32k_pair1_4gpu/phase34b_report.txt
```

**存储与核对**

- [J 副本](litgpt/log_kv_phase34.py) 沿用 G 的 23+1 决策和中心更新。按 3.4a 的规则将首批最大中心最早的 356 个成员单独存入末条阶梯第一级。第 24 个中心实际开出前，把这段单成员行按时间顺序移入组内共享空槽，保留原语义归属，随后正常开簇。空位不足即中止。未开簇时不迁移。
- 24 条等宽私有阶梯和 P1024 预算不变。未分段模式下，暂用未开中心已有的 `current_segment` 字段保存原中心编号加一，开簇时清零。迁移在现有缓冲区之间直接复制 INT8 K/V、尺度及各行元数据，逐字段核对，无额外 K/V 暂存区。按方案核对常驻缓存字节，排除只读 RoPE 表、实验副本和诊断工作区。该数值不代表整项实验的峰值显存。
- 启动前从 Phase 3.3 重算并核对两个 CSV，恢复原标定表并核对输入哈希。汇总时核对 B 的 36 层分配、五层 B/G 指纹和 H 记录。J 的 2,400 条逐组逐批记录须与 G 的分配哈希及开簇轨迹一致，并与 3.4a 的迁移量、空位、各级行数、Beta 输出及共享合并数吻合。每批检查成员唯一覆盖、质量、位置与 K/V 输入能量。任一核对失败均报错。

**结果判读**

- 简报按 Phase 3.3 口径报告五层等权的累计 NMSE 差 ×10⁶，负值有利于 J。先看 f=7 与 d=0–6 的 J−G，判断固定语义分配下提前存储及后续迁移的合计影响。精确池照常更新，单列占用，不计入摘要重建误差。再看 d=6 的 J−B。换文 W=(AB+BA)/2 的总 K、V 差都小于零，且与续写 C=(AA+BB)/2 等权后的两项都不大于零，才记为 PASS。只衡量 Pair 1 在固定 B 输入下的摘要重建，不能推断生成质量。
- `split.jsonl` 保存 J 的逐组明细。`phase34b_paired.csv` 给出各层和 ALL5 的 B/G/H/J 误差、占用与合并计数，`J_beta_rows` 含单成员输出，`J_beta` 仅计实际合并，`gain` 是 J 相对 G 多保留的行数。`phase34b_contrasts.csv` 分方向及平均列出换文、续写和等权结果。CSV 的 NMSE 未缩放。只需新目录即可用 `python logkv_phase34b.py report out/gate_j_32k_pair1_4gpu` 离线复核并重建报告。

#### Phase 3.5 Pair 2 跨文档验证

Pair 1 的 Phase 3.4b 在 d=6 通过判据。五层平均总 NMSE 差 ×10⁶（K/V）中，J−B 换文为 −655.9/−1643.7，续写为 −284.1/−473.2。换文 J−G 的改善几乎全部来自前缀。Pair 2 原有 G−B 换文为 +220.7/+2554.2，留位代价更高。[logkv_phase35.py](logkv_phase35.py) 在这对文档上复用相同的 J 策略，固定 356 行、23+1、16K 已知边界、K24/P1024 和判据。

在 ModelArts 仓库根目录启动一次。保留 [Phase 3](#phase-3-延迟开簇-231) 八条序列的合并日志及其中记录的 checkpoint、tokenizer 和 Pair 2 原文。无需 H、Pair 1 原文或 Phase 3.4 的输出。请使用输入目录外尚不存在的输出目录。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase35.py run --gpus 4 \
  --reference out/gate_23plus1_32k_8gpu \
  --out out/gate_j_32k_pair2_4gpu
cat out/gate_j_32k_pair2_4gpu/phase35_report.txt
```

1. 启动模型前，核对原文分段和 prompt 哈希，从原序列 4–7 提取 Pair 2 的 B/G 记录，按 AA、AB、BB、BA 映射到本地编号 0–3。用 Phase 3.4a 的方法回放全部 15 批，检查第 24 个中心实际开出前的共享空位。任一组装不下应迁移的行即中止，不缩短分段或强制合并。
2. 每卡一次 32K prefill，生产 B 提供真实输入，G 直接读取原记录。只有 L0/8/16/24/32 运行 J 影子阶梯，J 不参与模型注意力。汇总时核对 B 的 36 层分配哈希、五层 B/G 记录指纹、J 与 G 的语义分配、缓存字节和 2,400 条逐组逐批回放记录。
3. 先看 J−G 的前后缀和总误差，再看 J−B。Pair 2 单独判定，d=6 换文 W 的总 K/V 差都小于零，且换文与续写等权 M 的两项都不大于零才记为 PASS。FAIL 表示未通过收益判据，输入或回放不匹配则直接报错。结果只衡量已知边界和固定 B 输入下的摘要重建。

`phase35_replay_lanes.csv` 和 `phase35_replay_paired.csv` 记录迁移及容量回放。`split.jsonl`、`phase35_paired.csv` 和 `phase35_contrasts.csv` 给出 J 明细及 B/G/J 配对结果，CSV 的 NMSE 未缩放。只需新目录即可用 `python logkv_phase35.py report out/gate_j_32k_pair2_4gpu` 离线复核并重建报告。

#### Phase 3.6a B+ 离线容量复核

**为什么保留首批 24 簇。** 固定 G 的 23+1 路由，J 只调整早期成员的存放方式。d=6 换文时，J−G 的总 NMSE 差 ×10⁶（K/V）在 Pair 1 为 −564.4/−2397.5，在 Pair 2 为 −580.5/−2655.1。两对的改善几乎都来自前缀。但与首批全开的 B 相比，J 在 Pair 1 通过，Pair 2 的混合 V 仍增加 10.1。[Phase 3.6a](phase36a.py) 因此固定 B 的分配，先检查提前直写共享层能多保留多少摘要行。

在 ModelArts 仓库根目录运行，只需 Python 标准库和 [Phase 3](#phase-3-延迟开簇-231) 的合并目录。保留 `boundaries.json`、`winner.json`、`reference.json`、`prompts.jsonl`、`dispatch.jsonl`、`shadow.jsonl` 和 `stage1/routing_diag_rank0.jsonl`。无需 GPU、原文、checkpoint、G 记录或后续阶段的输出。输出目录须在输入目录外且尚不存在，省略 `--out` 仅打印简报。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh phase36a.py out/gate_23plus1_32k_8gpu \
  --out out/gate_bplus_32k_phase36a
```

**固定对照。** 核对 36 层 B 的分配哈希，在 L0/8/16/24/32 的各 8 组回放两对文档的 AA、AB、BB、BA。每组按首批实际负载 `loads[g].counts` 选出最多成员的中心，并列取最小编号，全程不换。其最早 356 个成员跨批累计，入档时直接作为单成员摘要进入本组共享层，不再写私有阶梯。其余成员照常写入。无需知道换文边界。私有阶梯仍为每簇独占两级各 356 行，共享层仍为每组 8,544 行，满后照常合并，直写行不锁定。此操作只改变摘要压缩时机，不新增精确副本。P1024 精确池保持固定，不计入摘要行数。

**输出与判读**

- `phase36a_report.txt` 列出首批、边界前和末批（f=0/7/14）的五层合计，相同前缀只展示一次。`sent` 为累计直写行数，`done` 是已累计至 356 行的组数。`saved` 为 B 相对 B+ 多产生的 Beta 输出行数（含单成员输出），`extra` 为 B+ 额外共享合并数。`gain = saved − extra` 可为负，每条序列最多净增 7,120 行。`+/-` 给出净增和净减组数。
- 共享层首次写满按组判定，恰好写满时可以尚未合并。`early/max` 只统计两者都已满的组，给出 B+ 提前写满的组数及最多提前几批。`B+only` 单列仅 B+ 已满的组。
- `phase36a_lanes.csv` 逐组记录 15 批的固定中心编号（从 0 起）、当批和累计直写量、各级占用、首次满载批次及累计合并数。`phase36a_paired.csv` 按层及 ALL5 汇总，`BP` 表示 B+。逐批核对 B 的真实占用及共享合并数。快照不可跨批相加。计数无法判断哪些直写成员仍保持单成员状态，也无法推算 K/V 重建误差或生成质量。

**末批回放结果。** 八条序列共节省 56,837 行，额外共享合并抵消 3,671 行（6.5%），净增 53,166 行。320 个组次中 303 个净增、17 个持平。Pair 1 共多做 2,222 次共享合并，其中 2,209 次集中在 BB、BA。这两条序列仍分别净增 5,979、6,052 行。行数增加能否降低误差，需用真实 K/V 验证。

#### Phase 3.6b Pair 2 B+ 真实影子阶梯

先复核 J 未通过的 Pair 2，检验保留全部路由中心并改变早期写入位置，能否同时降低换文 K/V 误差并避免混合 V 回退。

**固定对照。** [实验入口](logkv_phase36b.py) 在 AA、AB、BB、BA 上各重跑一次 32K 前向。生产 B 首批开满 24 簇，只有 B 参与模型注意力。[B+ 影子阶梯](litgpt/log_kv_phase36.py) 从首批开始使用 B 的同一份 token 分配。每层每组固定首批最忙中心，并列取最小编号，按位置跨批累计最早 356 个成员（含种子），直接写为可合并的共享层单成员摘要。其余成员走原私有阶梯。16K 边界只用于统计。两级私有阶梯每簇各 356 行，不借用。组内共享层 8,544 行。P1024 的预算与 `per_token` 规则固定，实际入池成员可能随合并变化，副本不计入摘要重建。

在 ModelArts 仓库根目录启动一次。保留 Phase 3 合并目录及原 checkpoint、tokenizer 和 Pair 2 原文，Phase 3.5 的 J 结果目录，以及 Phase 3.6a 的两份 CSV。输出目录应在三个输入目录之外且尚不存在。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase36b.py run --gpus 4 \
  --reference out/gate_23plus1_32k_8gpu \
  --j out/gate_j_32k_pair2_4gpu \
  --replay out/gate_bplus_32k_phase36a \
  --out out/gate_bplus_32k_pair2_4gpu
```

**中断后重跑。** 如果导入模块时在 `_compile_bytecode` 报 `EOFError: marshal data too short`，保留失败目录和三份输入，更新代码后沿用上面的 `bash diag.sh` 命令，把 `--out` 换成新目录（例如 `out/gate_bplus_32k_pair2_4gpu_retry1`）。启动器为 Phase 3.6b 和 3.7 的主进程和四个子进程指定空的临时字节码目录并禁写 `.pyc`，无需删除共享缓存。单独使用 `python -B` 仍会读取已有缓存。该实验从首批重跑，不会接续不完整的影子阶梯。

1. 启动四卡前，核对原文和 prompt 哈希、B/G 指纹，从 Phase 3.5 的 `split.jsonl` 重建并核对 `phase35_paired.csv`。用两对 B 的分配复算 Phase 3.6a 的 4,800 条逐组和 720 条汇总记录。G 和 J 直接读取历史记录。
2. 运行及汇总时，核对 B 的 36 层分配哈希、五层 B 指纹、B+ 的路由状态及缓存字节。逐条核对 Pair 2 的 2,400 条回放记录，包括直写量、私有和共享占用、Beta 输出及共享合并。检查成员唯一归属、质量、位置和最早成员集合。组内共享合并只要包含任一直写成员即计一次，重复合并会再次计数。
3. 查看 `phase36b_report.txt`，逐方向比较 B+−B 和 B+−J。五层总 NMSE 差 ×10⁶ 为负表示 B+ 更优。按未舍入值判定 d=6 的 B+−B。换文 W（AB、BA 均值）总 K/V 均小于零，且混合 M（换文与续写等权）总 K/V 均不大于零才记为 PASS。另查 AA、AB 的 V 是否仍回退。输入或回放不一致会报错。报告衡量固定 B 输入下的重建，长文理解效果须另行验证。

`bplus.jsonl` 记录逐组详情。`phase36b_paired.csv` 按层和五层等权汇总，`phase36b_contrasts.csv` 给出换文、续写与混合对照，`BP` 表示 B+，CSV 中 NMSE 未缩放。`early` 比较同一批直写成员在 B 与 B+ 中的误差，除以各层全体成员的 K 或 V 能量后再等权平均，可与其余成员贡献相加。`BP_merged_k_sse` 和 `BP_merged_v_sse` 只统计已进入多成员摘要的直写成员。单成员行仍有 INT8 量化误差。仅用新目录即可离线重建报告。

```bash
python logkv_phase36b.py report out/gate_bplus_32k_pair2_4gpu
```

**Pair 2 实测通过。** 下表为 d=6 的五层等权总 NMSE 差 ×10⁶（K/V），负值表示左侧方案误差更低。混合列取换文与续写的等权平均，按未舍入数值计算。

| 对照 | 换文 AB、BA | 续写 AA、BB | 混合 |
| --- | ---: | ---: | ---: |
| J−B | −359.8/−101.0 | −251.6/+121.2 | −305.7/+10.1 |
| **B+−B** | **−598.7/−2658.1** | **−578.8/−2592.0** | **−588.7/−2625.0** |
| B+−J | −239.0/−2557.1 | −327.1/−2713.2 | −283.0/−2635.1 |

- **收益集中在直写成员。** 每条序列有 5 层 × 8 组 × 356 个直写成员。四条序列合计，这批成员仍独占一行的比例从 B 的 15.4% 升至 B+ 的 95.0%。按简报等权估算，B+−B 的混合总 NMSE 差（×10⁶）中，直写成员贡献 −594.8/−2638.4，其余成员贡献 +6.1/+13.4。计入共享合并后，直写成员的收益仍足以覆盖其余成员的损失。单成员行仍有 INT8 量化误差，且可以继续合并。
- **改善早于换文。** f=7 时 A、B 两个前缀的 K/V 误差已下降。到 d=6，换文前缀的 B+−B 仍为 −1127.9/−4939.7，后缀两项按报告精度均为零。四条序列的总 K/V 均下降，原先 J 在 AA、AB 上的 V 回退也消失了。结果支持减少早期压缩损失，尚无证据表明新内容的语义匹配改善。
- **归因范围。** B+−B 保持 B 分配，J−G 保持 G 分配，各自检验存储策略。B+−J 同时改变开簇时机和写入路径，不能用它单独估计延迟开簇的代价。

#### Phase 3.7 Pair 1 B+ 跨文档复核

**Pair 1 实测通过。** B 的 36 层分配哈希与 Phase 3 一致，B+ 逐组匹配 Phase 3.6a 回放，各方案缓存字节相等。两对分别通过原判据，八条序列的总 K/V 误差均下降。下表为 d=6 的 B+−B 总 NMSE 差 ×10⁶（K/V），五层等权，负值表示改善。

| 文档对 | 换文 AB、BA | 续写 AA、BB | 等权混合 | 早期成员仍独占一行的比例 B → B+ |
| --- | ---: | ---: | ---: | ---: |
| Pair 1 | −554.6/−2363.1 | −553.3/−2321.5 | −553.9/−2342.3 | 15.0% → 92.3% |
| Pair 2 | −598.7/−2658.1 | −578.8/−2592.0 | −588.7/−2625.0 | 15.4% → 95.0% |

- **共享合并保留了多少收益。** Pair 1 的 BB、BA 有 1,198、1,157 次共享合并涉及直写成员，末批仍有 84.4%、85.0% 的直写成员独占一行。按四条序列的简报等权估算，直写成员对混合总 NMSE 差（×10⁶）的贡献约为 −556.0/−2349.1，其余成员为 +2.1/+6.8，额外代价很小。
- **换文与续写的收益接近。** Pair 1 换文前缀的 K/V 差为 −1042.0/−4363.2，后缀为 +1.1/+3.8。Pair 2 的换文后缀差按报告精度为零。两对都支持提前减少前缀压缩损失，尚未观察到换文后新内容的重建改善。
- **J 仍有局部优势。** Pair 1 的换文 B+−J 为 +101.4/−719.4，AB、BA 的 K 均由 J 占优。Pair 2 则为 −239.0/−2557.1。B+ 的混合 K/V 在两对上均优于 J，但两者还改变了不同成员的存储路径，无法单独归因于开簇时机。

[Phase 3.7](logkv_phase37.py) 在换文冲击更强的 Pair 1 复用 [Phase 3.6b](#phase-36b-pair-2-b-真实影子阶梯) 的全部参数和判据。生产 B 仍首批开满 24 簇，B+ 只改变独立影子阶梯的写入位置。每层每组固定首批最忙中心（并列取最小编号），跨批累计最早 356 个成员直写共享层。私有阶梯等宽且不可借用，缓存字节、P1024 和 `per_token` 规则不变。

从 ModelArts 仓库根目录启动一次。保留 Phase 3 的完整合并日志、原 checkpoint、tokenizer、Pair 1 原文，Phase 3.4b 的 J 目录和 Phase 3.6a 的两份 CSV。`--out` 须为三个输入目录之外的新目录。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash diag.sh logkv_phase37.py run --gpus 4 \
  --reference out/gate_23plus1_32k_8gpu \
  --j out/gate_j_32k_pair1_4gpu \
  --replay out/gate_bplus_32k_phase36a \
  --out out/gate_bplus_32k_pair1_4gpu
```

- 启动前核对 Pair 1 输入、标定表、B/G 指纹及 J 目录内的 H 校验值。用已有记录重建含 H 的 `phase34b_paired.csv`，按列名逐项核对，兼容旧版 `G_changed` 列的位置。用两对文档的 B 分配计数重算 Phase 3.6a 的 4,800 条逐组和 720 条汇总记录。无需重跑 G、H、J。
- AA、AB、BB、BA 每卡各做一次 32K 前向，只有 B 参与注意力。按 36 层、15 批核对 B 分配哈希，在 L0/8/16/24/32 验证 B 指纹、B+ 分配、字节和全部 2,400 条逐组回放。末批相对 B 的摘要净增行数实测依次为 7,107、7,007、5,979、6,052。
- 查看 `phase37_report.txt`。仅用 Pair 1 的 d=6、五层等权、未舍入 B+−B 总 NMSE 差判定。换文 K/V 均小于零且换文与续写等权后的 K/V 均不大于零才通过。B+−J 作为次要对照。结合 `early / rest`、单成员留存率和共享合并次数判断收益来源。逐层及逐方向记录见 `phase37_paired.csv` 和 `phase37_contrasts.csv`。

完成采集后可仅用输出目录离线重建报告。

```bash
python logkv_phase37.py report out/gate_bplus_32k_pair1_4gpu
```

#### 通用 Stage 1 分析

[`analyze_boundary_gate.py`](analyze_boundary_gate.py) 读取 [Stage 1 记录](litgpt/log_kv_routing_diag.py)和一份文档边界元数据，
判断簇位已满时文档边界是否产生可测的路由压力。该入口会汇总不同序列，交叉实验应使用上面的专用报告。
只用记录和边界文件，不导入 `litgpt` 或 torch，同一分析可复用于不同路由策略和序列长度。[回归测试](tests/test_boundary_gate.py)用合成记录覆盖分类、两个基准和拒绝条件。

```bash
python analyze_boundary_gate.py --diag <routing diag 目录> --boundaries <boundaries.json> --out <输出目录>
```

边界文件由构造 prompt 的一方在分词和截断之后写出，`boundaries` 为各新文档首 token 的位置，严格递增：

```json
{"flush_tokens": 2048,
 "sequences": [{"seq": 0, "label": "contiguous", "boundaries": [8192, 16384, 24576]}]}
```

按各 flush 自身的位置区间分类：`cold`（`active_before == 0`，全部 orphan，排除）、`pre`（首个文档）、
`mixed`（边界落在区间内部，一批 FPS 同时看到两个文档）、`post<d>`（整批位于边界之后，`d` 为相距的 flush 数）、
`within`（`d >= horizon`，文档内稳态）。各层各组距离尺度相差数量级，只有同一 lane 内的比值可以汇总，
因此每条 lane 对两个基准配对：`pre` 取该 lane 首个文档的中位数，不被任何边界污染，判定以它为准；
`local` 取边界前若干个稳态 flush，更贴近局部，但文档只有几个 flush 时持续性漂移会渗入并抵消掉要测的效应，可能低估持续效应。
`s_winner` 分位数（p10/25/50/75/90）按该 lane 的 `r2 = λ_attach × s_h` 归一化，即直连半径；符号检验只看方向，需与 `delta_p50` 一并读。同一输入的层和组高度相关，p 值只能描述方向一致性。
报告开头注明记录自带的播种半径 `seed_r2` 相对直连半径的倍数（分冷启动与后续）和 `historical` 标志，用来认定这批记录属于哪一组。
缺少这两个字段的旧记录照常分析，只按 `(K_max, seed_stop)` 认定。

**限制**　最近邻字段每 `LOGKV_ROUTING_DIAG_NN_STRIDE` 个 flush 写一次（默认 4），文档只有几个 flush 时该步长
可能整体错开基准窗口，`nn_p50_n` 无法配对，门控采集时把步长设为 1。32K、2048 recent 和 2048 的 flush 粒度共归档
15 批，四篇 8K 文档分别为 4/4/4/3 批。`--require-saturated` 在存在未满簇位的 warm flush 时直接失败。

### 暂停方向与重启条件

- **开簇与分配。** 暂停更换 FPS 种子、调整冷启动与后续播种阈值、按边界或按层组留位、扩到 K36，以及按负载重新分配孤立 token。J 的临时占用与迁移方案也不再推进。
- **簇合并与回收。** 保留同簇内的摘要合并，不合并两个已有语义簇来腾出编号。跨长位置间隔合并的 RoPE 损失尚未实测。若未来复用簇编号，须隔离私有阶梯、INT8 尺度和[共享顶层](litgpt/log_kv_shared.py)的 `tier_cluster`，保持历史成员唯一归属、质量和位置统计，并确保可重放及 O(log N) 的推理 KV 预算。
- **重启条件。** 只有在配对长评中反复出现长文理解失败，且能定位到满簇后新内容覆盖不足或换文路由失效时，才重启开簇研究。孤立比例升高、摘要行数增加或重建误差下降都不足以单独触发新实验。

## 运行入口

### 32K 训练及已有 checkpoint 的复评

1.7B Gamma cue 的训练入口是 `exp/qwen1.7b-32k/arc_gamma_cue_k12_b128_2k.yaml`，算法开关集中在其父配置
`arc_semantic_fast.yaml`。同目录不带 cue 的 `arc_gamma_k12_*` 是梯子修正的对照（B=256、精确池 1024、
`level_slack: 0` 等）；`arc_gamma_cue_k12_b128_p1024*_2k` 在同字节下把 cue 与 P=1024（及 `level_slack: 0`）组合；
`eval_gamma_cue.yaml` 只在评测时给已训练的 checkpoint 打开 cue。精确池的字面量选择（随机数字串、编码的
首次出现）默认关闭：`eval_gamma_literal*.yaml` 只在评测时打开，`arc_gamma_cue_literal_k12_b128_2k.yaml` 在 cue 之上训练。
cue 保护（开头须以换行结束、出现超过 16 次的 cue 词不计）默认关闭，`eval_gamma_cue_guard*.yaml` 只在评测时打开。
查询感知 cue（生成请求 prompt 末尾的问题也作为 cue，字面量降到 cue 之下一档）默认关闭，`eval_gamma_query*.yaml` 只在评测时打开。
学习到的保留打分头（niahLogKV：每层一个小打分头按片段 K/V 估计不可压缩度，不看开头与问题）默认关闭，
`bash retention.sh <eval_niah_*.yaml>` 训练（同 `majob.sh` 的训练环境），`eval_niah_*.yaml` 只评测、`arc_niah_*.yaml` 训练，见 [niahLogKV](docs/niah-logkv.md)。cue 在多针与改写提示下的适用边界评测见
[Gamma 文档](docs/gamma-logkv.md)（RULER 多针任务与 `eval_tasks/niah_cue`；两个启动脚本的 NIAH 阶段默认跑全部
20 个捞针任务，含 niahLogKV 的 3 个 words 针）。以下命令只训练。

```bash
BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none \
  bash majob.sh exp/qwen1.7b-32k/arc_gamma_cue_k12_b128_2k.yaml
```

全程 dense CPT 对照使用 `exp/qwen1.7b-32k/cpt_dense.yaml`：从 Qwen3-1.7B-Base
初始化，沿用 Gamma cue 的 32K 数据与训练超参，独立保存为 `qwen1.7b-32k-cpt-dense`。
`log_kv_dense_mode: true` 在训练中使用完整因果 attention，后续评测使用完整 KV；
保留 Block activation checkpoint 与分块 LM-head loss，不启用压缩缓存或路由重放。
该 dense 对照的推理 KV 为 O(N)，不属于 O(log N) 压缩路线。

```bash
BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none \
  bash majob.sh exp/qwen1.7b-32k/cpt_dense.yaml
```

`majob.sh` 与 `eval.sh` 自动检测当前进程可见的 CUDA GPU 数量，支持 1、2、4、8 卡，
遵守 `CUDA_VISIBLE_DEVICES`；ModelArts 的 `MA_NUM_GPUS` 作为分配上限。
可用 `GPUS_PER_NODE=2` 限制进程数，指定数量不得超过可见卡数或分配上限。
启动时打印检测结果，YAML 中的 `num_devices: 8` 不会覆盖 torchrun 的实际卡数。
1.7B 配置每卡 micro batch 为 1、全局 batch 为 32，单机 1/2/4/8 卡分别累积 32/16/8/4 次；
多机按全部进程数计算。无法整除时在加载模型前报错，不静默改变全局 batch。

8B 的 32K CPT 配置 `exp/qwen8b-32k/arc_gamma_k12_b128_p1024_2k.yaml` 完整声明训练与 LogKV 参数，
8B 的训练与评测配置只在 `exp/qwen8b-32k/` 内继承。该 32K 配置的全局 batch 为 128、每卡 micro batch 为 1，
64 个训练进程时累积 2 次，单机 1/2/4/8 卡分别累积 128/64/32/16 次。
训练目标为 2000 个优化器步（`max_steps: 2000`），中断后从本实验 checkpoint 自动续训。

8B 启用 `fsdp_low_memory: true`：使用 `FULL_SHARD`，前向后重新分片参数，并在每个 micro-batch
反向后同步和分片梯度，避免梯度累积期间常驻完整参数与梯度。同时关闭 AdamW 的 `foreach`
批量更新，避免 `optimizer.step()` 为整组参数的二阶矩同时分配开平方结果；恢复旧 checkpoint
后也强制应用此设置。代价是更多通信与优化器 kernel 启动，浮点运算顺序也会变化。
仅多卡 FSDP 能获得分片收益；该开关不减少缓存与回放记录。
未设置时保留原 `SHARD_GRAD_OP` 与延迟梯度同步行为。

只跑主评测时使用 `MAIN_ONLY=1 bash eval.sh <yaml>`，见 [F、P3、D11、D18、B+ 命令](#alpha-只跑-main-主评测)。

`NIAH_ONLY=1` 跳过主评测，开启逐档长文本时还会跑 RULER。在 `majob.sh` 中，这个选项仍会执行尚未完成的训练。
只跑主线 NIAH 时同时设 `EVAL_LENGTHS=none`。要只训练，用上面的三个 `none` 分别关闭主评测、NIAH 和逐档评测。

全量评测（32K 主线，再 32K / 64K / 128K / 256K / 512K / 1M 逐档评测，主线测过的不重测；任务清单与数据见
[NIAH 文档](docs/niah-logkv.md)的“全量评测”）：

```bash
bash eval.sh exp/qwen1.7b-32k/eval_full_word_first.yaml
```

下表是 8B **32K CPT checkpoint** 的五项全量评测对照。它们都继承
[32K 训练配置](exp/qwen8b-32k/arc_gamma_k12_b128_p1024_2k.yaml) 的 `save_path`。256K Ulysses 权重使用上面的 Ulysses 评测入口。
`eval.sh` 将 checkpoint 目录传给 `eval.py`，加载器优先读取目录自身的 `lit_model.pth`。
仅当目录自身没有权重时，才选择其中最大的 `step_*` 保存点。启动日志会打印实际使用的权重路径。
在 ModelArts 作业中，若挂载位置与 YAML 默认值不同，可将 `EVAL_CHECKPOINT_DIR` 保存为实际的 CPT 目录
（含 `lit_model.pth` 或 `step_*/lit_model.pth`），将 `EVAL_TOKENIZER_DIR` 保存为含
`tokenizer.json` 或 `tokenizer.model` 的目录。这两个环境变量由 `eval.sh` 读取，五个 8B 对照应使用相同的值；
加载器会记录最终权重和 tokenizer 的路径。启动器从原位置读取 tokenizer，无需复制模型目录中的 JSON。
若挂载把 `lit_model.pth` 的软链接变成保存目标路径的小文本文件，加载器会只读解析其中的绝对或相对路径
（包括末尾 NUL），沿引用链读取真实权重，不创建软链接、不移动文件。`Checkpoint weights:` 是选择的逻辑路径，
`Checkpoint reference:` 记录引用跳转，`Checkpoint binary:` 打印实际二进制文件及大小。
目标缺失、引用循环、空文件或 Git LFS 占位会明确报错；需恢复同一 checkpoint 的真实文件，不自动改用旧 step。

| YAML 文件 | 评测方式 | 结果子目录 |
|---|---|---|
| `eval_full_cpt_dense.yaml` | CPT 权重，完整 KV 对照 | `evaluate/full_cpt_dense/` |
| `eval_full_baseline.yaml` | CPT 权重，K/V 分数准入 | `evaluate/full_baseline/` |
| `eval_full_word_first.yaml` | CPT 权重，惊异度准入 | `evaluate/full_word_first/` |
| `eval_full_query.yaml` | CPT 权重，问题 cue 与 cue 保护 | `evaluate/full_query/` |
| `eval_full_word_first_query.yaml` | CPT 权重，惊异度准入加问题 cue | `evaluate/full_word_first_query/` |

在仓库根目录分别执行：

```bash
bash eval.sh exp/qwen8b-32k/eval_full_cpt_dense.yaml
bash eval.sh exp/qwen8b-32k/eval_full_baseline.yaml
bash eval.sh exp/qwen8b-32k/eval_full_word_first.yaml
bash eval.sh exp/qwen8b-32k/eval_full_query.yaml
bash eval.sh exp/qwen8b-32k/eval_full_word_first_query.yaml
```

每份 YAML 先跑 32K 主线的常识推理、综合、LongBench v1 / LongBench-E、逐轮问与困惑度曲线，以及 1K–32K 捞针；
再逐档跑 32K–1M 的 RULER、BABILong、LongBench v2、逐轮问、总 PPL 和 Books PPL。InfiniteBench 跑 32K–256K 四档。
主线不限条数，逐档默认每个任务 100 条。可用 `LIMIT=2` 先试跑。默认计划下总 PPL、Books PPL 和 InfiniteBench
缺数据时会告警并跳过。通过 `EVAL_SUITES` 显式指定这些任务时，数据缺失会报错。
`eval_full_dense.yaml` 是原始 Qwen3-8B-Base 的独立对照，训练后权重的完整 KV 评测使用上表的 `eval_full_cpt_dense.yaml`。

1.7B 与 8B 的全量评测默认包含 32K–1M 的 LongBench v2。缓存缺失、缺子集或文件损坏会明确报错。
先用相同 `HF_HOME` 准备数据，再补测已有配置的 LongBench v2（不重跑其它指标）。下载脚本还会把 20 个子集、
503 道题复制为 `<HF_HOME>/longbench2` 下的普通 parquet 文件，逐文件校验 SHA256 和行数；已有数据完整时只需复制。
1.7B 和 8B 的评测只读取这份副本，目录缺失或为空也不回退到 hub 快照。三个启动脚本统一导出并打印
`LONGBENCH2_DIR`（默认 `<HF_HOME>/longbench2`），也可用它指定另一份共享副本目录，
下载和评测时须一致。多节点作业须确保每个节点都能读到该目录；失败信息会标明节点、文件大小、链接状态和文件首尾字节。
训练文件系统不支持软链接，缓存修复也直接复制完整 blob，不尝试创建软链接；下载源里末尾带 NUL 的链接文本会先去掉终止符。
LongBench v2 通过 PyArrow 只读加载 parquet，并在内存中构造 Dataset；不生成共享目录中的 Arrow builder 缓存，
避免 `datasets` 将 `.incomplete` 目录重命名时触发 `Operation not permitted`。已有完整副本无需重新下载。

```bash
bash diag.sh unused/fetch_long_eval_data.py --longbench2 --no-babilong --no-ruler-qa
EVAL_MAIN=0 EVAL_SUITES=longbench2 bash eval.sh exp/qwen1.7b-32k/eval_full_word_first.yaml
EVAL_MAIN=0 EVAL_SUITES=longbench2 bash eval.sh exp/qwen8b-32k/eval_full_word_first.yaml
```

训练完成后只跑主线的 20 个捞针任务：

```bash
NIAH_ONLY=1 EVAL_LENGTHS=none bash eval.sh exp/qwen1.7b-32k/arc_gamma_cue_k12_b128_2k.yaml
```

仅评测 32K 的 single2/3 时，在第三个位置参数指定 NIAH 任务，`DIAG_ARGS` 提供请求长度和任务 tokenizer：

```bash
EVAL_LENGTHS=none DIAG_ARGS='--metadata {"pretrained":"/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-1.7B-Base/","max_seq_lengths":[32768]}' \
  bash eval.sh exp/qwen1.7b-32k/arc_gamma_cue_k12_b128_2k.yaml none niah_single_2,niah_single_3
```

评测默认只由全局 rank 0 输出阶段信息与低频进度（每 30s，另含起止），进度标明是本 rank 的分片；
全部 rank 汇总完成后再报告总条数，最终指标和结果文件不变。关闭 lm-eval 内部进度条及 INFO 日志，
截断警告保留每 rank 首次详情和本轮次数汇总，其它异常诊断保留。排查多卡问题时恢复详细输出：

```bash
LOGKV_EVAL_VERBOSE=1 bash eval.sh exp/qwen1.7b-32k/arc_gamma_cue_k12_b128_2k.yaml
```

该环境变量也适用于 `majob.sh` 的评测阶段和直接运行 `eval.py`。
多卡评测各 rank 汇合时仍每 `LOGKV_EVAL_SYNC_HEARTBEAT_S`（默认 300s）打印缺席 rank，
保留每个等待进程的低频心跳，避免 ModelArts 将等待误判为卡死。
超过 `LOGKV_EVAL_SYNC_TIMEOUT_S`（默认 7200s）报错；长上下文生成负载差距更大时调高后者。

### 单独补跑 512K 和 1M

以下两个 32K CPT 复评入口分别读取各自模型的 checkpoint。只指定这两档时，启动器默认选择 RULER、BABILong、
Books PPL 和 LongBench v2。下方命令显式加入总 PPL 和逐轮问。完整数据准备见 [512K / 1M 评测](docs/eval-512k-1m.md)。

```bash
EVAL_LENGTHS=512k,1m EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2 bash eval.sh exp/qwen1.7b-32k/eval_full_word_first_query.yaml
EVAL_LENGTHS=512k,1m EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2 bash eval.sh exp/qwen8b-32k/eval_full_word_first_query.yaml
```

### 多针 NIAH（RULER）

lm-eval 自带的 RULER 多针任务可直接作为任务名传入：`niah_multikey_1/2/3`（多个 key 只问其一，
2/3 的草堆全是干扰针）、`niah_multivalue`（同一 key 4 个值）、`niah_multiquery`（4 个 key 全问）。
`eval_tasks/niah_multi/` 补充针数可变的版本，`eval.py` 自动注册：

| 任务 | 针 | 生成预留 `max_gen_toks`（N=2/8/16/32） |
|---|---|---|
| `niah_multivalue_n{2,8,16,32}` | 同一 key 的 N 个值 | 128 / 128 / 256 / 512 |
| `niah_multiquery_n{2,8,16,32}` | N 个 key 全部提问 | 128 / 192 / 384 / 768 |

N=1、N=4 即 `niah_single_2` 与内置 `niah_multivalue`/`niah_multiquery`（同一生成器与 essay 草堆），
分数口径见 [NIAH 任务分数](docs/evaluation-metrics.md#niah-任务分数)。样本按生成预留缩短 prompt，避免 eval.py 为留出
生成空间而左截断；放不下全部针、问题和预留的长度会跳过并告警。metadata 的 `niah_num_samples`
（默认 500）设每个长度的样本数；`--limit` 只取最前面的样本，多长度时只会落在第一个长度。
RULER 以 500 词为步长添加草堆：针数较多时 1K–2K 的草堆很少甚至为空，多针结果宜从 4K 起看。

```bash
EVAL_LENGTHS=none DIAG_ARGS='--metadata {"pretrained":"/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-1.7B-Base/","max_seq_lengths":[32768],"niah_num_samples":100}' \
  bash eval.sh exp/qwen1.7b-32k/arc_attach_alpha_beta_k12_b128_2k.yaml \
  niah_multivalue_n2,niah_multivalue,niah_multivalue_n8,niah_multivalue_n16,niah_multivalue_n32 none
```

默认任务的逐档入口会设置模型窗口和 YaRN。用位置参数手动运行超出 checkpoint 窗口的任务时，需通过
`config_overrides` 设置模型窗口和 RoPE，给生成留出空间。512K/1M 的 RULER 扩展协议在 essay 背景不足时先重复背景，
再插针及核对分词长度，样本长度低于目标 4,096 token 以上时报错。不同协议的结果按实际输入长度和协议字段对齐。
[512K / 1M 任务口径](docs/eval-512k-1m.md#任务口径)

## 评测输出与性能口径

`eval.sh` 自动报告常驻 KV 字节压缩率和推理时延；训练自动写入
`save_path/training_metrics.jsonl`。输出文件、计算公式、计时边界以及新旧指标差异统一见
[评测指标与性能口径](docs/evaluation-metrics.md)。

压缩率按实际常驻 KV 字节计算，与同模型、同窗口和同激活精度的 Full KV 对齐。CUDA 峰值另报，包含权重和运行时临时张量。
`decode_ms_per_token` 只计首 token 之后的 decode。按请求汇总的吞吐是总 token 数除以请求耗时之和，集群吞吐需用
整次评测的墙钟耗时另测。历史有效槽位和旧计时字段的解释见 [新旧结果的区别](docs/evaluation-metrics.md#新旧结果的区别)。

更早实验的 YAML 显式写出训练时的开关，复评不受新默认值影响：纯 attach / unified 基线为
`arc_semantic_attach_route_*`、`arc_semantic_unified_route_*`；unified + Alpha 为 `arc_alpha_*`；
unified + Alpha + Beta 为 `arc_beta_cpt100.yaml`；attach + Alpha + Beta（Gamma 之前）为
`arc_attach_alpha_beta_*`；只带 Gamma 梯子修正、不带 cue 的为 `arc_gamma_k12_*`。在训练环境、仓库根目录运行，并核对配置中的
模型和输出路径。CPT 从 Base 初始化；若实验输出目录已有 checkpoint，`auto_resume` 会恢复它。

## 性能开关与无 GPU 检查

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `LOGKV_ROUTE_OVERLAP` | `0` | attach 路由决策在 CUDA 侧流上与注意力重叠；开启前先在目标 GPU 运行 `python unused/check_route_overlap.py`，须逐位一致 |
| `LOGKV_ROUTE_CUDA_GRAPH` | `1` | unified 路由从第 2 轮起整轮 CUDA graph 重放；`0` 逐核启动 |
| `LOGKV_ROUTE_TILE_MB` | `1024` | unified 路由每 tile 距离矩阵目标大小；显存紧张设 `256` |

无 GPU 时可用 Triton 解释器在 CPU 上运行融合路径（路由归约、融合距离、attach 核、Alpha
分区与片段打分、join 暂存与清空等），与 Torch 参考比较（片段打分按舍入容差，其余逐位）：

```bash
TRITON_INTERPRET=1 LOGKV_TRITON_CPU=1 python -m pytest -q tests/test_alpha_log_kv.py
python -m pytest -q tests/test_log_kv_triton_interpret.py
```

解释器把 fp32→bf16 转换截断而非就近舍入（CUDA 与 Torch 为就近舍入），因此 bf16 的 op-log 回放
用例在解释器下标为预期失败。解释器不覆盖 CUDA graph、流与性能；GPU 上用 `unused/benchmark_log_kv_unified.py --route attach`
测量路由耗时。

LitGPT 通用用法见 [教程索引](tutorials/README.md)；通用 CLI 不自动启用本项目压缩路线。运行产生的 profile 和评测文件是实验产物，
其时间、形状和代码版本须一起解读；它们不定义当前算法。
