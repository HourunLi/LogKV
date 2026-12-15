# SemanticLogKV（attach + Alpha + Beta + Gamma）

基于 LitGPT 的流式 KV 压缩：flush 时把新 token 用 attach 路由分给冻结中心的旧簇，
远离所有旧簇的 orphan 开新簇；每个簇维护有界层级缓存。Alpha 在同一缓存预算内保留可替换的
短片段精确槽，尝试减少孤立事实被均值压缩的损失；Beta 在 Alpha 上增加旧簇新颖度评分，
以及簇内局部四进二的自适应切分，不增加持久 KV 预算。Gamma 修正 Alpha 延迟归档对旧内容的
重复压缩（只重排第 0 层），让饱和顶层合并最轻的相邻对，并在精确池选片段时给重复开头指令里
稀有 token 的片段加分（cue）。目标是固定簇数与窗口大小下 O(log N) 的推理 KV 存储。

本分支的 [8B Ulysses CPT 与评测](#ulysses-256k-cpt-与评测) 使用 attach 路由、Beta 自适应合并、
post-RoPE K 和组内共享顶层。K12 正式 CPT 使用零池。K24 精确池配方在训练和评测中都按首次合并失真保留副本。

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
| [Beta 算法与运行入口](docs/beta-logkv.md) | 新颖度评分、低失真切分、回放约束、训练与评测 |
| [Gamma 梯子修正与 cue](docs/gamma-logkv.md) | 延迟归档只重排第 0 层、顶层最轻对合并、同字节余量层、精确池的开头提示词与字面量选择、针的去向诊断 |
| [niahLogKV 学习保留打分](docs/niah-logkv.md) | 不看开头与问题的精确池打分头、合成检索数据、`train_retention.py`、惊异度准入与诊断、评测与 CPT 配置 |
| [分簇](#分簇) | [距离诊断](#距离标定与路由诊断)、[标定实验](#离线标定与配对实验)、冷启动、动态开簇与压缩感知路由 |
| [统一路由实现](docs/semantic-unified-routing.md) | 可选 unified 路由的 Ward/半径公式、增量更新和数值约束 |
| [位置与注意力](docs/position.md) | pre-RoPE 内容、mid/multi 锚点、质量偏置 |
| [全程 SWA 对照](docs/swa-niah-comparison.md) | 同权重、同持久缓存字节预算的比较口径 |
| [评测指标与性能口径](docs/evaluation-metrics.md) | 常驻 KV 字节、显存峰值、训练吞吐和 prefill/decode 时延 |
| [Baseline 选型记录](docs/baselines.md) | 论文目标、候选分类、公开实现、优先级与公平比较 |
| [Ulysses 实现设计](docs/ulysses-implementation-plan.md) | 序列切分、KV head 交换、缓存重放和评测请求分配 |

## Ulysses 256K CPT 与评测

不同 Ulysses 组处理独立样本，训练继续使用 FSDP `FULL_SHARD`。

### 当前进度

截至 2026-12-10，根据 ModelArts 记录和本轮确认整理各组作业的最新已知状态。

| 作业类型 | 作业 | 最近确认状态 | 启动命令 |
| --- | --- | --- | --- |
| 正式训练 | 64 卡 K24 `P=1024 per_token` 256K CPT，2,000 步后自动接长评 | 12-08 最后确认在跑，待回收 checkpoint 与评测结果 | [K24 `majob.sh`](#精确池运行命令) |
| 冻结权重评测 | 五组副本池长评，K12 路由三组、K24 路由两组，64K–1M | 12-08 已启动，待回收结果 | [五组 `eval.sh`](#精确池运行命令) |
| 冻结权重评测 | K12 checkpoint + K12 路由，`P=1024 copy_pool/span` | 已启动，待回收结果 | [K12 span 命令](#副本池-span-长评) |
| 冻结权重评测 | K12 checkpoint + K24 路由，`P=1024 copy_pool/span` | 已启动，待回收结果 | [K24 span 命令](#副本池-span-长评) |
| 冻结权重评测 | Alpha `cache` 与 Hybrid，K12 checkpoint + K24 路由，`P=1024`，32K–1M | 命令已就绪，本轮计划配对运行 | [K24 Alpha 配对命令](#alpha-hybrid-长评) |
| 性能验证 | K24 8 卡空共享顶层 A/B | 待跑，评测部分等正式 checkpoint | [8 卡 A/B 命令](#跳过空共享顶层与-8-卡-ab) |

64 卡 K12 零池 CPT 和 16 卡 K24 训评 smoke 已完成。K12 的最终权重用于表中各组冻结权重评测。
K12 8 卡空共享顶层 A/B 和 [K24 共享题干 A/B](#共享题干评分与-8-卡-ab) 留作后续性能验证。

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

在 ModelArts 单机 8 卡作业的仓库根目录运行所需的一行。先做 K24，等 K24 正式 checkpoint 写完再跑评测 A/B。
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

**五组长评于 12-08 确认已开始。** 每条命令对应一个独立 ModelArts 作业，复用同一个 K12 CPT 最终 checkpoint，跑 64K、128K、256K、512K、1M
各档支持的全部长文本任务。五组均为一卡一条，实际输入超过 32K tokens 时自动分块。两组迁移评测在推理时使用 K24 路由。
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

Seed-stop 长评使用同一个 K12 checkpoint 和 K24 路由，可选 `P=1024` 或 `P=2048`，两组均使用 `per_token`。
显式设置的 `EVAL_CHECKPOINT_DIR` 优先。否则先在训练作业的 `/home/ma-user/work/bucket-pangu-green/` 挂载查找权重，
再查 Notebook 的 `/data/` 挂载。两组结果分别写入选中 checkpoint 下的 `evaluate/` 子目录。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_seed_stop.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_seed_stop.yaml
```

K24 精确池训评另用以下入口。16 卡 smoke 已结束，配置为训练 1 步并评每任务 1 条。64 卡正式作业最后确认在跑，配置为训练 2,000 步后接续长评。正式 checkpoint 写入 `qwen8b-256k-ulysses-k24-gb8-2k-copy-pool`，自动评测结果写入该目录的 `evaluate/ulysses_copy_pool_k24/`。

```bash
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k24_copy_pool_smoke_16gpu.yaml
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml
```

### 副本池 span 长评

两组均已启动，复用 K12 CPT 最终权重，分别使用 K12 和 K24 路由。副本池 `span` 在实际合并后，以高失真 token 为锚点组段，按每个 KV group 的 `P=1024` 槽数保留副本。以下是 K12 的 256K–1M 命令和 K24 的默认六档入口。结果分别写入 checkpoint 下的 `evaluate/ulysses_copy_pool_k12_p1024_span/` 和 `evaluate/ulysses_k12_checkpoint_k24_p1024_span/`。

```bash
EVAL_LENGTHS=256k,512k,1m EVAL_MAIN=0 \
  bash eval.sh exp/qwen8b-32k/eval_ulysses_copy_pool_k12_p1024_span.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_span.yaml
```

### Alpha Hybrid 长评

本轮使用 `qwen8b-256k-ulysses-k12-gb8-2k` 的权重和 K24 推理路由，配对评测 Alpha `cache` 与 Hybrid。两组均为 `P=1024`、`B′=364`，各跑 32K、64K、128K、256K、512K、1M，每张卡独立处理一条请求。

Alpha 在归档前按连续片段做准入。`cache` 用原生分数决定尝试顺序、换出对象和置换门槛。Hybrid 用 `predict_key` 决定尝试顺序，置换双方仍按 `cache` 分数估值。配对结果用来衡量同一个 Alpha 池中尝试顺序的影响。按任务和长度对齐结果，支持逐样本输出的任务按[检索策略诊断流程](#检索策略诊断流程)统计。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_hybrid.yaml
```

结果分别写入 checkpoint 下的 `evaluate/ulysses_k12_checkpoint_k24_p1024_alpha_cache/` 和 `evaluate/ulysses_k12_checkpoint_k24_p1024_hybrid/`。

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
2. **再追踪留存和缓存事件来解释答题变化。** 优先检查救回和回退的样本，并选答题结果一致的样本作对照。查看答案 token 在哪些层被保留、在哪次入池或淘汰时发生变化。完整答案留存层数和候选排名用于定位机制，策略效果优先根据实际生成的答案判断。需要验证某一层或某条规则时，重放相同 prompt，每次只改一个因素。

### Qwen3-1.7B Alpha 精确片段池的 `predict_key` 入池诊断

在 K12 checkpoint、32K `niah_single_2`、每层每样本 P=1024、cue 关闭的配置下，两轮配对生成均支持继续以 `cache` 为基线。Alpha 按连续 span 竞争，遇到自然边界提前切分，单个 span 最长 64 tokens。[实验配置](exp/qwen1.7b-32k/arc_gamma_k12_b128_p1024_2k.yaml) · [Alpha 片段算法](docs/alpha-logkv.md)

| 每轮 32 条，同一轮内共用 prompt | 答对数（cache → predict_key） | 答题救回 / 回退 | prefill 结束时完整答案留存（样本×层，共 896） | 新增 / 丢失 |
| --- | ---: | ---: | ---: | ---: |
| 第一批 | 8 → 4 | 0 / 4 | 187 → 126 | 52 / 113 |
| 第二批（seed 42） | 4 → 4 | 0 / 0 | 169 → 119 | 39 / 89 |

**首次排名为什么看起来更好。** 较早的独立 trace 在 `cache` 产生的候选集上按分数排序。29 条样本提供了 812 个可比的首次竞争点。估算能排进 P1024 的比例为 `predict_key` 31%、`cache` 18%、`variance` 10%。当 needle 跨多个 span 时，排名取其中得分最高的一段。这个估算跳过了实际置换，衡量的是 needle 首次竞争的排序，单独的答案数字可能落在另一段。

**实际置换如何使用分数。** `cache` 同时考虑段内 K/V 被平均后的归一化失真，以及片段平均 Key 相对于已有聚类的新颖度。`predict_key` 用本次 flush 中位置更早的候选 Key 做指数加权预测，按 Key 能量归一化平方误差，每组取段内误差最高四分之一的均值，再平均分数最高的两个 KV 组。选择器给池中已闭合片段 1.1 倍加成，保留必留片段，按有效分数尝试新候选。需要腾空间时，新片段的“有效分数 × 长度”必须严格超过拟换出整段的总分。因此，排在旧片段前面只说明单位分数较高，一个较短的新片段仍可能支付不起整段换出成本。[评分与置换](litgpt/alpha_log_kv.py) · [排序与同状态重放](unused/niah_needle_trace.py)

**第二批的 89 个留存损失。** 在 `cache` 保住完整答案而 `predict_key` 丢失的样本×层中，73 个仅发生首次未入池，16 个仅发生后续淘汰，混合为 0。73 个首次拒绝均有足够的可释放空间，全部卡在整段分数门槛。答案片段的中位排名为候选的前 41%，中位差额为 7.96 个 `predict_key` 分数单位，拟换出的已入池 token 数中位数为 33。固定每次更新开始时的候选、K/V、聚类和池状态，改用 `cache` 评分后，62/73 个样本×层在对应更新中保住所有被追踪的答案 token，11 个仍被拒绝。这是选定失败案例的当次入池结果。后续生成仍由端到端配对评估。

**Hybrid 已完成 1.7B 配对。** Hybrid 用 `predict_key` 排尝试顺序，`cache` 选待换出片段并计算双方的置换价值。在 seed 42 的同一批 32 条 prompt 上，答对数从 `cache` 的 4 条升至 6 条，救回 2 条、回退 0 条，完整答案留存从 169 降至 127 个样本×层。下一步在同一 8B K12 checkpoint 上用 K24 路由配对比较 Alpha `cache` 与 Hybrid。[长评命令](#alpha-hybrid-长评) · [英文讨论稿](docs/alpha-predict-key-discussion.md)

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

**设计目标**　在固定 KV 字节预算内，把容易一起压缩的 token 分到同一条阶梯，为后文保留可用簇位，并允许纠正早期开错的簇。每层、每条序列、每个 KV group 独立决策。第一轮固定 K24 和现有阶梯宽度分配规则，K36 需另算预算。

**实现状态**　当前 Ulysses 已有 attach、可选 `seed_stop` 和[两份长评入口](#精确池运行命令)。先诊断默认半径，再决定是否引入更复杂的分簇机制。当前尚无真实输入上的直连率和播种截断率结论。下文的标定实验、稳定初始化、低频开簇、持久簇回收和失真反馈均为计划，候选数、检查频率和性能目标待验证。

### 当前路由与问题

[旧簇直连](litgpt/log_kv_cache.py#L3088-L3124)先按 pre-RoPE K 的平方距离与位置代价之和选出胜者，再单独检查其语义距离。没有直连的 token 称为 orphan。旧中心在本轮规划时冻结，提交实际成员后更新。每个活跃簇拥有私有阶梯，同组共享顶层。[Beta 合并](litgpt/log_kv_shared.py#L114-L200)压缩摘要条目，常规 attach 不会因此释放持久簇编号。

- **原始播种**最多开 `min(空闲簇数, orphan 数)` 个簇。空 K24 输入 32 个相同 key 时会开满 24 簇，其中 23 簇只有一个成员。
- **Option A，已实现。** [`seed_stop`](litgpt/log_kv_cache.py#L5411-L5448) 保留第一个可用种子，后续最远候选到本批最近种子的平方距离大于 `R² = cluster_lambda_rel × s_h` 才开簇。两份长评配置下 `R² = 1.0`。[合成测试](tests/test_log_kv_orphans.py#L205-L235)覆盖相同 key 只开一簇、下一批不同模式再开一簇。
- **Option B，待验证。** 从第一个候选起同时检查全部历史活跃中心和本批已选中心。位置代价可能让另一个语义上很近的旧中心落选。若历史已覆盖整批，允许零开簇。

### 距离标定与路由诊断

**优先判断半径是否改变了决策。** 两份 K24 长评继承[基础配置](exp/qwen8b-32k/arc_gamma_k12_b128_p1024_2k.yaml#L39-L45)，`log_kv_semantic_s_h_path: null` 时[各层各组默认取 1](litgpt/log_kv_cache.py#L1341-L1354)。`cluster_lambda_rel=1`，所以直连与停止播种共用平方半径 1。Qwen3 的 [`k_raw` 取自 QK-Norm 之后、RoPE 之前](litgpt/model.py#L1263-L1277)。可学习的归一化权重和簇内平均都会影响实际距离。仅凭头维度 128 无法推断直连率。

先用冻结的 K12 CPT 权重、K24 路由和 `P=1024 per_token` 跑 1–2 条已有长 prompt，检查以下现象。按层、KV group 和 flush 记录，区分空缓存、仍有空位、已满三种状态。先确认诊断是否能区分不同路由行为，再扩大样本。

| 诊断 | 记录与解释 |
|---|---|
| 旧簇直连 | 记录 key 和中心的平方范数、到最近旧中心的平方距离、联合胜者的语义平方距离及其分位数。用已有活跃簇时的有效 token 作分母，报告 direct 和 orphan 比例。空缓存首批必然全是 orphan，单列统计。 |
| 首批播种 | 记录第 2–24 个有效 FPS 候选到本批最近已选种子的平方距离、实际拒绝的种子数、首批及末批活跃簇数、首次开满位置。首个种子无条件保留，排除其占位值。 |
| 位置项 | 当前代价为 `d + gap / (gap + 2048)`，`d` 为语义平方距离。记录语义前两名的距离差（至少两个活跃簇），再分别统计位置项改变初选胜者和最终归属的比例。满簇时[未直连的 token 回退到纯语义最近簇](litgpt/log_kv_route_triton.py#L881-L891)。在同一冻结状态下用相同距离算法对照 `seg_eta=0`，避免把数值平局或新种子影响算作位置效应。 |
| 实际压缩 | 对齐簇内位置间隔、pre-RoPE 距离和真实合并的 post-RoPE K/V 残差，检查距离能否预测失真。直连率只解释路由行为，质量仍由配对检索和 PPL 判断。 |

[Calibration hook](litgpt/model.py#L1300-L1301) 能读取 Q、原始 K 和旋转后的 K。实际分配还需在 [Torch 播种路径](litgpt/log_kv_cache.py#L5394-L5455)和满簇 Triton 路径采集，或用相同的冻结缓存状态离线重放。诊断可关闭，速度测试关闭额外采样和同步。

**一次首批轨迹可筛选多个半径。** 空缓存首批有 `m = min(24, 有效 token 数) ≥ 1` 个可选种子。固定输入和 FPS 顺序，记第 `j` 个候选的覆盖平方距离为 `D_j`。由于该序列单调不增，Option A 的首批开簇数为 `1 + Σ_{j=2…m} I(D_j > R²)`。后续中心和模型状态会随决策变化，完整序列需重新前向。若原始播种与 `seed_stop` 的开簇和归属轨迹相同，两组同分只能说明本次对照没有改变路由。

### 离线标定与配对实验

先在独立校准集上，按层和 KV group 统计已有簇时到最近旧中心的平方距离。以其中位数作为 `s_h` 的候选起点，检查退化分布，保证标定值为正且有限。记录 checkpoint、路由配置、输入长度与分位数，冻结标定表后在留出样本上验证。避免按每个 flush 强制固定直连比例，以保留主题切换时的分布变化。36 层 × 8 组的 FP32 表共 1,152 字节，可复用[评测加载入口](eval.py#L1397-L1405)。

直连考察单个 token 到历史中心的距离，播种考察剩余候选的最大覆盖距离。先验证共享半径，再试 `R_attach² = λ_a × s_h` 和 `R_seed² = λ_s × s_h`。加载标定表不会自动缩放位置项。归一化方案单独比较 `d / s_h + seg_eta × gap / (gap + seg_g0)`，等价于只在选胜者时把原位置项乘以 `s_h`。

| 组别 | 距离尺度 | 播种规则 | 位置项 | 主要对照 |
|---|---|---|---|---|
| A | 固定 1 | 原始 FPS | 原始 | 基线 |
| B | 固定 1 | `seed_stop` | 原始 | A/B 检查默认半径是否截断播种 |
| C | 分层分组标定 | 原始 FPS | 原始 | A/C 检查标定对直连和归属的影响 |
| D | 同 C | `seed_stop`，共享半径 | 原始 | C/D 检查标定后停止播种的作用 |
| E | 同 C | 同 D | 归一化 | D/E 检查位置项的边际影响 |
| F | 同 C | `seed_stop`，独立播种半径 | 归一化 | E/F 固定直连半径，只改播种半径 |

A–F 是实验编号，和上文的播种方案 Option A/B 分开。A–D 可沿用现有开关与标定加载入口，E/F 需要改动路由代码。若标定提高了直连率但首批仍开满 K24，优先检查 FPS 距离尾部与孤立候选，再测试跨片段支持度。

### 文档边界路由压力门控

[`analyze_boundary_gate.py`](analyze_boundary_gate.py) 读取 [Stage 1 记录](litgpt/log_kv_routing_diag.py)和一份文档边界元数据，
判断簇位已满时文档边界是否产生可测的路由压力：若没有，预留簇位也无从捕捉，可以先不跑预留相关的实验组。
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
`local` 取边界前若干个稳态 flush，更贴近局部，但文档只有几个 flush 时持续性漂移会渗入并抵消掉要测的效应，只能当下界读。
`s_winner` 分位数按该 lane 的 `r2 = λ_attach × s_h` 归一化；符号检验只看方向，需与 `delta_p50` 一并读。

**限制**　最近邻字段每 `LOGKV_ROUTING_DIAG_NN_STRIDE` 个 flush 写一次（默认 4），文档只有几个 flush 时该步长
可能整体错开基准窗口，`nn_p50_n` 无法配对，门控采集时把步长设为 1。32K、2048 的 flush 粒度共 16 个 flush，
8K 文档各 4 个，默认 `horizon=2` 时稳态只有 `d ∈ {2, 3}`。`--require-saturated` 在存在未满簇位的 warm flush 时直接失败。

### 冷启动与跨片段验证

第一层相同 token ID 的 pre-RoPE K 和 V 不随上下文变化，深层表示才包含前序层传来的上下文。等待可以增加可观察的证据，已经算出的第一层 key 保持不变。允许不同层自然形成不同的簇。**片段提供开簇证据，token 决定归属，簇内相邻条目决定如何压缩。**

1. **发现候选。** 标准 2K 分块 prefill 在第二块完成当前层注意力后，[写入 recent 并归档前 2K](litgpt/log_kv_cache.py#L6578-L6614)。在待归档的 2K 中采样少量 token 提议中心，例如 256 个。用全部待归档 token 并行分配，按支持者均值更新候选中心 1–2 轮。候选仅用于路由，实际 K/V 仍按位置以 `w=1` 写入。
2. **验证复现。** 用已计算、仍留在 recent 的后 2K 检查候选能否解释后续数据，不提前写入或计入簇质量。短块和逐 token decode 只使用已到达的数据，必要时在待归档块内分段验证。窗口溢出时照常归档，不增设等待用的 KV 缓冲。空缓存若没有合格候选，用支持最集中的模式建立一个保底簇。
3. **控制初期预算。** 以 `ceil(本批归档数 / B′)` 作为首次开簇上限的实验起点。64K、K24、`P=1024` 时按[分配器](litgpt/log_kv_int8.py#L6-L39)计算 `B′=359`，首批 `ceil(2048/359)=6`。这是均匀分配下第 0 层容纳整批所需的最少簇数，用作上限是待测假设。负载偏斜或实际开簇更少时仍会提前合并，空簇的私有槽无法自动借给其他簇。

先比较 32/64-token 固定窗口与[标点、换行和长度边界](docs/alpha-logkv.md#片段与分数)。边界在输入端生成一次，各层组复用。当前副本池配置关闭 Alpha，复用标点逻辑需解耦边界生成与精确池准入。不同片段可支持同一中心，同一片段可支持多个中心。

对候选 `c` 统计各片段的支持数 `n(s,c)`。令 `p(s,c) = n(s,c) / Σ_s n(s,c)`，有效片段数为 `1 / Σ_s p(s,c)²`。支持数相同时，优先验证跨片段复现的候选。只需按片段和候选编号计数，无需片段编码器、全量 token 两两距离或整段强制归入同一簇。

### 高频归属与低频开簇

当前[路由规划](litgpt/log_kv_cache.py#L5354-L5454)按批内最大空闲簇数决定 FPS 轮数，`seed_stop` 在候选搜索后才截断。长期预留空位可能让多次 flush 反复进入 PyTorch 播种和 `cdist` 路径。先将“有空位”和“本轮需要搜索”分开。

| 执行时机 | 计划 | 成本控制 |
|---|---|---|
| 普通 flush | 只向已有簇分配 token，未满 K24 也复用[带 alive 掩码的 Triton 算子](litgpt/log_kv_route_triton.py#L842-L915) | 保留一次归属回传，核对直连、orphan 回退和距离平局 |
| 结构检查 | 先试每 4 次 flush 检查一次，再比较根据上一轮距离或合并失真异常提前触发 | 每次只提议 2–4 个中心，可从 128–256 个 token 采样，整批验证 |
| 需要回收簇位 | 仅在预算不足且有稳定新模式时检查旧簇对 | K24 共 276 对，先查私有层容量，再比较合并代价 |

先用语义误差下降量给候选排序。对尚未覆盖的 token，令 `d_i` 为到历史中心和本轮已接受中心的最小平方距离。候选中心 `μ` 的收益为 `G = Σ_i max(0, d_i − ‖k_i − μ‖²)`。每接受一个中心就更新 `d_i`，减少重复开簇。用相同开簇数的 FPS 作对照，区分预留预算和改善中心质量的贡献。

### 持久簇合并与纠错

借用 [unified 的 Ward 代价](docs/semantic-unified-routing.md#两阶段建簇)筛选旧簇对，`M(a,b) = n_a n_b / (n_a + n_b) × ‖μ_a − μ_b‖²`。当前[共享顶层配置不允许直接打开 unified](litgpt/log_kv_cache.py#L1002-L1004)。在同一观察范围和误差尺度下，用 `G > min M(a,b)` 初筛置换机会，再检查跨片段稳定性和物理重排成本。全历史质量会让长序列后期几乎无法置换，应单独记录近期支持度，真实质量 `n_total` 始终守恒。首版每次检查时，每个层组至多置换一对，记录重复开关同一模式的次数。

1. **先回收小簇。** 只有每个私有层都满足 `count(a,l) + count(b,l) ≤ B′` 才合并。同层按时间稳定重排，直接搬移 INT8 编码和 scale，保留质量、位置和顺序。迁移[共享顶层](litgpt/log_kv_shared.py#L18-L85)的 `tier_cluster` 标签，更新中心、计数及主机镜像，再复用空出的编号。检查副本位置、质量守恒和重放一致性。这一步没有新增摘要合并，仍会改变后续路由。
2. **再评估饱和簇。** 如果长期找不到可直接容纳的簇对，再考虑同层溢出时按 Beta 进位，并计入新增重压缩失真和搬运耗时。已有摘要不可拆回原始 token。高失真簇若出现稳定子模式，先只分流后续 token，保留旧摘要。

### 压缩感知分簇

归属使用 pre-RoPE K，阶梯实际合并 [post-RoPE K](litgpt/log_kv_cache.py#L2657-L2668) 和 V。同一原始 key 可能因位置不同而产生较大合并误差。先保留现有路由，验证语义距离能否预测实际压缩损失。

- 复用 [Beta 切分](litgpt/beta_log_kv.py#L26-L55)和[副本失真计算](litgpt/log_kv_copy_pool.py#L21-L89)的中间量，按簇累计近期 K/V 残差及参与合并的质量。副本提名只覆盖首次被合并的 singleton，统计全部合并需要另做归约。
- 两条摘要合并时，对 `X ∈ {post-RoPE K, V}`，新增加权平方误差为 `Δ_X = w_a w_b / (w_a + w_b) × ‖X_a − X_b‖²`。对同层组、同观察窗口使用固定参考能量分别归一化 K/V，再按质量比较。单列量化误差，用检索和 PPL 检查重构误差的预测能力。
- 先用真实失真筛选需要检查的簇。离线回放时固定预算、观察长度和输入，比较维持原结构与开簇后的累计失真，计入旧簇回收代价。只在代理指标有效且耗时可接受时，再对少数候选在线模拟 Beta，避免偏好短期尚未溢出的空阶梯。

共享顶层目前在同簇相邻条目中选择总质量最小的一对。若诊断显示顶层失真突出，再单独比较先按质量筛选少量候选、再按 K/V 失真选择的方案，并测量额外的读取与解量化耗时。上述标定实验保持顶层规则不变。

### 实现顺序与验收

| 阶段 | 对照与诊断 |
|---|---|
| P0 路由诊断 | 先测直连、播种截断和位置项改变最终归属的比例。用首批 FPS 轨迹筛选半径，检查 A/B 是否真正改变路由。 |
| P1 离线标定 | 运行 C/D，比较各层组的距离尺度、直连率和首批开簇数。同时验证未满簇复用 Triton 的正确性与耗时，避免保留空位导致反复播种。 |
| P2 拆分决策 | 运行 E/F，分别检验位置项归一化和独立播种半径。 |
| P3 稳定冷启动 | 固定前面选定的尺度与路由，比较只限制初始簇数和同簇数的跨片段验证。统计活跃簇曲线、成员数、有效簇数、私有槽利用率和首次合并位置。 |
| P4 动态调整 | 分别加入低频开簇和小簇回收。用重复模式、离群点、主题切换后回归、超过 24 种模式及同内容不同位置的合成输入，检查新簇利用率、置换次数和质量守恒。 |
| P5 压缩反馈与训练 | 离线验证真实失真对分流和置换的预测能力，再决定是否在线引入失真反馈。按计时结果评估缩小活跃簇计算宽度、GPU 分桶、路由与注意力重叠。先确认冻结权重评测收益，再验证 checkpoint 重算和反向重放、Ulysses 训练吞吐与梯度。 |

正式配对固定 K12 CPT checkpoint、K24 路由、`P=1024 per_token`、prompt 和解码设置。先跑 64K、256K 的 `niah_single_2`、`niah_multikey_1/2/3`、BABILong 和 Books PPL，逐题统计救回与回退，再扩至 64K–1M。`P=2048` 会同时改变副本池和阶梯宽度，单独配对。

**性能目标（待实测）**　不增加持久 KV 槽、常规 GPU→CPU 同步或 `T×T` 距离矩阵。新增统计空间目标低于原缓存的 0.1%。相对原始 attach，首轮目标为 prefill 耗时增幅不超过 5%、decode 吞吐下降不超过 2%。同时报告 TTFT、峰值显存与实际常驻字节。

按[评测口径](docs/evaluation-metrics.md)区分首次调用与热运行。沿用[分阶段计时](litgpt/log_kv_timing.py)，另测初始化、候选发现、结构更新、物理合并和失真统计。`route_readback` 的主机时间含前序 GPU 等待，嵌套阶段不能直接相加。优先复用已有回传，避免逐簇 `.item()`。只将依赖已就绪 KV 的规划放入[辅助流](litgpt/log_kv_cache.py#L4298-L4335)，需要当前块证据的验证必须等对应 K/V 就绪。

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
