# SemanticLogKV（attach + Alpha + Beta + Gamma）

基于 LitGPT 的流式 KV 压缩：flush 时把新 token 用 attach 路由分给冻结中心的旧簇，
远离所有旧簇的 orphan 开新簇；每个簇维护有界层级缓存。Alpha 在同一缓存预算内保留可替换的
短片段精确槽，尝试减少孤立事实被均值压缩的损失；Beta 在 Alpha 上增加旧簇新颖度评分，
以及簇内局部四进二的自适应切分，不增加持久 KV 预算。Gamma 修正 Alpha 延迟归档对旧内容的
重复压缩（只重排第 0 层），让饱和顶层合并最轻的相邻对，并在精确池选片段时给重复开头指令里
稀有 token 的片段加分（cue）。目标是固定簇数与窗口大小下 O(log N) 的推理 KV 存储。

本分支的 8B、256K 流程见 [Ulysses CPT 与评测](#ulysses-256k-cpt-与评测)。该流程关闭精确池和
surprisal，使用 attach 路由、Beta 自适应合并、post-RoPE K 和组内共享顶层。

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
| [统一路由实现](docs/semantic-unified-routing.md) | 可选 unified 路由的 Ward/半径公式、增量更新和数值约束 |
| [位置与注意力](docs/position.md) | pre-RoPE 内容、mid/multi 锚点、质量偏置 |
| [全程 SWA 对照](docs/swa-niah-comparison.md) | 同权重、同持久缓存字节预算的比较口径 |
| [评测指标与性能口径](docs/evaluation-metrics.md) | 常驻 KV 字节、显存峰值、训练吞吐和 prefill/decode 时延 |
| [Baseline 选型记录](docs/baselines.md) | 论文目标、候选分类、公开实现、优先级与公平比较 |
| [Ulysses 实现设计](docs/ulysses-implementation-plan.md) | 序列切分、KV head 交换、缓存重放和评测请求分配 |

## Ulysses 256K CPT 与评测

不同 Ulysses 组处理独立样本，训练继续使用 FSDP `FULL_SHARD`。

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

### 正式 CPT 与单机 smoke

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

### 评测范围和并行方式

正式 CPT 和流程 smoke 的自动评测均使用 `ulysses_size: 8`。64 卡作业最多同时评测 8 条独立请求，流程 smoke 一次评测 1 条。
正式配置先跑完整主线和主线 NIAH，再跑 32K、64K、128K、256K、512K、1M 六档。每档模型窗口为目标长度加
1,024 token，默认以 32K 为 YaRN 原始长度，32K 档使用原始 RoPE，其余五档的 YaRN factor 为 2、4、8、16、32。
长文本包括 RULER、BABILong、LongBench v2、逐轮问、总 PPL、Books PPL 和 InfiniteBench。
InfiniteBench 跑到 256K，RULER SQuAD 跑到 128K。主线使用完整样本，长文本每任务默认上限 100 条。
结果写入 `evaluate/ulysses_zero_pool_k12/`。 [正式评测配置](exp/qwen8b-32k/eval_ulysses_k12.yaml)

Smoke 的主线只取 PIQA 和 32K `niah_single_2` 各 1 条，六档长文本各评 1 条 `niah_turns`，验证长上下文预填充和
在同一份 KV 缓存上逐轮生成。结果写入 `evaluate/ulysses_zero_pool_k12_smoke_long/long<L>/`。
从结果 JSON 的 `inference_metrics.generate_until[0].context_len` 核对模型实际处理的上下文 token 数。
[Smoke 评测配置](exp/qwen8b-32k/eval_ulysses_k12_smoke.yaml)

### Layer-major evaluation and current cache

The single-GPU reference (`ulysses_size: 1`) assigns independent requests to model replicas. Its YAML
points to the 600-step training directory. Set `EVAL_CHECKPOINT_DIR` when running `eval.sh` on the formal
CPT checkpoint. With eight ranks per request, weights are replicated and KV groups are sharded. Prefill uses
two all-to-all exchanges per layer per model call. Single-token decode uses one all-gather per layer.
[Single-GPU reference](exp/qwen8b-32k/eval_ulysses_k12_reference.yaml) · [Grouped evaluation](exp/qwen8b-32k/eval_ulysses_k12.yaml)

LogKV training sends each microbatch through the model layer by layer. LogKV evaluation defaults to
`eval_prefill_chunk: 0`, which sends the whole prompt through the model in one forward. Each layer
reads and commits successive 2K blocks in causal order. The evaluation startup log prints the effective
`eval_prefill_chunk`. To reproduce outer chunking, set a positive value in the evaluation YAML.
`LOGKV_EVAL_PREFILL_CHUNK` applies when the configuration omits the setting. Whole-prompt prefill uses
larger activation and communication buffers. Assess fit using the maximum-rank peak.
[Prefill switch](eval.py#L1732) · [Layer-local attention](litgpt/model.py#L1659) · [Memory metrics](docs/evaluation-metrics.md)

The 8B zero-pool presets use attach routing, adaptive Beta, post-RoPE keys and a top tier shared by
clusters within each KV group. K=12 uses ladder width `B′=740`. The K=24 and K=48 presets use 370 and
185. The recent window, training block, prefill block and flush size are all 2,048. The exact pool and sink
have zero slots, and surprisal is disabled. Evaluation stores historical KV in physical INT8 and gives each
summary of mass `w` a `log(w)` attention bias. Grouped evaluation supports the shared-tier cache with
the optional copy pool. The single-device path also supports the existing Alpha span pool.
[Evaluation preset](exp/qwen8b-32k/eval_ulysses_k12.yaml) · [Grouped cache check](eval.py#L1393)

### Exact KV copy pool for retrieval

From the first diagnostic and prototype, both private Beta merges and shared-top-tier merges can
nominate a token when its singleton first becomes part of a summary. Nominees from both sites
compete for the same copy slots in their layer and KV group. Moving a singleton into a free tier
slot preserves it and creates no candidate. The ladder still owns the token's mass and position
statistics. Attention reads the ordinary summary and the copy in the same softmax, giving the selected token
extra weight. Eviction simply frees the copy's slot. “Exact” describes an unmerged entry at the cache's
storage precision. The intended benefit is retrieval of names, identifiers and their associated values.
Every copied position still counts toward archived history. In copy mode the ladder must therefore be
sized for `max_seq_length - recent_size`. Under `direct_int8`, choose a ladder width `B′` that pays for
the copies and their metadata within the zero-pool byte budget. The prototype can reuse Alpha's grouped
storage for positions and validity. Its token-level admission requires no minimum span length per group.
[Alpha quota checks](litgpt/log_kv_cache.py#L981) · [Ladder capacity](litgpt/log_kv_cache.py#L1010)

A query cue or an offline surprisal score could also rank tokens for a baseline. Neither measures what
LogKV's chosen merge discards. Online token surprisal also needs final-layer logits, which are unavailable
when an early layer commits its cache during whole-prompt prefill. Merge distortion is available at that
commit, so each layer and KV group can select its own positions. The proposed score adds the squared
residuals of the token's post-RoPE K and V from the mass-weighted means of all children in its new summary.
Normalize each residual by the corresponding mass-weighted mean squared norm across the scoring input.
For Beta, use the whole four-entry input or two-entry tail. For the shared tier, use the two resident
entries selected for merging. The fused tier must capture the singleton before either slot is overwritten.
[Beta cut selection](litgpt/beta_log_kv.py#L31) · [Fused tier merge](litgpt/log_kv_updates_triton.py#L675) · [Online surprisal](litgpt/model.py#L365)

When two unit-mass entries merge into one, each has the same distortion. Compute the pair's K and V
contributions once and assign the same score to both. At 256 and 1,024 slots per layer and KV group,
compare three policies on the same trace. Per-token ranking admits both members as candidates and
breaks ties with a fixed seed. The one-per-pair policy nominates one seeded member before ranking,
so another pair can compete for the freed slot. Other eligible singletons compete as usual. The
random control samples uniformly from all eligible tokens before any pair filtering. Report the
number of target tokens tied at each score cutoff and how many were kept. Multiple pairs can share
a cutoff score. Track whether partners belong to the same value occurrence and whether the complete
value survives in the cell. Routing neighbours can be far apart in the prompt.

The 32K screen ranks candidates from both sites on prompts that dense answers correctly and zero-pool
LogKV misses. With a 33,792-position window, K=12 and `B′=740`, the cache allocates three levels. Level 0
applies Beta. Level 1 forwards overflow to the shared tier, which has 8,880 slots per group and merges
only once full. Routing skew determines whether it fills on a given prompt. Record the configured
`max_seq_length`, `L_alloc` and `B′` alongside the actual prompt length. Report candidate counts,
target first losses and retained targets separately by merge site. If no tier merge occurs, the 32K
screen gives evidence about Beta alone. Pair the first 32K checkpoint run with a small synthetic
case that fills the tier and forces a singleton merge. Later, a trace at the intended deployment
length measures how often that path matters on real prompts.
[Allocation](litgpt/log_kv_cache.py#L1008) · [Private-level overflow](litgpt/log_kv_shared.py#L106) · [Shared-tier insertion](litgpt/log_kv_shared.py#L17)

For each missed prompt, first record whether any target value token was merged. The proposed bar is
roughly one-third coverage of merged value tokens and at least three times the matched random
expectation in recurring layer/group cells on at least two independent misses. Report raw counts.
A screen yielding fewer than two misses is inconclusive. The end-to-end decision counts answers
recovered and answers lost on the same prompts at equal resident KV bytes, including the shared tier
and copy metadata. In the paired K12 32K evaluation, 1,024 slots recovered three answers and lost one
on each of the numeric and UUID tasks (32 prompts each), with resident KV bytes within 0.1% of zero pool.
[Paired screening loop](unused/niah_surprisal.py#L735) · [Resident KV bytes](docs/evaluation-metrics.md)

For ModelArts, submit one job per task. Use the first command for numeric retrieval and the second
for UUID retrieval. [Startup script](niah_diag.sh)

```bash
bash niah_diag.sh niah_single_2
bash niah_diag.sh niah_single_3
```

The launcher discovers nodes using the ModelArts settings from `majob.sh`. It uses `VC_WORKER_HOSTS`
for the rendezvous address when available and assigns torchrun rank 0 to the selected master.
Each node uses its visible GPUs up to its ModelArts allocation, with the optional `GPUS_PER_NODE` override.
By default the job screens at least eight prompts and assigns at least one to every GPU.
`NIAH_SAMPLES` overrides the job-wide sample count,
and `NIAH_FAILURES` sets the job-wide limit on distinct misses to replay (default 2).
The primary node writes `first_merge_32k_numbers.jsonl` or `first_merge_32k_uuid.jsonl` under the
CPT checkpoint's `evaluate/` directory. Set `NIAH_OUTPUT_TAG` to add a filename suffix for a rerun.

#### Training and evaluation

Set `log_kv_copy_pool_tokens` to the number of slots per layer and KV group. Set
`log_kv_copy_pool_policy` to `per_token` (default), `one_per_pair`, or `random`.
`log_kv_copy_pool_seed` controls tie-breaking, pair selection, and random retention.
The same causal admission logic runs in training and evaluation. Candidates are gathered during each
flush from private Beta and the shared tier. Each group compares them with its current pool and
overwrites the slots it evicts. The summaries retain their original mass. Training uses a simulated
group-32 cache. Evaluation uses the `direct_int8` cache and defaults to whole-prompt prefill when
copy admission is enabled. The 2K attention and cache commits occur inside each layer.
[Admission and selection](litgpt/log_kv_copy_pool.py) · [Evaluation prefill](eval.py#L1732)

Pass the zero-pool width as `log_kv_B_prime`. The allocator finds the largest width within the same
resident byte ceiling for the chosen storage mode, including shared-tier rows, positions, scores,
validity and any group offsets. At the 33,792-position K=12 evaluation reference with eight KV
groups, 256 and 1,024 slots per group give widths of 733 and 712 from a zero-pool width of 740.
[Budget calculation](litgpt/log_kv_int8.py#L7)

Forward records the changed pool slots and their stored payloads alongside the existing merge
decisions. Activation checkpoint recompute and backward restore those writes. Copies are detached
historical KV. The evaluation experiment compares answer recovery against losses on the same
checkpoint and prompts. The diagnostic accepts `--copy-seed` to match the evaluation priorities.
The paired zero-pool and copy-pool launcher uses the same layer-major prefill for all pool sizes.
[Replay path](litgpt/log_kv_cache.py#L5732) · [Replay and causal-attention tests](tests/test_log_kv_copy_pool.py)

The frozen-checkpoint transfer probe uses weights trained with K12 and a zero pool.
Run `bash eval_copy_pool_k24_long.sh 0` and `bash eval_copy_pool_k24_long.sh 1024` to compare
pool sizes with K24 routing held fixed at inference. Report these results as a K12-to-K24 transfer
probe. Its output tag is `ulysses_zero_pool_k12_checkpoint_k24_cache_probe`.

For a matched K12 checkpoint and K12 cache, submit the three commands below as separate
ModelArts jobs. Each runs the six long-context passes with eight GPUs per sequence and
layer-major prefill. The result directories include both the pool size and the selection policy.

```bash
bash eval_copy_pool_k12.sh 0 per_token
bash eval_copy_pool_k12.sh 1024 per_token
bash eval_copy_pool_k12.sh 1024 random
```

The matched K24 runs use eight ranks per sequence for training and post-training evaluation, with
1,024 copy slots per layer and KV group. The evaluation YAML selects layer-major prefill
with `eval_prefill_chunk: 0`. Both run only the six long-context passes from 32K to 1M.
Both runs use the full long-context suite. The 16-GPU smoke takes one 256K optimizer step,
saves a separate checkpoint, then evaluates one sample per supported task at each length.
At 512K and 1M, the PPL and book-curve datasets both require documents of at least 1,048,576 tokens.
See [long-context data preparation](docs/eval-512k-1m.md).

```bash
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml
bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_k24_copy_pool_smoke_16gpu.yaml
```

```bash
GPUS_PER_NODE=8 bash majob.sh exp/qwen8b-32k/arc_ulysses_256k_copy_pool_smoke.yaml
bash eval_copy_pool.sh 0
bash eval_copy_pool.sh 256
bash eval_copy_pool.sh 1024
```

Submit one job for each pool size. Each job screens 32 samples per NIAH task on the same CPT
checkpoint and uses all allocated GPUs visible on its ModelArts nodes. Results share
`evaluate/ulysses_copy_pool_k12_niah_32k/` and use filenames beginning with `eval_results_p0_`,
`eval_results_p256_`, or `eval_results_p1024_`.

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
