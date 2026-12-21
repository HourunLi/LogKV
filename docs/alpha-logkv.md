# AlphaLogKV：有限预算的精确片段

本文保留 Alpha 基线定义。当前默认路线（attach + Alpha + Beta）沿用这里的分段、替换和预算，
评分与簇内压缩的两项改动见 [BetaLogKV](beta-logkv.md)。

Alpha 在 SemanticLogKV 的 recent window 与压缩层之间增加可替换的精确池。
训练/评测入口对语义簇默认开启，[默认配置](../exp/qwen1.7b-32k/arc_semantic_fast.yaml) 显式写出
每层每条样本 `P=256` 个精确 token、片段上限 `64`；`log_kv_alpha_exact_tokens: 0` 关闭
精确池。V2 共享最高层的无池配置仍可用 Beta 合并。各层独立选择，默认同层 KV groups 共用所选位置。压缩槽的表示与注意力见
[算法规格](algorithm-spec.md)，归档后的分簇见其中的 attach（默认）与
[unified](semantic-unified-routing.md) 路由；本文只定义 Alpha 增量。

## Ulysses 8B 的评测变体

| 策略 | 何时选择 | 选中后如何归档 |
|---|---|---|
| Alpha `cache` | 每层 recent 窗口 flush 时，用本层的[段内失真与 Beta 新颖度](beta-logkv.md)决定顺序和置换 | 选中片段留在精确池，未入选或被淘汰的片段才进入梯子 |
| Alpha `novelty_tok`（评测可选） | 与 `cache` 同时选位，用本层 token 的 Key 到最近有效簇中心的归一化平方距离为新旧片段评分 | 与 `cache` 相同，共享选位并整段置换 |
| Alpha Hybrid | 同一时点，`predict_key` 只改变新候选的尝试顺序 | 与 `cache` 相同，仍由原分数选择换出对象并给双方估值 |
| `copy_pool/per_token`、`copy_pool/span` | singleton 首次实际合并成多 token 摘要时提名，按 KV 组在 flush 结束时选取 | 梯子已包含该 token 的质量，保留额外副本，副本淘汰时不再归档 |

正式长评默认 `log_kv_alpha_score: cache`。设为 `novelty_tok` 时，使用 PyTorch 对每组的 RoPE 前 Key 计算 `min_c ||k − c||² / ||k||²`，仅考虑有效中心，Key 均方能量下限为 1e-12。每组取段内分数最高的 `max(1, floor(段长 / 4))` 个 token 求平均，再取最高两个有效组求平均。仅一组有效时使用该组，无有效组时记零。该分数直接替换原生失真和 Beta 新颖度，保留旧闭合段加成。预取与即时计算共用同一评分函数。运行配置见 [D/E/F/G/H 长评](../README.md#alpha-defgh-正式长评)。

以上 Alpha 评测在本层决策，不读取最终层 logits。`predict_key` 以当次候选中位置更早的 Key 估计当前 Key，语言模型 surprisal 则依赖前文对真实 token 的预测概率。两者的误差空间不同。段内失真与新颖度分别来自早期 Alpha 和 Beta，`cache` 是后来配对诊断中对原生评分的称呼。

[K24 基线](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml)使用 P1024、片段上限 64、每层共享选位。[独立选位变体](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache_per_group.yaml)给每层每个 KV 组 1024 个槽，各组单独计算分数、保留和淘汰，唯一归属按组成立。共享方案的每个位置本来也保存所有组的 K/V，分组额外占用位置、有效位和偏移表。两者的“精确”均指以 `direct_int8` 存储精度保留单 token K/V。[等预算对照](../README.md#k24-alpha-cache-等预算对照)

## 片段与分数

分词器启动时解码词表，按 token 末尾的句号、问号、叹号、分号、换行和 EOS 建立边界表；
尾部空格、引号与部分右括号会被忽略，冒号和连字符不是边界。模型每次输入只生成一次
边界标记，各层复用。这是便宜的标点启发式，不能保证句法或 UUID 完整。

每次 flush 把旧精确片段与新 token 一起考虑。未结束尾段跨 flush 拼接，遇自然边界、
`alpha_span_max_tokens` 上限（默认 64）或位置不连续便闭合；允许在长度上限处切开。仍未结束的尾段强制保留，
**其长度计入同一个 P 预算**，没有额外的尾段 KV 缓冲。

对片段 `s`、KV group `g`、表示 `X∈{K_raw,V}`，令 `l` 为片段长度、`d_X` 为维度：

```text
μ_X(s,g) = mean_tokens X
E_X(s,g) = mean_tokens,features X²
R_X(s,g) = max(E_X − mean_features μ_X², 0) / max(E_X, 1e−12)
q(s)     = mean_groups [R_K(s,g) + R_V(s,g)]
density(s) = 1.1 × q(s)  （原精确池中已闭合的片段）
             q(s)      （新片段，包括刚拼完整的旧尾段）
```

原生 `cache` 中 K、V 两项权重均为 1。候选片段由整数组 NumPy 切出；CUDA 上一个 Triton 核为每个片段
读一遍各 KV group 的 K/V，在 FP32 中按 token 分块求和，与 PyTorch 参考实现只差舍入
（CPU 走参考实现）。每次 flush 一次分数回传，CPU 完成整段预算决策。这是**丢弃片段内
差异的风险代理**，不是语义重要性的保证；没有问题、答案标签或 UUID 正则，单 token 的
方差分数为 0。

开启 Gamma cue（默认路线）时，`q(s)` 再加上片段的 cue 价值：片段重复流开头区域里仍稀有的
token 越多、越稀有，价值越高（证据低于下限时为 0），所有层相同（见 [Gamma](gamma-logkv.md) 第 4 节）。
开启 Gamma 字面量（默认关闭）时再加片段的字面量价值：片段含随机数字串或编码在流中的首次出现时，
按其编码长度加分（第 5 节）。

先为强制尾段腾出空间，再按密度从高到低尝试新片段。空位足够时直接接纳。空间不足时，按密度从低到高
收集已选闭合片段，直到足够。仅当新片段总分 `density×l` 严格大于置换成本时才替换。保留与淘汰都以整段为单位，预算按实际 token 数计算。

### 置换成本对照

| `log_kv_alpha_swap_policy` | 计价方式 | 单步保证 |
|---|---|---|
| `full`（Cache API 默认，F） | 所有拟换出片段的总分之和 | 接受的置换使池内估值 `U` 严格增加 |
| `p3`（P3，正文配置） | 从完整成本中扣除最后一个换出段多腾出的槽数乘以该段密度 | `ΔU > −σ·ρ(r_k)`，`σ` 为空位与整段换出共同多腾出的槽数，且 `σ` 严格小于最后一个换出段的长度（上限 32）；界是紧的 |
| `p3_guard`（D11） | 保留所有完整计价能通过的置换。仅当新段密度严格高于所有拟换出段时，才允许使用 P3 折价 | 同 `p3`，不恢复 `U` 单调 |

正文把三者写成同一条接受判据中的折价系数 `λ`（`full` 为 0，`p3` 为 1），见 [论文写作](paper-writing.md) 的 Dynamic Exact Pool。
两种新策略均使用 `novelty_tok`，旧闭合段仍有 1.1 倍加成。与 [F](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml) 共用 K12 权重、K24 路由、P2048、span32 和各档 B′。正式评测直接运行各策略，不依赖诊断归档或证据位置。

```bash
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml
bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_d11.yaml
```

两组分别写入各自的 `evaluate/<eval_tag>/long<长度>/`。沿用 F 的 32K、64K、128K、256K、512K、1M 正式长评，包含两类 PPL、BABILong、NIAH Turns、LongBench2、RULER 和 InfiniteBench。InfiniteBench 截至 256K，RULER SQuAD 截至 128K。

### D18 局部联合置换

[D19 配对生成](evaluation-metrics.md#d19-多目标配对生成) 的实验组使用 `p3_joint`。每层每次更新先运行 P3，
仅将成功置换的换入段、换出段以及置换后直接回填的片段放回候选集合。其余已选片段保持原状，包括
强制保留段和此前用空位接纳且未被换出的片段。用剩余容量做整段 0/1 背包，最大化本次密度乘段长之和，
旧段加成只计一次。没有更高总分时保留 P3 选择。选定后才写回精确池并归档其余 token。

## 归档与注意力

- 精确池保留各 token 的原始 K/V 和位置，均值只用于打分。读出按原始位置施加 RoPE，
  质量权重为 1，与压缩槽共同参加一次注意力；不需要额外检索注意力。
- 已提交 token 在 recent、精确池、压缩层之间仅有一个语义归属，不添加重复副本。
  本次未入选的新 token 与被替换的旧片段一起按配置的路由归档（默认 attach）；
  两种路由都接受各样本不等长的归档批，padding 不参与分配。
- 延迟归档可能早于簇内现存位置。被淘汰片段分散到各簇，这条路径很常见。Gamma（默认）
  只把受影响簇的第 0 层与新 token 一起按位置重排后追加，上层条目不动；旧行为把整簇全部
  条目重新入层级，已合并条目每次 flush 都被再合并一遍（见 [Gamma](gamma-logkv.md)）。
  排序在设备上按（簇，位置）稳定排序完成，不回读层级位置。簇的 `p_hi` 不小于其现存条目
  位置，因此新 `p_hi` 只需新 token 位置。普通 join 与延迟行共用一个暂存块：CUDA 上延迟行
  在清空第 0 层之前由一个核按排序结果写入，普通行随后由同一个核写入块首，二者一次批量追加；
  所有条目字段的清空也是一次启动。
  已压缩条目不能拆回原 token；片段被淘汰后没有恢复原始精确表示的通道。
- padding 不参与归档、质量计数或注意力。精确池收集直接写入预分配缓冲，打包复用
  现有 Triton kernel。
- 打分预取：一次 flush 结束后，下一次 flush 的精确池、待归档块以及 Beta 新颖度所用的簇
  中心都已确定（只有 flush、重置和回放恢复会改变它们，且都会替换池列表对象），立即切分
  片段、打分并把分数异步拷到锁页内存；下一次选择在输入一致时直接使用，不再在 `.cpu()`
  处等待其间排队的注意力。输入不一致、回放或 CPU 时按原路径现算，选择结果相同（有测试）。
- `alpha_select` 计时包括 `route` 内的选择（不要与 `route` 重复相加）和 `route` 之外的预取。

attach 直接把归档 token 交给冻结中心的直连/orphan 规则，写入时按位置插入延迟 token。
使用 unified 时，`log_kv_semantic_merge_passes: 1` 为增量路由，`4` 保留冻结中心的近似配对
对照。Alpha 不另建配对算法，两种路由的具体规则见算法规格与统一路由文档。

## 同预算与复杂度

精确池从压缩层预算扣款，**不缩短 recent window**。令 `G` 为 KV groups、`K` 为簇上限、
`N` 为配置最大长度、`e` 为 K/V 元素字节数、`d_p=8⌈max(d_k+1,d_v)/8⌉`。
当前一阶 mid 实现按每层、每条样本计算持久缓存与最大可复用打包缓冲的容量：

```text
L(B) = max(2, ceil(log2(N/(K×B) + 1)) + 2)
C_entry = (d_k + d_v + 2d_p)×e + 41
C_ladder(B) = G×K×L(B)×(B×C_entry + 2)
C_exact = P×[G×(d_k + d_v + 2d_p)×e + 9]
```

`41` 是每个层级条目的元数据字节数，`2` 是每层计数；精确位置和有效标记共 `9` 字节。
实现从原 `B−1` 向下找最大的 `B'≥2`，满足
`C_ladder(B')+C_exact≤C_ladder(B)`；找不到则报错。层数随 `B'` 重新计算，日志显示
`effective_B`。batch 容量乘 batch size，其余未改变的缓冲不计入这笔增量比较。

固定 `P、G、K、B` 时，推理 KV 缓存仍为 `O(log N)`。这不代表总显存或 CUDA 峰值：
输入、RoPE 表、临时距离矩阵、训练激活和回放历史不在上述 KV 容量约束内。

## 训练、推理与最小运行入口

Alpha 要求 attach 或 unified 路由（legacy/chunk-tree 会报错）、`K>1`、mid、一阶、
关闭 segment gap/padding；训练还要求 `semantic_replay_updates=true`。训练与推理走相同选择/归档规则；checkpoint 重算与反向
使用记录的精确池状态和写入操作，不重新打分或路由。没有入层级前的 summary 均值压缩。

当前默认路线的训练与评测命令见 [BetaLogKV](beta-logkv.md) 与 [README](../README.md)。
只开 Alpha、不开 Beta 的既有实验是 `arc_alpha_k12_b128*.yaml`、`arc_alpha_k16_b128.yaml`
（unified 路由，YAML 显式关闭 Beta），簇上限、原预算和 recent 见各文件名。

训练环境中，只训练、不触发 `majob.sh` 默认的全套后续评测：

```bash
BENCHMARKS=none NIAH_BENCHMARKS=none \
  bash majob.sh exp/qwen1.7b-32k/arc_alpha_k12_b128.yaml
```

训练完成后，仅评测 32K single2/3：

```bash
DIAG_ARGS='--metadata {"pretrained":"/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-1.7B-Base/","max_seq_lengths":[32768]}' \
  bash eval.sh exp/qwen1.7b-32k/eval_alpha.yaml niah_single_2,niah_single_3 none
```

这里显式传 metadata：当前 `eval.sh` 不转发 YAML metadata，且默认会另跑 single1/2/3
的六个长度档；第三参数 `none` 关闭这次额外评测。脚本从实验 `save_path` 加载训练产物，
不是从 `ckpt_dir` 加载初始 Base 权重。

如需验证 CUDA 路由性能，只跑以下短基准；与已有结果比较时保持 B、batch 和输入规模一致：

```bash
python unused/benchmark_log_kv_unified.py --device cuda --batch 4 --groups 8 --B 128 --iters 3 \
  --route unified --alpha-exact-tokens 256 --alpha-span-max-tokens 64 --merge-passes 1 \
  --profile-dir route_operator_profile_alpha > route_alpha.jsonl
```

合成基准的质量守恒/实现一致检查不能证明检索质量。Alpha 的 NIAH 收益、目标 A800
速度和实际 step 耗时仍需真实运行确认；不沿用旧路由版本的 CPU 数字作为当前性能结论。

实现入口：[选择器](../litgpt/alpha_log_kv.py)、[缓存/回放](../litgpt/log_kv_cache.py)、
[边界表](../litgpt/tokenizer.py)、[相关测试](../tests/test_alpha_log_kv.py)。
