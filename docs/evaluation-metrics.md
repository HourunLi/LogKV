# 评测指标与性能口径

适用于本仓库 `majob.sh` / `demo.py` 和 `eval.sh` / `eval.py`，以当前工作树源码为准。
通用 `litgpt evaluate`、`LLM.benchmark()` 和历史导出文件不自动采用这里的口径。
本页定义指标，不记录未经核验的质量、速度或显存结论。

## NIAH 配对诊断 D1 与 D2

[`niah_needle_trace.py`](../unused/niah_needle_trace.py) 的 `--admission-ab --admission-score oracle`
对每条 prompt 分别清空缓存，用原生 cache 和 Oracle 做贪心生成。Oracle 只提权原文中与关联词或答案
相交的完整原生片段，仍占用原有精确池预算。该对照衡量保护指定证据的效果，不能视作所有策略的严格上界。

- D1 按 RULER 忽略大小写的子串匹配判定正确，报告答对数、错转对、对转错和净增。
  `evidence_per_layer` 记录 prefill 后关联词与答案是否全部在精确池或近期窗口，以及所涉池中片段
  的总 token 数和其中非目标 token 数。同一片段只计一次。
- D2 的 `answer_nll` 是给定原 prompt 和正确前缀时，答案各 token 的负自然对数概率均值。
  若 prompt 末尾没有空白，续写先加一个空格。单独成 token 的前导空格只作条件，句末标点和 EOS 不计分。
  `answer_token_nll` 保存逐 token 值。每条 `answer_nll_delta` 为 Oracle 减 cache，负数表示改善。
  汇总时每条 prompt 等权。正确前缀与生成结果不符时，清空缓存后单独重放评分，不改变 D1 输出。

### D3 首次入池

`--admission-ab --admission-score admission_only --ab-input <D1/D2.jsonl> --samples 14`
校验归档中全部 prompt 的 SHA-256，筛选 A 组答错的题。`--samples` 必须与错题数相同。
只运行 B 组，每层中关联词或答案所在的原生片段首次闭合时强制保留一次。未闭合尾段沿用原生必留规则，
后续更新恢复原生打分、旧段加成和整段置换。`first_admission_spans` 统计本次生成中获得提权的片段×层数。

按 `prompt_hash` 复用 A（cache）及 C（持续 Oracle）的结果。D3 的 `answer_nll_delta` 为 B 减 A，
汇总同时列出 C 减 A 和 C 减 B。仅在原错题上计算救回，不能据此推算全量净增或原答对题的退化。

### D4 原生入池重放

`--replay-d3 <D3.jsonl> --samples 14` 只执行原生 cache 的 prefill，核对归档的 prompt 哈希、
关联词与答案位置、各层答案精确留存数和证据覆盖。每条输出的 `layers[].flushes[].targets`
记录证据片段首次闭合及后续丢失的更新。关联词与答案在同一段时只计一次。每个样本×层按丢失原因
的组合计一次，未参加竞争的近期或未闭合片段单列。

| 原生结果 | 判定 |
|---|---|
| `score_insufficient` | 固定原生当次拟换出片段，仅按实际占用的槽位计价仍不过门槛，含平分 |
| `whole_span_threshold` | 同一笔置换按整段计价失败，按实际占用计价可通过 |
| `capacity` | 换出所有可淘汰片段仍然放不下 |
| `same_flush_eviction` | 首次被接受，但同一次更新结束前被其他候选挤出 |
| `later_eviction` | 首次更新结束仍在池中，后续更新才丢失 |
| `kept` | 首次更新结束仍在池中，后续丢失另记 |

每次对照都从同一份更新前的原生池和候选开始，重放整次置换。`predict_key` 与 `novelty_tok` 分别替换
候选和旧段的评分，无可用聚类中心时跳过后者。P3 保持原生评分、尝试顺序和整段换出，门槛从
整段总成本中扣除最后一个拟换出片段多腾出的槽位数乘其有效密度。`effective_margin` 是该策略的候选
总分减实际门槛。前面候选的置换会改变同一次更新中后续候选的机会，因此 P3 最终留存可能与单笔判定不同。

`gained/lost` 统计首次更新结束时相对原生多留或少留的目标片段。`prevented_later_evictions` 只看
原生发生后续淘汰的更新。`displaced_old_tokens` 按更新统计原生能保住、对照挤出的旧池 token。
对照结果不传入下一次更新，不能据此推断整段 prefill 的最终留存、答题救回或 NLL 变化。

### D5 纯 token 新颖度入池

`--admission-ab --admission-score novelty_tok --ab-input <D1/D2.jsonl> --samples 64`
逐条校验并复用原 prompt、checkpoint 和归档的 cache、Oracle 结果，只运行 `novelty_tok`。
每层每次更新均用 D4 的 token 新颖度给新旧片段打分。按 KV 组取段内新颖度最高的四分之一
token 的均值（至少一个），再取分数最高的两个有效组求平均。无有效聚类中心时所有候选同为零分，
沿用原生同分顺序，次数记入 `cold_flushes`。分段、必留片段、旧段加成和整段置换均沿用原规则。

按 `prompt_hash` 合并三组结果。分别在 cache 原错题和原正确题上统计救回率和退化率。
`answer_nll_delta` 为 novelty_tok 减 cache，`answer_nll_delta_vs_oracle` 为 novelty_tok 减 Oracle。
原错题中，若 Oracle 平均 NLL 低于 cache，报告
`(mean_cache - mean_novelty_tok) / (mean_cache - mean_oracle)`，衡量恢复的 NLL 降幅比例。

### D6 独立样本配对验证

`--admission-ab --admission-score novelty_tok --held-out-from <D5.jsonl> --seed 123 --samples 64`
沿用 D5 的 checkpoint，核对任务、长度、K、近期窗口和精确池预算。rank 0 重新生成 64 条
`niah_single_2` 样本，按最终 prompt 的 SHA-256 检查批内唯一性和与 D5 的重叠，发现重复即停止。
每条样本由同一张卡分别从空缓存运行原生 cache 和 D5 的纯 `novelty_tok`，不运行 Oracle。
合并时逐条核对样本编号和哈希。输出两组答对数、救回和退化的样本编号、净增题数，
并按 cache 原错、原对分组报告变化。`answer_nll_delta` 为 novelty_tok 减 cache，负值表示改善。

### D7 跨任务和长度的配对验证

`--d7-from <D6.jsonl> --seed 123 --samples 64` 从 D6 锁定 8B K12 checkpoint，核对 K24、
P1024 和 Recent 2048。四组分别采样，每组 64 条，排除 D6 的 prompt 哈希。在同一张卡上对每条
prompt 分别运行原生 cache 和纯 `novelty_tok`，沿用 D6 的分段、置换、贪心生成和 Answer NLL 口径。
不运行 Oracle。窗口与 YaRN 按 [长评计划](../long_eval_plan.py) 的 `per_length` 模式设置。
每个进程只加载一次模型权重，切换长度时重建 RoPE 和 KV 缓存。中断后在原命令中加
`--resume-d7` 并保留原 `--out` 路径。脚本核对已完成组的 checkpoint、配置、样本编号、
prompt 哈希和配对结果，按原顺序跳过完整组，向同一文件追加剩余结果。若文件包含不完整的组，
续跑会停止并保留原文件。

| 任务 | 长度 | 每组两种策略的生成上限 | 目标 |
| --- | ---: | ---: | --- |
| `niah_single_3` | 32K | 64 | UUID |
| `niah_multikey_1` | 32K | 32 | 4 个键中被查询的 1 个数值 |
| `niah_single_2` | 64K | 32 | 单个数值 |
| `niah_single_2` | 128K | 32 | 单个数值 |

每组完成并核对样本编号和哈希后写入同一个 JSONL。`index` 在各组内独立编号，用
`(task, length, prompt_hash)` 区分样本。最终按任务和长度列出两组答对数、救回、退化、净增和
平均 Answer NLL，差值为 `novelty_tok - cache`。跨任务比较应关注各组内部配对变化。

### D12 精确池动态

在 ModelArts 仓库根目录运行，读 D11 三组归档。按 `(depth, index)` 排序后在首尾之间等距抽取 8 个名次，
不按对错筛选。每卡一个 prompt，依次从空缓存运行 F、P3、D11 的 prefill。核对 prompt 哈希、checkpoint、
证据位置和三组逐层答案、证据留存。JSONL 每行一个 prompt，保留原编号和哈希。无需生成或计算 NLL。

```bash
bash diag.sh --torchrun --standalone --nproc_per_node=8 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml \
  --d12-from d11_p3_guard_8b_k24_p2048_128k_32.jsonl --samples 8 \
  --out d12_pool_dynamics_8b_k24_p2048_128k_8.jsonl
```

三组分别为 `novelty_tok`、`p3`、`p3_guard`。每组保存 `layers[].flushes[]` 和 `summary`。

- `age_tokens[a]` 统计本次更新后仍在精确池中、自离开 Recent 起经过 a 次更新的 token 数，当前批记为 0。
  `age_spans` 按每段最后一个 token 计算。汇总直方图只取每层最后一次更新。`first_retention` 为首批 token
  在 prefill 末的留存率，`first_non_sink_retention` 扣除强制保留的开头 token。占用率按所有层、所有更新统计。
- `refill` 只统计实际接受且产生剩余空位的整段置换。`discount_only` 是其中未通过完整计价的子集。
  将此后直接填入空位的片段价值累加为 `refill_value`，遇到下一次成功换出或本次 flush 结束即停止。
  被拒绝的候选不中断计数。剩余空位分别记入 `room_at_next_eviction` 和 `room_at_end`。
  这是直接回填的毛价值，后续再被换出也计入。`marginal_value` 用最后一个被换出片段的单位得分估算剩余空位价值，
  `applied_credit` 记录实际折价。汇总时先累加再相除，`realized_density` 按全部剩余空位计算，
  `filled_density` 只按已直接回填的槽位计算，分母为零时记为 null。
- 只有 F 记录 `same_state`。同一份更新前池、分段和打分分别应用三条规则，只写回 F。
  `pool_value` 为本次更新结束时所选各段的单位得分乘段长之和，沿用本次旧段 1.1 倍加成。
  `delta` 为试算值减 F 值，`relative_delta` 为总差值除以 F 总值。各次试算独立，其总和不能解释为累计生成收益。

### D19 多目标配对生成

在 ModelArts 仓库根目录运行。`--d19-from` 接受 D13 的 128K P3 正式报告或其目录，目录按文件名选最新 RULER 报告。
沿用该报告的 checkpoint，校验 Multivalue 和 Multiquery 各 100 条旧 prompt 的 SHA-256。
两个任务分别用种子 1901、1902 生成各 32 条新题，发现旧题或重复哈希即停止。每卡独立处理 8 题。

```bash
bash diag.sh --torchrun --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29619 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml \
  --d19-from /data/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k/evaluate/ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3/long128k \
  --length 131072 --samples 32 --seed 1901 \
  --out d19_p3_vs_d18_8b_k24_p2048_128k_64.jsonl
```

每题在同一卡上从空缓存分别运行 P3 和 [D18 局部联合置换](alpha-logkv.md#d18-局部联合置换)，交替先后顺序。
策略决定后续所有更新的真实池状态。贪心生成最多 128 个 token。JSONL 逐题保存 prompt、哈希、输出、命中目标和计时。
同名 `.summary.json` 按任务和总计汇总。每个目标按 RULER 子串匹配计一次，救回与退化分别取两组命中集合的差集。
`hits_0_to_4` 为命中 0 到 4 个目标的题数，`changed_at_tie` 为数量持平但目标不同的题数。
`prefill_time_s` 计设备同步之间的完整 prompt 前向，包含 CPU 置换，排除分词、预热、缓存重置和解码。
`ttft_ms` 另含首 token 采样，`prefill_change` 为 D18 与 P3 平均耗时之比减一。

### D21 多目标留存、注意力与固定前缀 Answer NLL

在 ModelArts 仓库根目录运行。脚本校验 D19 两个任务各 32 题的哈希、配置和命中集合，复用归档的 checkpoint。
按 P3 → D18 的命中数选择全中后退化、零命中后有命中、命中 3 个后退化三组。每题在同一卡上独立重放两种策略。

```bash
bash diag.sh --torchrun --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29621 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml \
  --d21-from d19_p3_vs_d18_8b_k24_p2048_128k_64.jsonl \
  --out d21_p3_vs_d18_8b_k24_p2048_128k_21.jsonl
```

JSONL 保留逐题明细，同名 `.summary.json` 按组和总体汇总。分组依据是 D19 的结果，不能用这批样本估计总体胜率。

- `layers` 按层和目标分别记录 prefill 结束时原文线索和答案在精确池与 Recent 中的 token 数。
  `full_binding` 要求同一层完整持有二者，包含尚未配对的尾 token。
- `greedy` 重放自由生成并比对 D19 的文本和 token 数。只有两组都复现的题计入自由生成读取对比。
  `steps` 按 D19 的目标顺序，依次给定前 0 到 3 个正确答案，用逗号和空格分隔。
  每步都给全部四个候选独立计分，包括已给出的答案。Answer NLL 取答案 token 的平均负对数概率，分隔符只作上下文。
  `repeat_p_among_four` 是四个候选按整串概率归一化后，已给出答案所占的份额。
- `first_read` 取预测首 token 前的查询，`mean_read` 按预测位置平均。用该层实际查询和可见 K/V 重算注意力，
  对查询头取均值，分别累加原文线索、答案和固定前缀中此前给出的答案。梯子参与归一化，仅报总权重。
  `max_relative_error` 比较重算的加权 V 与原生注意力输出，取相对 L2 误差最大值。
- `comparisons` 按 D19 生成结果标记目标的丢失、救回、均命中和均未命中。`first_nll` 使用尚未给出答案的前缀，
  `answer_nll` 使用该目标对应的参考步骤。`common_read_layers` 只取两组在 prefill 结束和该步预测前
  都完整保留原文线索与答案的层。没有可比层时读取差异记为缺失。留存减少与读取减弱可能同时发生，
  这些观测不能单独证明生成错误的原因。

### D22-B 多目标检索与解码成本

直接读取 D19 全部 64 条原始 prompt 和归档的 checkpoint。Multivalue、Multiquery 各 32 条，
每题同卡运行 P3 和 D18，每种策略都实测 Greedy 和宽度为 2 的 Beam Search。四组沿用 D19 的
128K、K24、P2048、Recent 2048、span32、B′356 和 128 个生成 token 上限。

```bash
bash diag.sh --torchrun --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29622 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml \
  --d22b-from d19_p3_vs_d18_8b_k24_p2048_128k_64.jsonl \
  --out d22b_p3_vs_d18_greedy_vs_beam2_8b_k24_p2048_128k_64.jsonl
```

- 搜索每步按累计对数概率扩展两条路径，结束候选按生成 token 平均对数概率排序，长度惩罚系数为 1。
  计入实际生成的 EOS，排除 prompt。只给第一名计分，`runner_up` 供复查。每个目标在输出中出现即算一次命中。
- 主 JSONL 保留逐题输出、token ID、命中集合、`beam_vs_greedy` 和耗时显存。同名 `.summary.json`
  按任务及总体报告总召回、每题命中 0–4 个目标的分布、全中率、目标救回与退化、错误数字及重复次数。
  配对比较使用本轮实测，`d19_mismatches` 单列 Greedy 文本或生成长度与原归档不一致的题。
- 每种策略通常共用一次 prefill，若先运行的解码改变了已压缩的缓存，则重新 prefill。两条 Beam 路径
  串行前向，各自保存 Recent 尾部和待配对 token，遇到压缩更新时隔离可变缓存。策略和解码先后顺序交替。
- `decode.time_s` 从首 token 选择开始，到确定返回序列结束，包含搜索和分支缓存操作。CUDA 在计时前后同步，
  prefill 单独计时，文本转换不计时。`peak_bytes` 为本阶段 PyTorch 已分配显存峰值，`extra_bytes` 为该峰值减去
  阶段开始时的已分配量。汇总分别给出两者的逐题配对差值，并单列含 prefill 的全程最大峰值。

### D23 独立样本验证

沿用 D19 的 checkpoint 和 D22-B 的四组解码、计分与成本口径。`--d23-from` 依次读取 D19 JSONL 和
D13 的 128K P3 报告或目录，无需 D19 汇总文件。目录下若有多份同时包含两个任务的 RULER 报告，
逐份校验配置、checkpoint 和每个任务的 100 条 prompt，合并排除哈希。D19 另排除 64 条。

```bash
bash diag.sh --torchrun --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29623 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml \
  --d23-from d19_p3_vs_d18_8b_k24_p2048_128k_64.jsonl \
    /data/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k/evaluate/ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3/long128k \
  --seed 2301 --out d23_p3_vs_d18_greedy_vs_beam2_8b_k24_p2048_128k_64.jsonl
```

Multivalue 和 Multiquery 分别使用种子 2301、2302，各生成 32 条 128K 新题。遇到旧题或重复哈希就停止。
每卡运行 4 条 Multivalue 和 4 条 Multiquery，每题四组在同一卡上配对。主 JSONL 保存原始 prompt、哈希、种子和四组结果。
同名 `.summary.json` 记录排除数和重合数，按任务与总体汇总目标总召回、四目标全中率、救回与退化、
错误数字、重复次数、prefill 和解码时间、显存峰值与增量。新题没有 D19 的 Greedy 参照，不计算 `d19_mismatches`。

### D26 固定两条活跃路径的 P3 解码对照

读取 D23 原始 JSONL，按哈希核对 Multivalue、Multiquery 各 32 题和同一 checkpoint。
沿用 P3 的 128K、K24、B′356、P2048、`novelty_tok`、span32 和 2K Recent。
每题在同一张卡上实测两组，交替先后顺序。沿用 D22-B 的 prefill 复用和缓存隔离方式。

```bash
bash diag.sh --torchrun --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29626 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml \
  --d26-from d23_p3_vs_d18_greedy_vs_beam2_8b_k24_p2048_128k_64.jsonl \
  --out d26_p3_beam2_vs_anchored_beam2_8b_k24_p2048_128k_64.jsonl
```

- `P3.beam2` 运行标准 Beam 2。`P3.anchored_beam2` 用当前 Greedy 路径的 logits 取 argmax。
  若该延续落选，用它替换第二条活跃路径，保留累计对数概率最高的另一条。Greedy 生成 EOS 后进入完成候选排序，
  释放的槽位恢复常规搜索。两组均按含 EOS 的平均生成 token 对数概率选一条，最多 128 步，沿用原早停上界。
- `forced_steps` 记录干预步（从 1 开始，含补交的 EOS）。`greedy_complete` 为假时，搜索提前结束，
  只比对已走过的 Greedy 前缀。D23 归档输出仅供复现检查，汇总单列标准 Beam 与 Greedy 的不匹配题号。
- 同名 `.summary.json` 按任务及合计报告目标召回率、全中率、救回与退化、错误数字、重复及显存。
  `forwards` 逐路径累计实际单 token 解码前向，首 token 来自 prefill，每题每组最多 254 次。
  `prefill_runs` 与 `total_prefill_s` 按实际执行计，共用的 prefill 只计一次。两组分别报告解码耗时及配对差值。

### D28-B 追踪 P3 强制保留 Greedy 的代价

从完整 D26 JSONL 校验 64 个 prompt 的哈希、任务、配置和 checkpoint，按命中数变化选出 10 题改善、
6 题退化，另取 Multivalue #12、#30 作为错值对照。每题只做一次 prefill，重放同一套保留 Greedy 的 Beam 2。
标准 Beam 第一名直接读取 D26 的生成 token。样本按结果筛选，只用于解释路径变化。

```bash
bash diag.sh --torchrun --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29628 unused/niah_needle_trace.py \
  --config exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml \
  --d28b-from d26_p3_beam2_vs_anchored_beam2_8b_k24_p2048_128k_64.jsonl \
  --out d28b_p3_interventions_8b_k24_p2048_128k_18.jsonl
```

- 生成步从 1 开始。`interventions` 逐次记录受保护前缀、父路径累计对数概率和当前 token 条件对数概率。
  `live` 的 `cost` 为同一步被挤出路径减去 Greedy 路径的累计对数概率，单位为 nat。补交 `eos` 时没有活跃路径被挤出，
  `cost` 留空，`eos_cutoff_gap` 单列当步全局第二名与 EOS 的分差。
- `reference_path.first_missing_step` 追踪标准 Beam 获胜序列首次离开活跃及完成候选的步数。
  `direct_swap` 表示当步直接挤掉该前缀，`ordinary_prune` 表示强制干预前已落选。另列早停、完成候选被挤出和保留到最后的情况。
- `winner_ancestor` 和 `runner_up_ancestor` 按完整 token 前缀判断，可以同时为真。`first_absent_step` 为首次没有任何后代的步数。
  `targets` 每题每目标只记一次，按最终第一名相对标准第一名判定救回和退化。两名候选分别记录目标首次出现时及之前、
  属于该候选祖先的首次和末次干预。`new_wrong7` 对第一名新增的非目标七位数逐题去重，保留出现次数。
  前缀关系只表示关联，无法证明移除一次干预后的结果。
- 同名 `.summary.json` 按三组和总计汇总。两名候选、Greedy 路径、干预步或前向次数未复现 D26 的题保留明细，
  列入 `mismatches`，不计入汇总。代价按活跃置换次数统计，目标贡献按题和目标去重。

## P3 六组消融

六组均继承 [Full P3 全量评测](../exp/qwen8b-32k/eval_ulysses_p3_full.yaml)和真实分组 INT8 存储，显式保留 0 个 sink。本节 Full 指同样使用 0 个 sink 的历史 P3。
A1–A5 复用 Full 的 K12 CPT 权重，A6 仅换用原始 Qwen3-8B-Base 权重。
每组先跑 32K 完整主线及 1K–32K NIAH，主线不限样本数。随后依次跑 32K、64K、128K、256K、512K、1M，
逐档每任务上限 100 条。主线结果保存在各组的 `evaluate/<eval_tag>/`，长评结果在对应的 `long<长度>/` 子目录。

长评包含 RULER、BABILong、总 PPL、Books PPL、NIAH Turns、LongBench v2 和 InfiniteBench。
按已支持的长度，RULER SQuAD 跑到 128K，InfiniteBench 跑到 256K。主线已测的 32K Books PPL、Turns
和八项 NIAH 不重复运行，汇总 32K 时应同时读取主线和 `long32k/`。
表中 P 是精确池的 token 容量，每簇宽度 B′ 按六档长度排列，主线使用 32K 宽度。

| 配置 | K | P | B′ | 相对 Full 的改动 |
|---|---:|---:|---|---|
| Full | 24 | 2048 | 350 / 354 / 356 / 357 / 358 / 358 | P3，片段上限 32，自适应合并，共享顶层 |
| A1 `no_pool` | 24 | 0 | 376 / 373 / 371 / 370 / 369 / 369 | 关闭精确池，将释放的字节用于加宽摘要层 |
| A2 `single_cluster` | 1 | 2048 | 8400 / 8496 / 8544 / 8568 / 8592 / 8592 | 每层每个 KV 组只维护一个中心，保留 P3 和每层级的摘要槽总数 |
| A3 `fixed_pairs` | 24 | 2048 | 350 / 354 / 356 / 357 / 358 / 358 | 四行压成两行时固定按相邻的两对合并，尾部两行照常合并 |
| A4 `fixed_top` | 24 | 2048 | 350 / 354 / 356 / 357 / 358 / 358 | 顶层每簇最多占 B′ 行，满额后在该簇内合并按时间相邻且合计质量最小的一对 |
| A5 `single_stage` | 24 | 2048 | 350 / 354 / 356 / 357 / 358 / 358 | 只在第 0 层执行自适应压缩，后续私有层组成一个先进先出的摘要队列，共享顶层照常合并 |
| A6 Without CPT | 24 | 2048 | 350 / 354 / 356 / 357 / 358 / 358 | 不做继续预训练，直接用 Base 权重运行 Full P3 |

A1 按 Full P3 每档的阶梯与精确池实际字节数取最大整数宽度，主线和 32K 档均用 376。
A2 保持每层级总槽数 K × B′，减少了簇元数据。单中心也参与精确池新颖度打分，该对照衡量多簇机制的整体贡献。
A3–A5 沿用 Full 的分配形状和 `beta_adaptive_merge`、`shared_tier` 后端开关，用结果中的 `log_kv_ablation` 区分实际执行策略。

A5（Single-stage compression）保留精确池延迟回插、首次四进二和尾对合并。以 128K 为例，每簇第 0 层保留 356 个槽，
其余三个私有页合计 1,068 个摘要槽。队列满后最早进入的摘要原样转入每个 KV 组的 8,544 个共享槽。
主线和 32K 长评都只有两个私有层，A5 与 Full 的更新规则相同。64K 起可检验递归压缩的作用。
逐档核对 `cache_budget.persistent_cache_bytes` 和 `cache_budget.ladder_and_pool_bytes_per_layer`，A5 应与 Full 完全相等。

A6 在 YAML 中固定 Qwen3-8B-Base 的权重和 tokenizer 目录，忽略 `EVAL_CHECKPOINT_DIR` 和 `EVAL_TOKENIZER_DIR`。
该目录需包含转换好的 `lit_model.pth` 和 `tokenizer.json` 或 `tokenizer.model`，缺失时停止评测。
结果单独写入 `ckpt-logKV/qwen8b-base/evaluate/ulysses_base_a6_without_cpt/`。A6 与 Full 的
`log_kv_ablation` 均为 `none`，按权重路径和结果目录区分。两者差值衡量整套 CPT 对 P3 的影响。

```bash
bash eval.sh exp/qwen8b-32k/eval_ablation_a1_no_pool.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a2_single_cluster.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a3_fixed_pairs.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a4_fixed_top.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a5_single_stage.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a6_without_cpt.yaml
```

旧报告取自原 `…_p3` 和 `…_p3_full` 目录。当前 P3 Full 已启用 16 个 sink，不能用它补齐旧主线。
配对比较前核对 32K 重叠任务的样本范围。A4、A5 自动记录 JSON 的 `inference_metrics.top_tier`，Full 可通过 `LOGKV_TIER_STATS=1` 启用同一统计。
`requests` 计非空缓存重置次数。每次重置前，跨层、KV 组和簇累计全部簇数 `clusters`（含空簇），
其中顶层占用超过 B′ 的簇数为 `over_quota`，两者相除得到 `over_quota_ratio`。该比例只反映请求结束时的占用。
`insertions` 和 `merges` 分别累计整个请求中的顶层插入行数和合并次数。每次合并释放一行，
因此合并次数等于插入行数减去最终占用行数。A4 的超额比例应为零，若合并次数也为零，该档没有触发配额限制。

## P3 延迟合并消融（128K）

两组复用 Full P3 的 K12 CPT 权重和 128K 全部长评任务，每任务最多 100 条，默认跳过 32K 主线。
K=24、P=2048、B′=356。以下阈值按每个 KV 组内单簇累计归档的 token 数计算，不含近期窗口和 P3 精确池中的 token。
两组前期都按整页合并。归档数首次超过 1,424 时，四个私有页已满，最老两页的 712 个单 token 槽压成 356 个摘要槽，腾出一页。

- `deferred_flat` 在归档数超过 2,492 后沿用 A5。第 0 层将超额行数向上取偶，合并相应数量的最老行。一级摘要按先进先出顺序溢出到共享顶层，私有页内不再递归合并。
- `deferred_hierarchical` 继续按整页合并，优先选取最浅可配对深度中最老的两页。归档数超过 5,340 时，首次将最老的整页转入共享顶层。

两组均记录 `inference_metrics.top_tier`，结果分别写入 `evaluate/ulysses_k12_checkpoint_<模式>/long128k/`。

```bash
bash eval.sh exp/qwen8b-32k/eval_ablation_deferred_flat.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_deferred_hierarchical.yaml
```

## P3 按需压缩与摘要读取消融（128K）

三组默认只跑 128K 的 13 个 RULER 任务和 `niah_turns_128k`，每任务最多 100 条。均继承 P3 的 K12 CPT 权重、K=24、P=2048、
B′=356 和真实 INT8 存储。与已有结果配对时，用 `EVAL_CHECKPOINT_DIR` 指向同一个权重目录或训练步。

| `log_kv_ablation` | 对照 | 改动 |
|---|---|---|
| `on_demand_flat` | Deferred Flat、A5 | 每簇先填满 1,424 个私有槽。一级摘要队列未满时，溢出 e 行只将最老的 2e 个未合并行用 Beta 压成 e 行。队列达到 1,068 行后沿用 A5，最老的一级摘要依次转入共享顶层。 |
| `no_log` | 历史 Full P3（0 sink） | 保留所有有效行，注意力打分去掉 `log(w)`。写入与合并仍使用真实质量。 |
| `exact_only` | 历史 Full P3、No Log（均为 0 sink） | 注意力只读取梯级中质量为 1 的行、精确池、近期窗口和当前因果块。包括自适应切分留在上层的单 token 行。 |

按需策略中的“最老”按各自归档队列的顺序判断。迟到的 token 只在 L0 内按位置重排，已生成的摘要保留原队列顺序。
例如，单簇归档 2,136 行后再进 48 行，按需策略把 96 行合成 48 行，私有区共 760 个一级摘要和
664 个未合并行。Beta 可将四行切分成 2+2、1+3 或 3+1。两种读取消融从 prefill 到 decode 全程生效，
后续层的 K/V 和归档决策可能随注意力输出变化。三组均记录 `inference_metrics.top_tier`，
输出分别位于 `evaluate/ulysses_k12_checkpoint_<模式>/long128k/`。
完整结果默认写入 `eval_results_<时间戳>.json`，同目录同秒写入可能重名。
在命令前加 `EVAL_RESULT_BASENAME=trial1.json` 可将两阶段结果分别保存为
`trial1_long_tasks_<时间戳>.json`（Turns）和 `trial1_ruler_<时间戳>.json`（RULER）。

```bash
bash eval.sh exp/qwen8b-32k/eval_ablation_on_demand_flat.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_no_log.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_exact_only.yaml
```

## P3 扁平合并与 No Log 组合消融（128K）

下列配置沿用 P3 的 K12 CPT 权重和上述 128K 预算，每组只跑 13 个 RULER 任务和 `niah_turns_128k`。
`log_kv_ablation` 选择写入策略，`log_kv_no_log: true` 在预填充和解码时去掉注意力的 `log(w)` 偏置。
所有有效摘要仍参与注意力，合并仍按真实质量加权。旧的 `log_kv_ablation: no_log` 仍表示原版 P3 关闭该偏置。

```bash
bash eval.sh exp/qwen8b-32k/eval_ablation_deferred_flat_no_log.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a5_single_stage_no_log.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_on_demand_flat_no_log.yaml
```

分别与去掉文件名中 `_no_log` 的同结构对照比较，保持 checkpoint 步数和样本相同。
结果写入各自的 `evaluate/ulysses_k12_checkpoint_<结构>_no_log/long128k/` 目录，
其中 `<结构>` 依次为 `deferred_flat`、`a5_single_stage`、`on_demand_flat`。

## P3 摘要质量与注意力消融

三组沿用 P3 的 K12 CPT、K24、P2048 和原始分层合并。预填充和解码均按每行实际代表的 token 数
`w` 调整注意力。写入、合并和位置统计仍使用真实质量。三组均与历史 0 sink P3 比较，用 `EVAL_CHECKPOINT_DIR` 固定同一权重目录或训练步。

| `log_kv_ablation` | `w=1` | `w=2,3` | `w≥4` |
|---|---|---|---|
| `large_no_log` | 无偏置 | `log(w)` | 保留，无偏置 |
| `large_mask` | 无偏置 | `log(w)` | 屏蔽 |
| `soft_log` | 无偏置 | `0.5 log(w)` | `0.5 log(w)` |

各组跳过短任务主线，按长度评测 RULER、BABILong、总 PPL、Books PPL、Turns 和 LongBench v2。
InfiniteBench 跑到 256K，RULER SQuAD 跑到 128K。32K、128K、256K、1M 的 B′ 依次为 350、356、357、358。
结果写入 `evaluate/ulysses_k12_checkpoint_<模式>/long<长度>/`。

`eval_ablation_dh_exact_first.yaml` 和 `eval_ablation_dh_exact_first_no_log_full.yaml` 均在 P2048 内固定前 16 个 token，输出标签追加 `_sink16`。
两者都使用 `dh_exact_first_on_demand`，优先借共享页保留原始行。只有最新两个私有页中的原始行必须合并时，才按需腾出空间。
设该页对已有 m 行一级摘要，待写入 n 行，取 x = min(n, B′ − m)。将剩余原始行中最老的 2x 行用 Beta 合成 x 行，再写入 x 行新数据。一级摘要凑满一页后恢复原有整页递归。
两者均记录 `inference_metrics.top_tier`。No Log 仅去掉读取时的 `log(w)` 偏置。

旧 128K `eval_ablation_dh_exact_first_no_log.yaml` 和整页合并的 DH Soft Log、Capped Log 均保留 0 个 sink，需与历史 0 sink DH Exact First 比较。
上述两个 16 sink 入口及 `eval_ablation_soft_log.yaml`、`eval_ablation_dh_exact_first_soft_log.yaml` 和
`eval_ablation_dh_exact_first_capped_log_full.yaml` 默认依次跑 32K、128K、256K、1M，每档每个子任务最多 100 条。
LongBench v2 按 20 个子任务分别计数，每档共评测 503 题。
两类 PPL 各取最多 100 篇符合长度要求的文档。

`large_no_log` 和 `large_mask` 仍跑四档，默认不传 `--limit`。1M RULER 每任务 500 条，Turns 每档 100 条。若显式指定
`RULER_DATASET_CACHE_DIR`，需准备对应数量的缓存。两类 PPL 使用所挂载数据中符合原长度要求的全部文档，
1M 档要求文档至少有 1,048,576 个 token。全量 PPL 在各节点的临时目录下缓存 Arrow 数据，需预留写入空间。
与旧的 100 条结果对比前需对齐样本范围。Large Mask 会排除部分历史，只适用于常规评测，
不支持要求所有历史 token 连续覆盖的 oracle 诊断统计。

```bash
(
    unset LIMIT LONG_EVAL_LIMIT RULER_LONG_SAMPLES LONG_PPL_DOCS EVAL_MAIN EVAL_LENGTHS EVAL_SUITES MAIN_ONLY NIAH_ONLY
    for mode in large_no_log large_mask soft_log; do
        bash eval.sh "exp/qwen8b-32k/eval_ablation_${mode}.yaml" || exit $?
    done
)
```

## DH Exact First 全层按需合并

四个全层入口默认评测 128K、256K、1M，继承 K12 CPT、K24 路由、P2048（含 16 个 sink）、
各档 KV 预算和样本上限。以下命令加入 32K 长任务，跳过主评测。比较时用 `EVAL_CHECKPOINT_DIR` 固定同一训练步。

```bash
# 正常版、No Log、Soft Log、Capped Log（τ=4）
EVAL_MAIN=0 EVAL_LENGTHS=32k,128k,256k,1m bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand.yaml
EVAL_MAIN=0 EVAL_LENGTHS=32k,128k,256k,1m bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand_no_log.yaml
EVAL_MAIN=0 EVAL_LENGTHS=32k,128k,256k,1m bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand_soft_log.yaml
EVAL_MAIN=0 EVAL_LENGTHS=32k,128k,256k,1m bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand_capped_log.yaml
# 对照，仅最近两个私有页按需
EVAL_MAIN=0 EVAL_LENGTHS=32k,128k,256k,1m bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first.yaml
```

全层版本和对照都先借空闲共享页。全层版本 `dh_exact_first_all_on_demand` 在私有页和本簇借用页中，
从最浅可配对深度选最老的两页。每次只处理本次写入的缺口 x，最多完成当前页对的剩余合并。
Beta 把最老的 2x 行合成 x 行，后续行前移，给新行腾出 x 个槽位。页对完成后再选下一对。
无法配对时，按缺口将最老的私有行送入共享顶层，沿用顶层的同簇相邻合并规则。

四组只改变预填充和解码的注意力偏置，依次为 `log(w)`、`0`、`0.5 log(w)` 和 `log(min(w, 4))`。
合并与位置统计仍用真实质量。固定写入相同的 K/V 时，四组产生相同的缓存。模型前向中，读出差异可能改变后续层的 K/V 和路由。

四组分别写入 `evaluate/ulysses_k12_checkpoint_dh_exact_first_all_on_demand<后缀>_sink16/long<长度>/`。
正常版后缀为空，其余依次为 `_no_log`、`_soft_log` 和 `_capped_log_tau4`。
对照仍写入 `evaluate/ulysses_k12_checkpoint_dh_exact_first_sink16/long<长度>/`。

### 128K 全层按需 DH w/o CPT

该入口固定使用 A6 的 Qwen3-8B-Base 权重和分词器，忽略 `EVAL_CHECKPOINT_DIR` 和 `EVAL_TOKENIZER_DIR`。
与全层按需标准版的 128K 结果配对比较，保留 `log(w)`、K24、B′=356、P2048（含 16 个 sink）和每个子任务 100 条的上限。
只运行 128K 长任务和 RULER，结果写入 `ckpt-logKV/qwen8b-base/evaluate/ulysses_base_dh_exact_first_all_on_demand_without_cpt_sink16/long128k/`。

```bash
EVAL_MAIN=0 EVAL_LENGTHS=128k bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand_without_cpt.yaml
```

## 常驻 KV 字节压缩率

每档评测在分配缓存后计算一次。分子 (C) 是单设备上所有层实际注册的缓存 buffer 字节数，
含预分配槽位、近期窗口、量化 scale 和路由元数据，按底层 storage 去重。分母 (D) 是同一模型、
batch 和激活精度下，无滑窗 Full KV 在同一评测窗口需要的 K、V 字节数。长文本评测的窗口为标称长度
加 1024 个位置。权重、共享 RoPE 表和临时工作区单独计量。

终端打印每设备的三个比例，结果 JSON 的 `cache_budget` 保存比例和计算依据。

| `cache_budget` 字段 | 定义 |
|---|---|
| `kv_byte_retention_ratio` | `C / D`，保留比例 |
| `kv_byte_saving_ratio` | `1 - C / D`，节省比例，缓存大于 Full KV 时为负 |
| `kv_byte_compression_factor` | `D / C`，压缩倍数 |
| `persistent_cache_bytes` | `C`，实际注册缓存字节 |
| `dense_persistent_cache_bytes` | `D`，同窗口 Full KV 字节 |
| `dense_reference_window_tokens` | Full KV 参考窗口的 token 数 |
| `classic_reference_bytes_per_layer` | 旧阶梯折算的逐层参考额度，包含旧 pack 折算额 |
| `group_metadata_reserve_bytes_per_layer` | 历史分组精确池的额外额度，当前统一位置池为 0 |
| `expanded_budget_per_layer` | 上述两项之和，当前三组候选使用同一逐长度上限 |
| `simulated_persistent_bytes_per_layer` | 阶梯与精确池按目标 int8 布局计算的逻辑字节 |

## 训练与推理速度

沿用 [README 的训练与评测命令](../README.md#运行入口) 即可采集当前方法指标，无需额外开关。
采集指标不会自动运行 Full KV 对照；比较相对速度仍需同条件下的对照结果。

训练每个 optimizer step 输出实际 token 数对应的全局及平均每卡 tokens/s，以及全局 samples/s、
单步耗时、本次运行累计的有效 step 耗时与累计吞吐；CUDA 峰值显存取所有 rank 中的最大值。
指标写入 TensorBoard（启用时）和 `save_path/training_metrics.jsonl`，后者续训时追加，
`run_start_step` 标记本次启动的起点，`train/run_*` 仅累计本次运行。
token 数覆盖该步全部梯度累积 micro-batch；全局吞吐为各 rank 实际 token 数之和除以最慢
rank 的耗时，平均每卡值再除以卡数。计时同步 GPU，包含取数据、前向、反向和 optimizer，
排除步间日志、checkpoint 和统计汇总；只计完成的 optimizer step。原有各阶段 host 计时
仍只是 CPU 墙钟范围，详细 CUDA 阶段采样仍由 `log_kv_profile_steps` 控制。

启用 `smoke_memory_log` 后，`train/container_host_sampled_run_peak_bytes` 是本次训练每秒读取的
cgroup 主机内存最大值，采样从 Fabric 启动后覆盖到最后一步结束。`train/container_host_peak_bytes`
优先记录内核的 cgroup 历史峰值，其中可能包含同一 Notebook 的之前运行。

推理 JSON 的 `inference_metrics` 和 `*.inference_metrics.xlsx` 保存全部 rank 的明细与汇总：

| 字段 | 口径 |
|---|---|
| `ttft_ms` / `avg_ttft_ms` | 从生成计算开始到首个 token 就绪，含 prefill 和首次采样 |
| `prefill_tokens_per_sec` | 截断后 prompt token 数 / prefill 秒数 |
| `decode_tokens_per_sec` / `decode_ms_per_token` | 首 token 之后的生成速度 / 每 token 耗时 |
| `gen_tokens_per_sec` | 全部生成 token 数 / prefill 与 decode 总秒数 |
| `forward_tokens_per_sec` | 选择题、PPL 的模型输入 token 数 / forward 秒数 |
| `peak_memory_allocated_bytes` / `peak_memory_reserved_bytes` | 每次调用的 CUDA 已分配 / 保留显存峰值 |
| `inference_mlp_chunk_size` | 推理 norm/MLP/残差计算的 token 块大小，0 为整段；记录于 JSON 顶层、`inference_metrics` 和 XLSX 的 `speed_summary` |
| `prompt_len` | 普通生成实际进入模型的 prompt token 数；多轮生成按下文的增量前缀口径 |
| `original_prompt_len` | 普通生成截断前的完整 prompt token 数，包含任务说明和示例 |
| `truncated_prompt_tokens` | 普通生成从 prompt 开头截去的 token 数；与 `prompt_len` 之和为 `original_prompt_len` |

生成计数包含 EOS；只生成一个 token 时没有 decode，相关吞吐和每 token 耗时为 null。
推理计时排除分词、cache 初始化/重置、压缩率统计、评分后处理和文件写入。汇总采用
`Σtokens / Σ阶段秒数`，是汇集各卡请求的**单设备有效吞吐**，不代表集群并行吞吐；
汇总中的秒数也是各请求耗时之和。按 prompt 长度分桶使用相同口径。
单卡 LogKV 选择题评分默认在同题干的单 token 选项间共享前向。`LOGKV_EVAL_SHARED_PREFILL=0` 恢复逐选项前向。
评分记录的 `scored_continuations` 表示本次前向评分的选项数，耗时和输入 token 只记一次。
日志中的 `Loglikelihood wall time` 包含分词、评分和跨卡结果汇总，可用于相同输入的 A/B 对照。
显存峰值包含驻留权重、cache 和临时张量，不等于 KV 大小；它是 PyTorch allocator
口径，不含 CUDA context 等外部分配，CPU 运行记为 null。

评测默认使用 2048-token 的 norm/MLP/残差分块，`LOGKV_EVAL_MLP_CHUNK` 可覆盖，0 恢复整段计算；
也可通过 `config_overrides.inference_mlp_chunk_size` 设置，环境变量优先。只在 eval 且无梯度时启用，
不拆分注意力或改变 KV 策略；线性层 GEMM 形状改变可能产生浮点舍入差异。
该执行设置会影响速度和激活峰值，比较 Dense 与 LogKV 时应保持一致，并保留结果中的实际块大小。

多轮 `niah_turns_*` 共用一份 cache，每轮答案单独写入一条完整的生成统计；汇总的
`requests` 和 `avg_ttft_ms` 按答案轮次计数。明细用相同的 `rank`、`sample_id` 关联同一
会话，`turn_index` 从 1 开始，`context_len` 是截断后的共享上下文长度。每轮
`prompt_len` 只计本轮实际送入模型的前缀：首轮为共享上下文加问题，后续轮为上一答案
尚未前向的末 token 加当前问题，按长度分桶也使用此长度。每轮首 token 计入 prefill，
其余生成 token 计入 decode；文本解码与轮间统计不计时。

默认保留首次调用/首步，因此初始化、编译预热可能抬高首条耗时；对比稳定速度时可从
明细选取相同长度、预热后的记录。边界同步和跨卡统计有少量开销，不逐 decode token
增加同步，不自动执行额外训练或评测。

### 全层按需合并的推理 A/B 验证

以下开关默认关闭。用 `LOGKV_EVAL_FAST=1 bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand.yaml`
请求下列六项优化。单项也可独立设为 `1`，显式设为 `0` 会覆盖组合开关。仅在满足相应执行条件时生效。

| 环境变量 | 适用路径与作用 |
|---|---|
| `LOGKV_EVAL_SHARED_POS` | 单卡语义缓存共用连续位置检查，各层仍核对已提交和待提交长度 |
| `LOGKV_PREFILL_PAGE_PLAN` | INT8 的 post-RoPE 预填打包只传页范围，保留原顺序和补齐宽度 |
| `LOGKV_ALPHA_PREFETCH_K_ONLY` | 仅在 `novelty_tok` 预取打分时省去旧 V 的解码与拼接 |
| `LOGKV_FUSED_LADDER_READ` | 全层按需合并的私有页读取融合 INT8 取行与反量化 |
| `LOGKV_FUSED_LADDER_MOVE` | 私有页搬移先暂存再写回元数据与量化尺度，允许源和目标重叠 |
| `LOGKV_DECODE_GQA` | 单 token 分段解码中，同一 KV 组的四个查询头共用一次读取 |

`LOGKV_COMPACT_RECENT=1` 单独启用单窗口存储。仅适用于 `dh_exact_first_all_on_demand` 的实际 INT8 缓存、
整窗刷出且未开启路由重叠时。该设置保留逻辑窗口，改变常驻字节。等字节速度对照时两组均关闭，
单测显存时重新核对 `cache_budget.persistent_cache_bytes`。

两组都设 `LOGKV_EVAL_TOKEN_HASH=1` 时，普通生成在计时和峰值采集后，按小端 int64 token ID 序列计算 SHA-256。
JSON 的 `inference_metrics.generate_until` 逐条增加 `prompt_token_sha256`（截断后）和
`generated_token_sha256`（含实际生成的 EOS，文本停止词裁剪前）。
`inference_metrics.requested_logkv_optimizations` 记录请求开启的选项，无法据此判断算子是否实际执行。
同一权重、输入和生成设置下先按样本核对两项摘要，再比较预热后的速度。生成一致只覆盖这些样本，
GPU 数值一致性还需运行相应的 CUDA 测试。

### 64K 算子和 flush 对照

`bash eval_64k_fast.sh --tune-parallel` 同时启动三组，GPU 5 跑 `fast`，GPU 6 跑 `kernels`，GPU 7 跑 `flush4k`。
各组独立使用一张卡，每次仅推理一条请求，使用同一检查点和 13 个 RULER 任务。每任务默认 2 题，
追加整数可指定 2–100 题，例如 `bash eval_64k_fast.sh --tune-parallel 8`。
并行结果写入 `efficiency/64k/logkv_ab/tune_parallel_n<题数>/`，各组日志为 `<组名>.log`，
数据为 `<组名>/long64k/niah/eval_results.json`。重复运行覆盖同一目录，三组都成功才汇总。

`bash eval_64k_fast.sh --tune` 保留 GPU 0 串行对照，写入 `efficiency/64k/logkv_ab/tune_n<题数>/`。
并行适合快速筛查。不同卡的负载和共享 CPU 资源可能影响计时，正式报告前建议用串行模式复核。
无参数和 `--with-ref` 仍使用原来的 2K 对照，严格核对生成 token。

| 组名 | 运行设置 | 近期窗口 / flush / 预填块 | 物理存储 |
|---|---|---|---|
| `fast` | 前述六项优化 | 2048 / 2048 / 2048 | 双窗口 |
| `kernels` | fast 加下述三项 Triton 算子 | 2048 / 2048 / 2048 | 双窗口 |
| `flush4k` | kernels 加 `LOGKV_COMPACT_RECENT=1` | 4096 / 4096 / 4096 | 单窗口 |

三项新开关均默认关闭，`LOGKV_EVAL_FAST=1` 不会启用它们。
`LOGKV_DIRECT_PAGE_PACK` 按页直接将 INT8 梯子写入原 Flash 输入，保留顺序、质量偏置和补齐宽度。
`LOGKV_FUSED_LADDER_STORE` 复用 PyTorch 计算的 FP32 尺度，融合私有页的量化和分散写回。
`LOGKV_FUSED_DECODE_REDUCE` 对单 token 的 32 个查询头、8 个 KV 组、128 维分段结果做 FP32 归约，
浮点求和顺序可能变化。`inference_metrics.launched_logkv_kernels` 记录本次至少发射过一次的实验算子。
脚本核对三项是否实际发射，不能据此推断每次调用都走了该路径。

三组固定精确池 2048、sink 16、每页 354 行，核对 36 层常驻缓存均为 3,984,536,448 字节。
4K 同时改变精确可见范围、路由更新时机和预填块大小，可能改变入池内容和得分。它在相同常驻预算下
增大了预填工作区，仍需单独报告实测峰值。每个任务的第 0 题用于预热，其余题统计速度和峰值。
脚本同时给出全部计时请求的解码速度比，以及生成 token 完全相同且有解码步骤的子集上的速度比。

质量对照含预热题，逐题核对任务、文档、实际输入 token 和目标答案，比较 65536 长度得分。
`Mean13` 为 13 项等权均值，`Score_up` 和 `Score_down` 按逐题分数升降计数，包含部分得分变化。
生成 token 变化与得分升降分别统计。每任务 2 题只能用来筛查，无法证明精度无损。

### 256K 六组推理效率对照

在 LogKV 仓库根目录运行 `bash eval_64k_fast.sh --compare-256k` 可启动全部六组。
若已有前五组结果，运行 `bash eval_64k_fast.sh --h2o-256k` 只在 GPU 5 补跑 H2O。
该命令保留前五组的日志、预算和结果。前五组已完成时自动核对并汇总六组，否则先打印 H2O 单组指标。

脚本从 `/data/lihourun/baselineForLogKV` 下的 `chunkKV`、`KVzip` 和 `H2O` 目录调用原生 `majob.sh`。
可用 `BASELINE_ROOT` 指定共同的父目录。补跑只需 H2O 分支，其 8B 入口须支持 `EVAL_OVERWRITE=1`。
该模式按 YAML 选择权重和分词器，忽略终端中已有的 `EVAL_CHECKPOINT_DIR` 和 `EVAL_TOKENIZER_DIR`。
汇总会打印实际使用的 Base 和 CPT 检查点路径。

| GPU | 组名 | 权重 | 36 层常驻 KV 预期字节数 |
|---|---|---|---:|
| 0 | `fullkv` | Qwen3-8B-Base | 38,805,700,608 |
| 1 | `chunkkv` | Qwen3-8B-Base | 5,474,949,408 |
| 2 | `kvzip` | Qwen3-8B-Base | 5,474,746,368 |
| 3 | `kernels` | LogKV CPT，2K 双窗口 | 5,475,040,128 |
| 4 | `flush4k` | 同一 LogKV CPT，4K 单窗口 | 5,475,040,128 |
| 5 | `h2o` | Qwen3-8B-Base | 5,474,737,152 |

六组并行，每卡每次处理一条请求，窗口为 262144 + 1024，YaRN 倍率为 8，MLP 分块为 2048。
两个 LogKV 组使用 `dh_exact_first_all_on_demand`，每页 357 行，精确池 2048，sink 16。
ChunkKV 按该字节预算分配整槽，每槽含位置索引。KVzip 和 H2O 使用各自原生的 5,474,874,240 字节上限。
H2O 用 `configs/h2o_8b.yaml` 的 `query_agnostic` 协议，每层每个 KV 头保留 34,808 个文档槽，
并为预填和后缀共用 2,048 个追加槽。汇总中的 `KV_GiB` 取各组 JSON 的实际常驻分配，H2O 包含
36 层、8 个 KV 头共 40,098,816 字节的 FP32 累计分数。

256K 的 RULER 共 12 项，含 VT 和 HotpotQA，排除 SQuAD。每项 2 题，第 0 题只用于预热和评分。
速度和峰值取其余 12 个请求，`Mean12` 按全部 24 题计算。跨组核对题号、提示文本哈希、目标答案哈希
和输入长度，FullKV 与两个 LogKV 组还核对输入 token 哈希。逐题生成变化和相同输出下的解码加速比
仅比较 `kernels` 与 `flush4k`。小样本得分仅供筛查。

日志和结果固定写入 `/home/ma-user/work/bucket-pangu-green/lihourun/efficiency/256k/compare_n2/`。
重复运行覆盖相应组的同名结果，请勿同时启动两轮 H2O。用 `bash eval_64k_fast.sh --report-256k`
重新核对并打印汇总，无需启动模型。旧五组报告仍可读取。若只有 H2O 失败，查看 `h2o.log` 后
可用 `--h2o-256k` 单独重试，脚本不会采用上次遗留的 H2O 结果。

## BABILong 32K 回答前缀诊断

在仓库根目录运行 [独立诊断](../unused/babilong_prefix.py)。每张可见 GPU 默认加载一份原始
Qwen3-8B-Base，使用完整 KV，分担 QA1 和 QA2 各 100 题（每个任务的 `doc_id` 为 0–99）。

```bash
bash diag.sh --torchrun --standalone --nproc-per-node=gpu -m unused.babilong_prefix
```

在命令末尾加 `--model Qwen3-8B`，从 Base 同级的 `Qwen3-8B/` 读取已转换的 `lit_model.pth`
和配套 tokenizer。两轮都用纯文本，不套用聊天模板。另加 `--compare-base` 并指定上轮 Base JSON
的文件名或绝对路径，可复用报告逐题配对，无需重跑 Base。文件名相对于 Base 的诊断目录解析。

保留原任务的两条例子、正文和问题，按示例格式在问题后追加一个空格和回答前缀。
QA1 追加 `The most recent location of {person} is`，QA2 追加 `The {item} is in the`。
人名和物品名来自问题。输入超出原评测窗口时停止，禁止截断。每题只取前缀后第一个位置的 logits。

| 指标 | 计算方法 |
| --- | --- |
| `free_acc` | 全词表概率最高的 token 等于正确地点 token 的题目比例 |
| `p_location` | 对每题按全词表做 softmax，求六个地点的概率和，再对题目取均值 |
| `candidate_acc` | 正确地点在六个地点中排名第一的题目比例。另存平均名次 `mean_gold_rank` 和第 1–6 名的题数 `rank_counts` |

六个地点是 bathroom、bedroom、garden、hallway、kitchen 和 office，均带一个前导空格，分别编码成一个
token。同分取 token ID 较小者。三个指标均为 0–1 的小数，分别汇总 QA1、QA2 和全部 200 题。
原 BABILong 评测在最多 16 个生成 token 中做忽略大小写的子串匹配，不能将两种分数的差值直接归因于前缀。

结果写入 [Base 配置](../exp/qwen8b-32k/dense_niah_base.yaml) 的 `output_path` 下
`diagnostics/babilong_prefix_32k/prefix_*.json`，包含逐题原始及加前缀后的输入哈希、首选 token、
六个地点的概率和正确地点名次。诊断不参与原评测的结果汇总或续跑判断。
Qwen3-8B 后训练版使用同级的 `qwen3_8b_posttrained_dense_eval/diagnostics/babilong_prefix_32k/`。
配对时核对地点 token ID、题号、答案、两种提示的哈希和输入 token 数。报告的 `paired_vs_base`
按任务及总体列出两种准确率的错转对、对转错和净增题数，分任务保留对应题号。
`p_location_delta` 为后训练版减 Base 的平均地点概率差。

## NIAH 任务分数

RULER 的 `niah_*` 任务（含 [`eval_tasks/niah_multi/`](../eval_tasks/niah_multi/) 的多针任务）按请求长度
给分，结果键为长度字符串（如 `32768,none`）：

```text
样本分数 = 输出中出现的参考答案数 / 参考答案数      （转小写后按子串匹配）
长度分数 = 同一 max_length 的样本分数均值
```

- 只计召回、不罚多答：输出多列数字不扣分，含干扰针的 `niah_multikey_*` 需结合样本输出判断。
- RULER 给每条样本补一个 `4096` 键；没有 4096 长度的样本时该值为 `-1`，不是分数。
- `max_length` 是请求长度，样本实际长度在 `length` 字段（prompt token 数加生成预留）。essay 草堆不足时
  `length` 明显短于 `max_length`；多针任务放不下全部针的长度被跳过。两种情况都会告警。

512K/1M 的 RULER 扩展样本另有 `logkv_ruler_protocol`（捞针和逐轮问为 `extended-niah-fit-v1`，
VT 为 `extended-vt-fit-v1`，CWE 为 `extended-cwe-nvidia-v1`，FWE 为 `extended-fwe-fit-v1`，
HotpotQA 为 `extended-qa-fit-v1`）和
`logkv_haystack_repeats`：前者标识扩展协议，后者表示背景词序列重复次数（非 essay 任务为 1）。
`length` 沿用生成器的实际长度口径（包括生成预留），`max_length` 是请求的长度预算；
背景循环发生在插针之前，完整协议与样本数规则见 [512K/1M 说明](eval-512k-1m.md)。

## 长上下文推理专项（Reasoning，论文候选）

这是用已有分项离线计算的分析指标。主实验及表格尚未定稿，评测器和
[汇总脚本](../unused/parse_lmeval_table.py) 不新增输出列。该组合由本文定义，
不属于 RULER 或 LongBench v2 的官方分数。

对每个方法、检查点和窗口分别取数。`<L>` 为 `32k`、`64k`、`128k`、`256k`、`512k` 或 `1m`。

| 记号 | 现有汇总列 | 任务与评分 | 完整评测题数 |
|---|---|---|---|
| H | `ruler_qa_hotpot_<L>` | HotpotQA 跨文档问答，生成结果包含参考答案即命中，忽略大小写 | 项目默认 100 |
| G | `longbench2_graph_<L>` | 知识图谱多实体关系推断 | 15 |
| D | `longbench2_detective_<L>` | 综合侦探小说中的线索作答 | 22 |
| E | `longbench2_event_order_<L>` | 恢复四个事件的先后顺序 | 20 |

[LongBench v2](https://arxiv.org/html/2412.15204v1) 的 G、D、E 均按
[四个选项的似然](../eval_tasks/longbench2/_longbench_common_yaml) 计准确率，先在 57 题内按题数加权，
再与 H 等权，避免两套评测的样本数量决定其相对权重。四项统一为百分制，使用未取整分数或原始命中数。

```text
Reasoning = 0.5 × H + 0.5 × (15 × G + 22 × D + 20 × E) / 57
```

- 逐项核对有效题数、样本和协议。缺项、截短试跑或不同方法题目不齐时留空，不能填零或重新分配权重。
  512K、1M 的 H 使用上文的扩展协议。LongBench v2 六档使用同一批题，超窗时从左侧截断，
  横轴表示窗口预算，不能据此认定每题都跨越标称长度。
- 保留四项明细。H 已包含在六档共有的 RULER 12 项中，G、D、E 已包含在 LongBench v2 全部 503 题中。
  若并列报告，注明交集，不再对专项和两个套件分数求总平均。
- 该分数只检查最终答案，无法验证中间推理步骤或持续状态更新。
  [RULER](https://arxiv.org/html/2404.06654v1) 的变量追踪在当前配置下是单链、四次传递，
  只按五个变量名的命中比例计分，单列作追踪诊断。CWE、FWE 属于聚合，捞针属于检索，均不计入本专项。

## 输出文件与可追溯性

| 产物 | 内容与限制 |
|---|---|
| `save_path/training_metrics.jsonl` | rank 0 追加写入；记录 step、启动起点、时间、world size、阶段计时与吞吐。`train/run_time_s` 是有效 step 耗时之和，不含启动、步间日志或保存耗时 |
| 评测结果 JSON | `cache_budget`、`inference_metrics` 与任务结果；速度明细分为 `generate_until` 和 `loglikelihood`，后者还包含 rolling PPL 调用 |
| `*.inference_metrics.xlsx` | `speed_summary`；有相应请求时另写 `generate_until`、`gen_by_bucket`、`loglikelihood` |

XLSX 导出依赖 pandas 和可用的 Excel writer；导出失败会告警，不能假定每次都有该文件。
完整速度明细也在 JSON 中。以上文件在本次评测输出路径下生成，不覆盖解释旧文件的需要。

每次比较至少保留代码提交与未提交差异、解析后的 YAML、实际 checkpoint、任务/样本、
截断后长度、生成设置、设备/卡数/精度、预热规则和输出文件路径。
训练日志中的 token 计数是输入张量元素数，不是单独统计的非 padding 或有效 loss token；
`samples` 是各 micro-batch 样本数之和。选择题多个选项和 PPL 多个窗口不能视为独立文档数。

## 常驻缓存与运行峰值

`cache_budget` 的常驻字节用于同预算 baseline。SWA 的 `swa_window_size=0` 按此对齐。
[同预算 SWA 配置](swa-niah-comparison.md)

CUDA allocator 峰值还包含评测时驻留的权重与临时张量。Alpha 内部预算另计最大可复用的 pack
容量。[精确池预算](alpha-logkv.md#同预算与复杂度)

## 新旧结果的区别

历史结果中的 `kv_compression` 和 `*.kv_compression.csv` 采用请求结束时的有效槽位口径。

旧版本 `decode_ms_per_token` 曾把 prefill 算入总生成耗时；当前定义已改为
`1000 × decode_time_s / decode_tokens`，其中 `decode_tokens=generated_tokens−1`。
不能仅凭列名拼接历史表：应根据代码版本及阶段字段判断，无法确认时保留为旧口径，
不能凭总耗时反推出独立 decode 时间。

当前 JSON 显式保存 `timing_scope`、`throughput_scope`、`memory_scope`。跨 rank 的推理
`Σtokens / Σrequest_seconds` 不代表并行执行的端到端 wall-clock 吞吐；训练全局吞吐则
使用各 rank token 总数除以最慢 rank 的 step 耗时，两者不能直接横比。

底层流式 `generate_fn(timing=...)` 的计时会包含消费者在两次取 token 之间的停顿；
`eval.py` 连续消费生成器。交互输出、网络流式服务或 `LLM.benchmark()` 的数字不能直接
视为相同计时边界。普通生成请求按 EOS 或长度上限完成解码，评分文本截到最先出现的非空
`until` 字符串之前。吞吐与耗时统计包含实际生成的全部 token。

汇总表的 `truthfulqa_gen` 单项保留原始 ROUGE-1 F1（0–100），计算 `AVG_General` 和
`AVG_all` 时先将该项除以 100。

## 实现依据与小检查

- [评测入口](../eval.py)：`_report_cache_budget`、`summarize_inference_metrics`、结果汇集与导出。
- [生成计时](../litgpt/generate/base.py)：`generate_fn` 的首 token 和后续 token 时间。
- [训练入口](../demo.py)：`_training_speed_metrics` 与 optimizer step 边界。
- [多针 NIAH 任务](../eval_tasks/niah_multi/niah_multi.py)：生成预留、长度跳过与草堆不足告警；
  [任务测试](../tests/test_niah_multi_tasks.py)覆盖注册、样本生成与召回计分。
- [压缩与速度测试](../tests/test_eval_compression.py)、[多卡汇集测试](../tests/test_eval_collectives.py)、
  [训练计时测试](../tests/test_log_kv_timing.py)。

这些小检查用于核对计数与汇总，不替代 GPU 上的真实速度验证。外部对照的选择与成本边界见
[Baseline 选型记录](baselines.md)。

Phase 3 的 `cache_budget.kv_storage=int8_group32` 表示阶梯与精确池使用实体 int8。
`target_persistent_bytes_per_layer` 沿用对应模拟配置的逻辑预算；
`ladder_and_pool_bytes_per_layer` 按各层实际分配的阶梯、共享槽标签、精确池及其偏移张量计数。
`persistent_cache_bytes` 还覆盖近期窗口等已注册缓存，跨层按底层存储去重并排除共用的 RoPE 表。
运行期间的临时分配由 CUDA 峰值体现。
