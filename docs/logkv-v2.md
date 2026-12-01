# Qwen3-1.7B 的 v2 缓存和 256K CPT

从仓库根目录运行。Phase 1 使用已有的 `arc_gamma_k12_b128_p1024_2k` checkpoint，Phase 2 从 Qwen3-1.7B Base 开始。v2 使用 attach、post-RoPE 均值和 word_first，禁用开头与问题 cue。

| K | 共享层启用后的 B′ | Phase 1 候选 | 256K 训练 | 最终评测 |
|---:|---:|---|---|---|
| 12 | 660 | eval_v2_s4 | arc_v2_256k | eval_v2_final |
| 24 | 329 | eval_v2_s5_k24 | arc_v2_256k_k24 | eval_v2_final_k24 |
| 48 | 164 | eval_v2_s5_k48 | arc_v2_256k_k48 | eval_v2_final_k48 |

文件位于 `exp/qwen1.7b-32k/`。每组训练单独保存 checkpoint、预计算表和校准文件。Step 1.1 的 K=12、B′=633 用于引入共享层前的对照。

## 预算、合并与回放

所有 K 使用同一逐长度上限。基准取原 K=12、B=128 阶梯的 bf16 阶梯及可复用 pack 预算，另预留每层 `9·4096·(G−1)` 字节，供分组精确池的独立位置和有效标志使用。对 Qwen 的 8 组，这一项是 252 KiB。v2 逻辑预算按每组阶梯槽 314 字节、每组精确 KV 272 字节计，并另计位置和有效标志。模拟阶段的实际 buffer 包括浮点 K/V、fp32 M2 和精确池 padding。评测分别输出模拟字节和实际持久 buffer 字节。CUDA 峰值包含临时工作区。

下表按 batch=1、每层 8 个 KV 组、4096 个精确 token 的平均组配额计算。每档评测窗口取 N+1024。三组配置在 32K、64K、128K、256K、512K、1M 的私有层数依次为 2、3、4、5、6、6，各另有一层共享槽。512K 的预算余量最小，该档共同上限为 148,539,456 字节，已含 258,048 字节元数据预留。该档上限相对指南 D2 的 148,281,408 字节增加 0.174%，K=12 的逻辑用量相对 D2 增加 0.130%。其他档位用各自的 D2 作分母。

| K | B′ | 每组共享槽数 | 512K 逻辑用量（字节/层） | 512K 余量（字节/层） |
|---:|---:|---:|---:|---:|
| 12 | 660 | 7,920 | 148,474,432 | 65,024 |
| 24 | 329 | 7,896 | 148,053,760 | 485,696 |
| 48 | 164 | 7,872 | 147,634,432 | 905,024 |

私有层数按窗口、精确池和 B′ 计算，最多 6 层。从第 ℓ 层向上合并时，每个 Beta 输出质量上限为 `2^(ℓ+2)`。2|2 总可行，1|3、3|1 只在两侧都满足上限时参与误差比较。因此最高私有层单条最多覆盖 64 token。最高私有层溢出的原条目直接进入每 KV 组的 K·B′ 个共享槽。槽满时合并同簇按年龄相邻、质量和最小的一对，平局优先原位置更早者；共享槽允许质量超过 64。首个达到 1M 附近的请求输出逐层四进二次数、受质量上限影响而改变的切分次数，以及共享槽质量的均值和最大值。反向使用前向记录的切点、共享槽合并位置、归档写入和精确池状态。

每条阶梯记录保存 按通道顺序连续分块的 8 个 16 维频带的加权平方离差和。注意力 logit 加上 `½·scale²·λ·Σ_b ‖q_b‖² M2_b/(16w)`。校准、合并和读出均使用维度 0–15、16–31 直至 112–127；RoPE 配对的 j 与 j+64 落在不同块中。λ 按层校准。精确池配额文件为整数矩阵 `[layer][kv_group]`，每层总和 32768。每组要容纳 4 个 sink 和一个未闭合片段。

## Phase 1

设置 `CURRENT` 为已有 checkpoint 目录，`BASE` 为 Base 权重和 tokenizer 目录，`BOOK1`、`BOOK2` 为两本各至少 128K token 的留出书籍。λ 拟合使用 scikit-learn 的 KMeans。脚本可直接计算 λ，也支持 `dump` 保存稠密 attention 张量、`fit --dump-dir` 复用同一份张量。

```bash
D=exp/qwen1.7b-32k
python logkv_v2_calibrate.py lambda "$CURRENT" calibration/v2/current/lambda.json \
    --tokenizer-dir "$BASE" --books "$BOOK1" "$BOOK2"
python logkv_v2_calibrate.py probe "$CURRENT" calibration/v2/current/head_scores.json --tokenizer-dir "$BASE"
```

probe 对 50 条 16K 随机序列逐头统计重复片段的注意力命中率。重复 64 个 token 时，只计前 63 个查询。查询位置 n−64+i 的注意力峰值命中原段的 source+i+1 才得一分，共 3150 个预测。每组取其查询头最大值。依据这些分数确定角色配额，保存到 `calibration/v2/current/group_budgets.json`。训练前和训练后均须使用对应权重重新校准。同一 checkpoint 的 K 比较共用组配额；λ 须按各档 K/B′ 拟合，K=24/48 分别读取 lambda_k24.json 和 lambda_k48.json。probe 可加 `--group-budgets-out` 直接按每组保底 512、剩余按分数比例分配生成配额。8B 正式实验与 1.7B smoke 的命令见 [ModelArts 运行步骤](logkv-v2-modelarts.md)。

```bash
EVAL_MAIN=0 EVAL_LENGTHS=128k,1m EVAL_SUITES=ruler,babilong,books,turns,longbench2 LIMIT=50 \
    bash eval.sh "$D/eval_v2_s1.yaml"
```

同一命令依次使用 s2、s3、s4 和候选 K 配置。比较时保留逐套件原指标，书籍困惑度越低越好。对选定配置使用 `EVAL_MAIN=1 bash eval.sh "$D/eval_v2_s4.yaml"`（K=24/48 时替换文件名），取消子集限制。

## Phase 2

以下命令以 K=12 为例。先在 Base 上重复 λ 和 probe 校准，输出到 `calibration/v2/base/k12/`，并确定本次 `group_budgets.json`。K=24/48 时，用对应目录和训练 YAML，并向 λ 命令传入对应的 `--clusters`、`--width`。

1. 设置 `LONG_PPL_BOOKS`、`LONG_PPL_DOCS` 与正式评测一致，从真实选书生成排除清单。使用完整原始语料和书名元数据生成独立的 256K LitData 目录。为要检查的已有 LitData 指定一份指向其数据根目录的 YAML；也可先检查去污染版本。
2. 检查随机抽取的 200 块（总块数不足时全查）的最长单文档连续长度。若主要是短文档拼接，重建长文档部分时向 `data.py` 传入 `--min_document_tokens 262144`，并使用新的输出目录。重新抽查后再预计算。
3. 用正式 CPT 配置和 data_shuffle_seed 无放回抽取 600 × 8 = 4800 个物理块。多张本机 GPU 分摊同一份有序 block_ids.npy，在本地临时目录写 bits.npy 和 hashes.npy（约 2.35 GiB），全部成功后复制到新的 OBS 输出目录，最后发布 settings.json。训练按同一清单分配数据并逐块核对实际 token 哈希，续训从已完成步数对应的位置继续。单步 smoke 复用正式清单的前 8 块。

```bash
CFG="$D/arc_v2_256k.yaml"
python logkv_v2_data.py titles "$CFG" eval_book_titles.txt
python data.py --tokenizer_dir "$BASE" --data_dir "$RAW_PROLONG" --output_root "$FILTERED_ROOT" \
    --context_length 262144 --exclude_titles_file eval_book_titles.txt
python logkv_v2_data.py packing "$CFG" packing.json
python logkv_v2_data.py precompute "$CFG" "$SURPRISAL_DIR" --gpus 8 --local-dir "$LOCAL_SCRATCH"
```

`FILTERED_ROOT`、`SURPRISAL_DIR` 分别对应 YAML 的 `data_dir`、`log_kv_surprisal_precomputed`。书名匹配需要可溯源的 PG19 原始数据；只有无标题正文的混合语料不能据此证明去污染。

```bash
python -m pytest -q tests/test_alpha_log_kv.py tests/test_beta_log_kv.py tests/test_log_kv_update_replay.py
BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none bash majob.sh "$D/arc_v2_smoke.yaml"
BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none bash majob.sh "$CFG"
```

单步配置使用独立日志目录，关闭 checkpoint 写入。先读该步峰值及回放测试结果，再决定是否启动 600 步。如需卸载 Block checkpoint 输入，将 `checkpoint_input_offload: true` 加到对应训练配置，并重做单步检查。

训练结束后，用新权重重新生成 λ、probe 分数和角色配额，写入 `calibration/v2/final/k12/`。运行 `bash eval.sh "$D/eval_v2_final.yaml"`。对 dense CPT 用 `EVAL_MAIN=0 EVAL_LENGTHS=256k,512k,1m bash eval.sh "$D/eval_full_cpt_dense.yaml"` 重跑高长度。最终对照按 dense CPT、旧 checkpoint 旧缓存、旧 checkpoint 新缓存、新 CPT 新缓存四行汇总，并注明旧结果使用的 RoPE 精度。

## Phase 3 · 实体 int8 推理

三组 (K, B′) 沿用上表。已有 checkpoint 对应 `eval_v2_current_int8_k{12,24,48}.yaml`，各自训练后的 checkpoint 对应 `eval_v2_final_int8_k{12,24,48}.yaml`。每份配置继承对应模拟配置的权重路径、λ、组配额和窗口，并使用独立的结果目录。训练仍使用 Phase 2 配置。

阶梯与精确池的 K/V 每连续 32 维保存 32 个 int8 码和一个 bf16 scale。两条摘要合并时解码为 fp32，按质量加权，再编码写回。八个频带的 M2 用 bf16 持久存储。阶梯位置边界与顺序用 int32，加权位置和用 int64。精确池按各组配额之和分配，通过偏移定位每组。近期窗口保持激活精度。

下表给出每层阶梯与精确池**按张量形状和 dtype 分配的字节数**。batch=1，G=8，窗口为标称长度加 1024。每个阶梯槽为 313 字节（KV 及 scale 272、M2 16、质量 4、三个 int32 12、位置和 8、pad 1）。令 L 为含共享层的层数，总数为 `8·K·L·(313·B′+2) + 2·8·K·B′ + 32768·281 + 36`。其中第一项含各层计数，第二项是共享槽的簇标签，最后 36 字节是九个组偏移。

| 标称长度 | L | K=12，B′=660 | K=24，B′=329 | K=48，B′=164 |
|---|---:|---:|---:|---:|
| 32K | 3 | 68,830,180 | 68,650,084 | 68,470,564 |
| 64K | 4 | 88,662,052 | 88,422,052 | 88,182,820 |
| 128K | 5 | 108,493,924 | 108,194,020 | 107,895,076 |
| 256K | 6 | 128,325,796 | 127,965,988 | 127,607,332 |
| 512K / 1M | 7 | 148,157,668 | 147,737,956 | 147,319,588 |

计入 bf16 近期窗口（含 raw K 和位置）、质心、Ward 矩阵及其他路由张量，每层另加 `4096·(3·8·128·2+8) + 8·(537·K+4·K²+4)` 字节。512K / 1M 三组每层已注册缓存因此分别为 **173,412,452、173,058,116、172,798,148** 字节，排除共享 RoPE 表。这是按布局计算的容量。待提交 token、解码临时工作区、诊断计数器和分配器开销另计，运行显存以 CUDA 峰值为准。

CUDA 无梯度推理时，最多 4 个查询的解码使用融合读取。较长的 prefill 用 Triton 直接从 int8 码和组 scale 打包，再调用 SDPA，在设备支持时使用 Flash。两条路径均保留质量与方差修正、精确池原位置 RoPE 和因果掩码。显式选择 torch 后端可生成对照。prefill 的 K/V 打包工作区随当前层使用后释放；batch=1、8 组、65,536 个打包槽、144 维 bf16 时约为 288 MiB，计入运行峰值。

以下为 K=12、Phase 2 权重的配对评测；K=24/48 将第一项换为对应的 `eval_v2_final_k24` 或 `eval_v2_final_k48`，第二项替换相同 K。两次使用同一设备、样本和校准产物。

```bash
D=exp/qwen1.7b-32k
for cfg in eval_v2_final eval_v2_final_int8_k12; do
    EVAL_MAIN=0 EVAL_LENGTHS=128k,1m EVAL_SUITES=ruler,babilong,books,turns,longbench2 LIMIT=50 \
        bash eval.sh "$D/$cfg.yaml"
done
```

逐套件比较质量，同时记录 cache_budget、CUDA 实际峰值、首 token 时间和每个解码 token 耗时。实体 int8 的质量差异和速度收益以配对实测为准。

### Prefill 性能检查

`LOGKV_ROUTE_OVERLAP=1` 对 v2 分组池开启侧流决策，并在下一个层的注意力与 MLP 入队后提交前一层的更新。最后一层在当前块返回前提交。适用条件是 CUDA 无梯度推理、当前块只需一次注意力且无上一块待配对的 token。未对齐的归档依照事件覆盖范围回到主流。训练仍按原层顺序提交。模拟 int8 的 128 维 attach 配置在 CUDA 上为阶梯和精确池每行各用一个 bool 标志，已舍入到稳定值的未写行可跳过。实体 int8 配置不分配这两项。

目标 GPU 上先做一致性检查，再用同一配置和样本比较开关耗时。下面示例使用已有 checkpoint 的 K=12 配置。

```bash
python unused/check_route_overlap.py --group-pool
python -m pytest -q tests/test_log_kv_update_replay.py -k 'int8 or prefill_pipeline'
D=exp/qwen1.7b-32k
for n in 128k 1m; do
    LOGKV_ROUTE_OVERLAP=0 LOGKV_PREFILL_PROFILE_DIR="./profiles/$n" LIMIT=1 \
        EVAL_MAIN=0 EVAL_LENGTHS="$n" EVAL_SUITES=ruler bash eval.sh "$D/eval_v2_current_int8_k12.yaml"
done
```

profile 对 rank 0 每个评测进程首次从位置 0 开始的分块 prefill 记录实际 token 数、墙钟时间、attention 与 pack 的 CUDA 活动总时长、GPU 空闲比例（墙钟时间扣除 CUDA 活动区间并集）及 route 的 host 时间。侧流与主流重叠时各项不能相加。正式计时不设 `LOGKV_PREFILL_PROFILE_DIR`，用 `LIMIT=2` 分别测 `LOGKV_ROUTE_OVERLAP=0/1`，保留两次的结果和 CUDA 峰值。
