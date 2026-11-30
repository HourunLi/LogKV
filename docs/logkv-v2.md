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

下表按 batch=1、每层 8 个 KV 组、4096 个精确 token 的平均组配额计算。每档评测窗口取 N+1024。三组配置在 32K、64K、128K、256K、512K、1M 的私有层数依次为 2、3、4、5、6、6，各另有一层共享槽。512K 的预算余量最小，该档共同上限为 148,539,456 字节，已含 258,048 字节元数据预留。

| K | B′ | 每组共享槽数 | 512K 逻辑用量（字节/层） | 512K 余量（字节/层） |
|---:|---:|---:|---:|---:|
| 12 | 660 | 7,920 | 148,474,432 | 65,024 |
| 24 | 329 | 7,896 | 148,053,760 | 485,696 |
| 48 | 164 | 7,872 | 147,634,432 | 905,024 |

私有层数按窗口、精确池和 B′ 计算，最多 6 层。从第 ℓ 层向上合并时，每个 Beta 输出质量上限为 `2^(ℓ+2)`。2|2 总可行，1|3、3|1 只在两侧都满足上限时参与误差比较。因此最高私有层单条最多覆盖 64 token。最高私有层溢出的原条目直接进入每 KV 组的 K·B′ 个共享槽。槽满时合并同簇按年龄相邻、质量和最小的一对，平局优先原位置更早者；共享槽允许质量超过 64。首个达到 1M 附近的请求输出逐层四进二次数、受质量上限影响而改变的切分次数，以及共享槽质量的均值和最大值。反向使用前向记录的切点、共享槽合并位置、归档写入和精确池状态。

每条阶梯记录保存 8 个 16 维频带的加权平方离差和。注意力 logit 加上 `½·scale²·λ·Σ_b ‖q_b‖² M2_b/(16w)`。λ 按层校准。精确池配额文件为整数矩阵 `[layer][kv_group]`，每层总和 32768。每组要容纳 4 个 sink 和一个未闭合片段。

## Phase 1

设置 `CURRENT` 为已有 checkpoint 目录，`BASE` 为 Base 权重和 tokenizer 目录，`BOOK1`、`BOOK2` 为两本各至少 128K token 的留出书籍。λ 拟合使用 scikit-learn 的 KMeans。脚本可直接计算 λ，也支持 `dump` 保存稠密 attention 张量、`fit --dump-dir` 复用同一份张量。

```bash
D=exp/qwen1.7b-32k
python logkv_v2_calibrate.py lambda "$CURRENT" calibration/v2/current/lambda.json \
    --tokenizer-dir "$BASE" --books "$BOOK1" "$BOOK2"
python logkv_v2_calibrate.py probe "$CURRENT" calibration/v2/current/head_scores.json --tokenizer-dir "$BASE"
```

probe 对 50 条 16K 随机序列逐头统计重复片段的注意力命中率，每组取其查询头最大值。依据这些分数确定角色配额，保存到 `calibration/v2/current/group_budgets.json`。训练前和训练后均须使用对应权重重新校准。Step 1.4 和 K 比较使用同一份当前 checkpoint 校准文件。

```bash
EVAL_MAIN=0 EVAL_LENGTHS=128k,1m EVAL_SUITES=ruler,babilong,books,turns,longbench2 LIMIT=50 \
    bash eval.sh "$D/eval_v2_s1.yaml"
```

同一命令依次使用 s2、s3、s4 和候选 K 配置。比较时保留逐套件原指标，书籍困惑度越低越好。对选定配置使用 `EVAL_MAIN=1 bash eval.sh "$D/eval_v2_s4.yaml"`（K=24/48 时替换文件名），取消子集限制。

## Phase 2

以下命令以 K=12 为例。先在 Base 上重复 λ 和 probe 校准，输出到 `calibration/v2/base/k12/`，并确定本次 `group_budgets.json`。K=24/48 时，用对应目录和训练 YAML，并向 λ 命令传入对应的 `--clusters`、`--width`。

1. 设置 `LONG_PPL_BOOKS`、`LONG_PPL_DOCS` 与正式评测一致，从真实选书生成排除清单。使用完整原始语料和书名元数据生成独立的 256K LitData 目录。为要检查的已有 LitData 指定一份指向其数据根目录的 YAML；也可先检查去污染版本。
2. 检查随机抽取的 200 块（总块数不足时全查）的最长单文档连续长度。若主要是短文档拼接，重建长文档部分时向 `data.py` 传入 `--min_document_tokens 262144`，并使用新的输出目录。重新抽查后再预计算。
3. 按块索引预计算 Base surprisal。完整输出目录包含 float16 的 `bits.npy`、SHA-256 的 `hashes.npy` 和设置清单。训练按相同的索引重建插入，逐块检查实际 token 哈希。

```bash
CFG="$D/arc_v2_256k.yaml"
python logkv_v2_data.py titles "$CFG" eval_book_titles.txt
python data.py --tokenizer_dir "$BASE" --data_dir "$RAW_PROLONG" --output_root "$FILTERED_ROOT" \
    --context_length 262144 --exclude_titles_file eval_book_titles.txt
python logkv_v2_data.py packing "$CFG" packing.json
python logkv_v2_data.py precompute "$CFG" "$SURPRISAL_DIR"
```

`FILTERED_ROOT`、`SURPRISAL_DIR` 分别对应 YAML 的 `data_dir`、`log_kv_surprisal_precomputed`。书名匹配需要可溯源的 PG19 原始数据；只有无标题正文的混合语料不能据此证明去污染。

```bash
python -m pytest -q tests/test_alpha_log_kv.py tests/test_beta_log_kv.py tests/test_log_kv_update_replay.py
BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none bash majob.sh "$D/arc_v2_smoke.yaml"
BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none bash majob.sh "$CFG"
```

单步配置使用独立日志目录，关闭 checkpoint 写入。先读该步峰值及回放测试结果，再决定是否启动 600 步。如需卸载 Block checkpoint 输入，将 `checkpoint_input_offload: true` 加到对应训练配置，并重做单步检查。

训练结束后，用新权重重新生成 λ、probe 分数和角色配额，写入 `calibration/v2/final/k12/`。运行 `bash eval.sh "$D/eval_v2_final.yaml"`。对 dense CPT 用 `EVAL_MAIN=0 EVAL_LENGTHS=256k,512k,1m bash eval.sh "$D/eval_full_cpt_dense.yaml"` 重跑高长度。最终对照按 dense CPT、旧 checkpoint 旧缓存、旧 checkpoint 新缓存、新 CPT 新缓存四行汇总，并注明旧结果使用的 RoPE 精度。
