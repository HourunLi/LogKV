# ModelArts 逐步运行 LogKV v2

在仓库根目录逐条运行。正式实验使用 Qwen3-8B，1.7B 用于 smoke。S2 使用统一 Alpha 位置名单，S5 的 K=24、48 继承 S2。三组 K/B′ 为 **12/695、24/347、48/173**。正式评测与 CPT 无需 S4 probe 或组配额文件。

准备 LitGPT Base 和 Gamma checkpoint、已挂载的 ProLong 原始数据，以及 [长文本评测缓存](eval-512k-1m.md)。Books PPL 使用 PG19 书源，256K 曲线使用至少 256K token 的书。要跑总 PPL，在评测 YAML 中设置 `long_ppl_data`。128K 和 256K 可使用已有的 `long_ppl_data/emozilla--pg19-test` 缓存。正式评测前确认总 PPL 有满足该档长度的文档，InfiniteBench 到 256K 所需的十个文件也已就绪。

已排除评测用书的 256K LitData 可复用。如果 `packing.json` 显示多数块由短文档拼接，按 [数据准备说明](logkv-v2.md#phase-2) 用 `--min_document_tokens 262144` 打包到新目录，再更新 `data_dir`。使用对应训练 YAML 重新生成 surprisal 表。新表和 CPT checkpoint 已使用独立目录。与训练同规模的 ProLong LitData 可复用。

## 0．目标 GPU 检查

用两层合成模型检查 K=12、B′=695 的统一位置实体 int8。检查器比较主流即时提交与侧流加延后一层提交的 logits 和缓存字节。通过时输出 `bitwise_equal: true`、`side_flushes_overlap_True > 0` 和 `deferred_blocks_overlap_True = 6`。可用 `--clusters` 和 `--B` 选择其他两组。

```bash
python unused/check_route_overlap.py --shared-pool --B 695
```

用合成输入核对三组 K/B′ 的实体 int8 Triton 打包和单 token 融合解码。命令应通过六个用例，无需加载权重或评测数据。

```bash
python -m pytest -q -rs tests/test_log_kv_update_replay.py -k 'real_int8_attention_matches_pack and s2'
```

完整检查覆盖配置、实体 int8 质量守恒、训练回放，以及模拟和实体 int8 的侧流延迟 flush。

```bash
python -m pytest -q -rs tests/test_alpha_log_kv.py tests/test_beta_log_kv.py tests/test_log_kv_update_replay.py tests/test_exp_configs.py tests/test_exp_configs_qwen8b.py tests/test_semantic_eval_flags.py
```

## S．1.7B smoke

128K 模拟 int8

```bash
bash eval.sh exp/qwen1.7b-32k/eval_v2_smoke_sim.yaml
```

128K 真实 int8

```bash
bash eval.sh exp/qwen1.7b-32k/eval_v2_smoke_int8.yaml
```

从 ProLong 打包 24 个 smoke 块

```bash
python logkv_v2_data.py prepare exp/qwen1.7b-32k/arc_v2_smoke_mini.yaml
```

单卡预计算 24 块

```bash
python logkv_v2_data.py precompute exp/qwen1.7b-32k/arc_v2_smoke_mini.yaml
```

训练三步，第 1 步预热，用第 2、3 步的单步指标比较耗时。计时前关闭 LOGKV_REPLAY_MEMORY。

```bash
bash majob.sh exp/qwen1.7b-32k/arc_v2_smoke_mini.yaml
```

## 1．8B 旧权重比较

用相同样本比较候选 K。可以先跑小样本，再跑带 PG19 总 PPL 和 Books PPL 的六档实体 int8 评测。保留各长度的逐套件指标，PPL 越低越好。

以下三条用于补齐旧缓存、S1 和 S2 的子集参考。它们默认跑 128K、1M，每任务最多 50 条。

```bash
bash eval.sh exp/qwen8b-32k/eval_full_word_first_subset.yaml
```

S1，K=12、B′=633

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s1_subset.yaml
```

S2，K=12、B′=695，启用共享层

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s2_subset.yaml
```

S5 的 128K 和 1M 子集，K=24、B′=347

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k24_subset.yaml
```

S5 的 128K 和 1M 子集，K=48、B′=173

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k48_subset.yaml
```

子集含 RULER、BABILong、Books PPL、NIAH turns 和 LongBench v2，每任务最多 50 条。S2 和两组 S5 子集通过 YAML 开启侧流。

### 8B 旧 Gamma 权重的实体 int8

选对应 K 运行 32K–1M 六档。每档含总 PPL 和 Books PPL。与外部 baseline 对齐时，使用新结果中的 `cache_budget.persistent_cache_bytes`。

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_current_int8_k12.yaml
```

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_current_int8_k24.yaml
```

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_current_int8_k48.yaml
```

## 胜出 K=12、B′=695

胜出配置完整评测

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s2_full.yaml
```

导出正式评测书名

```bash
python logkv_v2_data.py titles exp/qwen8b-32k/arc_v2_256k.yaml
```

排除评测用书并打包 256K LitData

```bash
python logkv_v2_data.py prepare exp/qwen8b-32k/arc_v2_256k.yaml
```

抽查文档拼接，检查数据根目录旁的 packing.json

```bash
python logkv_v2_data.py packing exp/qwen8b-32k/arc_v2_256k.yaml
```

先预计算独立的 16 块 smoke 表。若已有正式表，可直接用 arc_v2_smoke.yaml 跑一步，跳过小表。

```bash
python logkv_v2_data.py precompute exp/qwen8b-32k/arc_v2_smoke_mini.yaml
```

K=12 mini smoke 从第 1 层起，每 3 层保留 1 层的 checkpoint 输入，每 2 层保留 1 层的 replay 记录到显存。256K BF16 的 12 层 checkpoint 输入约占每卡 24 GiB，18 层 replay 的体积取决于实际记录。`LOGKV_REPLAY_MEMORY=1` 在 rank 0 的逐层日志中显示 `replay_device`、当前设备空闲显存与 PyTorch 的预留显存峰值。`training_metrics.jsonl` 记录本次主机内存采样峰值、各 rank 中最大的 CUDA allocated/reserved 峰值，以及完整一步耗时。见 [指标口径](evaluation-metrics.md)。

如果首个优化器步中途退出，训练日志里的 `Host memory before torchrun` 和 `Host memory after torchrun failure` 会显示退出前后的容器内存计数。cgroup v1 的 `memory.oom_control` 和 v2 的 `memory.events` 都可查看 `oom_kill` 计数。可在同一个容器里运行 `python -I litgpt/cgroup_memory.py` 查看当前计数。

```bash
GPUS_PER_NODE=8 LOGKV_REPLAY_VERIFY=0 LOGKV_REPLAY_MEMORY=1 \
  bash majob.sh exp/qwen8b-32k/arc_v2_smoke_mini.yaml
```

8 卡预计算 9600 个不同块，本地 /tmp 需有超过 5.04 GB 空间

```bash
python logkv_v2_data.py precompute exp/qwen8b-32k/arc_v2_256k.yaml
```

正式训练 600 步，每步 16 块

```bash
bash majob.sh exp/qwen8b-32k/arc_v2_256k.yaml
```

正式 CPT 权重实体 int8 全量评测，含 512K 和 1M

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k12.yaml
```

Phase 3 模拟 int8，128K 和 1M，侧流开启

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_paired.yaml
```

Phase 3 真实 int8，使用相同权重与任务

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k12_paired.yaml
```

## 胜出 K=24、B′=347

胜出配置完整评测

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k24_full.yaml
```

导出正式评测书名

```bash
python logkv_v2_data.py titles exp/qwen8b-32k/arc_v2_256k_k24.yaml
```

排除评测用书并打包 256K LitData

```bash
python logkv_v2_data.py prepare exp/qwen8b-32k/arc_v2_256k_k24.yaml
```

抽查文档拼接，检查数据根目录旁的 packing.json

```bash
python logkv_v2_data.py packing exp/qwen8b-32k/arc_v2_256k_k24.yaml
```

先预计算独立的 16 块 smoke 表。若已有正式表，可直接用 arc_v2_smoke_k24.yaml 跑一步，跳过小表。

```bash
python logkv_v2_data.py precompute exp/qwen8b-32k/arc_v2_smoke_mini_k24.yaml
```

验证一个完整 optimizer step。

```bash
bash majob.sh exp/qwen8b-32k/arc_v2_smoke_mini_k24.yaml
```

8 卡预计算 9600 个不同块，本地 /tmp 需有超过 5.04 GB 空间

```bash
python logkv_v2_data.py precompute exp/qwen8b-32k/arc_v2_256k_k24.yaml
```

正式训练 600 步，每步 16 块

```bash
bash majob.sh exp/qwen8b-32k/arc_v2_256k_k24.yaml
```

正式 CPT 权重实体 int8 全量评测，含 512K 和 1M

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k24.yaml
```

Phase 3 模拟 int8，128K 和 1M，侧流开启

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_k24_paired.yaml
```

Phase 3 真实 int8，使用相同权重与任务

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k24_paired.yaml
```

## 胜出 K=48、B′=173

胜出配置完整评测

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k48_full.yaml
```

导出正式评测书名

```bash
python logkv_v2_data.py titles exp/qwen8b-32k/arc_v2_256k_k48.yaml
```

排除评测用书并打包 256K LitData

```bash
python logkv_v2_data.py prepare exp/qwen8b-32k/arc_v2_256k_k48.yaml
```

抽查文档拼接，检查数据根目录旁的 packing.json

```bash
python logkv_v2_data.py packing exp/qwen8b-32k/arc_v2_256k_k48.yaml
```

先预计算独立的 16 块 smoke 表。若已有正式表，可直接用 arc_v2_smoke_k48.yaml 跑一步，跳过小表。

```bash
python logkv_v2_data.py precompute exp/qwen8b-32k/arc_v2_smoke_mini_k48.yaml
```

验证一个完整 optimizer step。

```bash
bash majob.sh exp/qwen8b-32k/arc_v2_smoke_mini_k48.yaml
```

8 卡预计算 9600 个不同块，本地 /tmp 需有超过 5.04 GB 空间

```bash
python logkv_v2_data.py precompute exp/qwen8b-32k/arc_v2_256k_k48.yaml
```

正式训练 600 步，每步 16 块

```bash
bash majob.sh exp/qwen8b-32k/arc_v2_256k_k48.yaml
```

正式 CPT 权重实体 int8 全量评测，含 512K 和 1M

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k48.yaml
```

Phase 3 模拟 int8，128K 和 1M，侧流开启

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_k48_paired.yaml
```

Phase 3 真实 int8，使用相同权重与任务

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k48_paired.yaml
```

## Dense 参考

先补原 Gamma 权重在 128K 的 Full KV 参考。所有对照使用相同的 fp64 RoPE 角度表和逐长度 YaRN。

```bash
bash eval.sh exp/qwen8b-32k/eval_full_cpt_dense_subset.yaml
```

结果表的四行分别是 Dense CPT、旧 Gamma 权重与旧缓存、旧 Gamma 权重与新缓存、新 CPT 权重与新缓存。未实测的 Dense 长度留空。模拟与真实 int8 的配对结果另记录 `cache_budget`、CUDA 峰值、首 token 延迟和每 token 解码毫秒数。字段口径见 [评测指标](evaluation-metrics.md)。
