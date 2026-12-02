# ModelArts 逐步运行 LogKV v2

在仓库根目录逐条运行；每条成功后再进行下一条。使用已有 LitGPT Base 和 Gamma checkpoint。正式书源沿用 docs/eval-512k-1m.md 的 PG19 训练集普通文件目录，原始 ProLong 沿用 8B Gamma 配置的 longcontext/prolong/data。两个目录须已挂载。λ 自动选 PG19 test 中两本 128K 至不足 256K 的书，正式 books 评测使用至少 256K 的书。已按相同配置生成的数据和预计算表直接复用。

## 0．目标 GPU 检查

检查配置、缓存和回放。确认 CUDA 用例通过。

```bash
python -m pytest -q -rs tests/test_alpha_log_kv.py tests/test_beta_log_kv.py tests/test_log_kv_update_replay.py tests/test_exp_configs.py tests/test_exp_configs_qwen8b.py
```

检查侧流，确认 bitwise_equal 为 true 且确有侧流 flush。

```bash
python unused/check_route_overlap.py --group-pool --clusters 12 --B 660
```

## S．1.7B smoke

旧权重拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen1.7b-32k/eval_v2_smoke_int8.yaml
```

旧权重 probe 并生成组配额

```bash
python logkv_v2_calibrate.py probe exp/qwen1.7b-32k/eval_v2_smoke_int8.yaml
```

128K 模拟 int8

```bash
bash eval.sh exp/qwen1.7b-32k/eval_v2_smoke_sim.yaml
```

128K 真实 int8

```bash
bash eval.sh exp/qwen1.7b-32k/eval_v2_smoke_int8.yaml
```

Base 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen1.7b-32k/arc_v2_smoke_mini.yaml
```

Base 生成组配额

```bash
python logkv_v2_calibrate.py probe exp/qwen1.7b-32k/arc_v2_smoke_mini.yaml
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

单节点多卡可用下面一条命令替代后面三条单卡 λ 命令。各书的 128K 前向只运行一次；拟合按层分给所有可见 GPU。临时盘预留至少 40 GiB，等待此命令结束后再使用三个 λ 文件。

```bash
python logkv_v2_calibrate.py lambda-parallel exp/qwen8b-32k/eval_v2_s4.yaml exp/qwen8b-32k/eval_v2_s5_k24.yaml exp/qwen8b-32k/eval_v2_s5_k48.yaml
```

同一 8 卡作业中，以下三项分别使用可见 GPU 1、2、3。先用 `nvidia-smi` 确认三张卡空闲；每项独占一张。若平台每个作业只暴露一张卡，则使用该作业的逻辑 GPU 0。

K=12 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/eval_v2_s4.yaml
```

K=24 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/eval_v2_s5_k24.yaml
```

K=48 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/eval_v2_s5_k48.yaml
```

三个 K 共用一次 probe

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/eval_v2_s4.yaml
```

eval_full_word_first：128K、1M，每任务 50 条。已有同口径基线可跳过基线行。

```bash
bash eval.sh exp/qwen8b-32k/eval_full_word_first_subset.yaml
```

eval_v2_s1

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s1_subset.yaml
```

eval_v2_s2

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s2_subset.yaml
```

eval_v2_s3

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s3_subset.yaml
```

eval_v2_s4

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s4_subset.yaml
```

eval_v2_s5_k24

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k24_subset.yaml
```

eval_v2_s5_k48

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k48_subset.yaml
```

比较各套件结果，下面三个分支只执行胜出的一个。每个分支按 Phase 1 完整评测、Phase 2 CPT、Phase 2b 重校准、Phase 3 同样本对照排序。

## 胜出 K=12、B′=660

胜出配置完整评测

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s4_full.yaml
```

8B Base 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/arc_v2_256k.yaml
```

8B Base 生成组配额

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/arc_v2_256k.yaml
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

验证一个完整 optimizer step。

```bash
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

最终权重重拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/eval_v2_final.yaml
```

最终权重重做 probe

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/eval_v2_final.yaml
```

正式全套评测，含 512K 和 1M

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final.yaml
```

Phase 3 模拟 int8，128K 和 1M，侧流开启

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_paired.yaml
```

Phase 3 真实 int8，使用相同权重与任务

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k12_paired.yaml
```

## 胜出 K=24、B′=329

胜出配置完整评测

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k24_full.yaml
```

8B Base 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/arc_v2_256k_k24.yaml
```

8B Base 生成组配额

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/arc_v2_256k_k24.yaml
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

最终权重重拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/eval_v2_final_k24.yaml
```

最终权重重做 probe

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/eval_v2_final_k24.yaml
```

正式全套评测，含 512K 和 1M

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_k24.yaml
```

Phase 3 模拟 int8，128K 和 1M，侧流开启

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_k24_paired.yaml
```

Phase 3 真实 int8，使用相同权重与任务

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_int8_k24_paired.yaml
```

## 胜出 K=48、B′=164

胜出配置完整评测

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_s5_k48_full.yaml
```

8B Base 拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/arc_v2_256k_k48.yaml
```

8B Base 生成组配额

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/arc_v2_256k_k48.yaml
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

最终权重重拟合 λ

```bash
python logkv_v2_calibrate.py lambda exp/qwen8b-32k/eval_v2_final_k48.yaml
```

最终权重重做 probe

```bash
python logkv_v2_calibrate.py probe exp/qwen8b-32k/eval_v2_final_k48.yaml
```

正式全套评测，含 512K 和 1M

```bash
bash eval.sh exp/qwen8b-32k/eval_v2_final_k48.yaml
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

按显存可容纳的 128K 补原 Gamma 权重的 dense 参考行。

```bash
bash eval.sh exp/qwen8b-32k/eval_full_cpt_dense_subset.yaml
```
