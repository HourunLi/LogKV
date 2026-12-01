# ModelArts 上的 LogKV v2：1.7B smoke 与 Qwen3-8B 正式实验

在包含本次配置的仓库根目录、项目的 CUDA 训练环境中按段执行。下面按单节点 8 GPU 写；校准每条命令只用一张卡。不同作业需重新执行环境与函数段，校准 JSON、预计算表和 checkpoint 应在后续作业可见。先准备两种模型的 Base（LitGPT 的 lit_model.pth、tokenizer 和配套配置）与各自已训练的 32K Gamma checkpoint。后者供现有权重评测，256K CPT 从对应 Base 启动。校准命令的权重路径必须直接包含 lit_model.pth；若仅存在 step_* 快照，选定对应步数，并在该阶段的 eval.sh 命令上设置同一 EVAL_CHECKPOINT_DIR。

## 环境与函数

将示例输入路径和本地临时盘改成实际值。BOOK1/2 为两本留出的 UTF-8 文本，按两种 tokenizer 都至少 131072 token。LONG_PPL_BOOKS 为带书名的评测源数据，供去重和 books 评测。生成剔除书名时沿用正式评测的 LONG_PPL_DOCS 取值。另准备评测用离线缓存（包括 RULER、BABILong、LongBench v2）；最终全套用到的 LONG_PPL_DATA、INFINITEBENCH_DIR 等沿用原 eval.sh 环境。

```bash
set -euo pipefail
ROOT=/home/ma-user/work/bucket-pangu-green/lihourun
D1=exp/qwen1.7b-32k
D8=exp/qwen8b-32k
BASE1="$ROOT/checkpoints/Qwen/Qwen3-1.7B-Base"
BASE8="$ROOT/checkpoints/Qwen/Qwen3-8B-Base"
CURRENT1="$ROOT/ckpt-logKV/qwen1.7b-32k-gamma_k12_b128_p1024_2k"
CURRENT8="$ROOT/ckpt-logKV/qwen8b-32k-gamma_k12_b128_p1024_2k"
V2="$ROOT/longcontext/prolong/v2"
BOOK1=/path/to/heldout1.txt
BOOK2=/path/to/heldout2.txt
RAW_PROLONG=/path/to/raw_prolong
export LONG_PPL_BOOKS=/path/to/eval_books
LOCAL_SCRATCH=/local/scratch/logkv
mkdir -p "$LOCAL_SCRATCH"
export GPUS_PER_NODE=8
unset EVAL_CHECKPOINT_DIR EVAL_TOKENIZER_DIR EVAL_LENGTHS EVAL_MAIN EVAL_SUITES LIMIT NIAH_ONLY

probe() {  # 权重、Base/tokenizer、校准输出目录
  python logkv_v2_calibrate.py probe "$1" "$3/head_scores.json" \
    --arch "Qwen/${2##*/}" --tokenizer-dir "$2" --group-budgets-out "$3/group_budgets.json"
}
fit_lambda() {  # 权重、Base/tokenizer、输出 JSON、K、B′
  python logkv_v2_calibrate.py lambda "$1" "$3" --arch "Qwen/${2##*/}" \
    --tokenizer-dir "$2" --books "$BOOK1" "$BOOK2" --clusters "$4" --width "$5"
}
train_only() {
  BENCHMARKS=none NIAH_BENCHMARKS=none EVAL_LENGTHS=none bash majob.sh "$1"
}
SUITES=ruler,babilong,books,turns,longbench2
```

probe 用每个 KV 组的最大头分数，给 8 组各保底 512，再按分数分配余下的 28672。按最大小数余数补足整数，同余数时组号小的优先。全零分数均分 4096。1.7B 输出 28 层，8B 输出 36 层，每层合计 32768。各 K 共用同一权重的组配额，各自拟合 λ。

## S. 先验证 1.7B

```bash
python -c 'import torch,triton; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python -m pytest -q -rs tests/test_alpha_log_kv.py tests/test_beta_log_kv.py \
  tests/test_log_kv_update_replay.py tests/test_exp_configs.py tests/test_exp_configs_qwen8b.py
python unused/check_route_overlap.py --group-pool --clusters 12 --B 660
# 确认相关 CUDA 用例通过、bitwise_equal=true 且 side_flushes_overlap_True > 0 后启用
export LOGKV_ROUTE_OVERLAP=1

probe "$CURRENT1" "$BASE1" calibration/v2/current
fit_lambda "$CURRENT1" "$BASE1" calibration/v2/current/lambda.json 12 660
for c in eval_v2_s4 eval_v2_current_int8_k12; do
  EVAL_CHECKPOINT_DIR="$CURRENT1" EVAL_MAIN=0 EVAL_LENGTHS=128k EVAL_SUITES=ruler,babilong LIMIT=2 \
    bash eval.sh "$D1/$c.yaml"
done

SMOKE="$D1/arc_v2_smoke_mini.yaml"
probe "$BASE1" "$BASE1" calibration/v2/base/k12
fit_lambda "$BASE1" "$BASE1" calibration/v2/base/k12/lambda.json 12 660
```

S2 需要按 1.7B tokenizer 打包的至少 8 个 256K 块。如果已有该 YAML 对应的 LitData，直接做预计算。新建时，SMOKE_RAW 指向一小份原始文本数据；smoke 与 8B 正式数据使用独立的输出根目录。

```bash
# 仅首次创建 1.7B smoke 数据时执行
SMOKE_RAW=/path/to/small_prolong_subset
test -d "$SMOKE_RAW"
python data.py --tokenizer_dir "$BASE1" --data_dir "$SMOKE_RAW" \
  --output_root "$V2/smoke1b_data" --context_length 262144
```

```bash
python logkv_v2_data.py precompute "$SMOKE" "$V2/smoke1b_surprisal" --gpus 1 --local-dir "$LOCAL_SCRATCH"
train_only "$SMOKE"
```

确认两种存储模式均产出 128K 结果，且训练完成一次 optimizer step。1.7B 到此结束。后续作业延用已经在同型号 GPU 上验证过的 LOGKV_ROUTE_OVERLAP 设置。

## Phase 1. 8B 旧 checkpoint 上比较缓存与 K

```bash
C=calibration/v2/8b/current
probe "$CURRENT8" "$BASE8" "$C"
fit_lambda "$CURRENT8" "$BASE8" "$C/lambda.json"     12 660
fit_lambda "$CURRENT8" "$BASE8" "$C/lambda_k24.json" 24 329
fit_lambda "$CURRENT8" "$BASE8" "$C/lambda_k48.json" 48 164
for c in eval_v2_s1 eval_v2_s2 eval_v2_s3 eval_v2_s4 eval_v2_s5_k24 eval_v2_s5_k48; do
  EVAL_CHECKPOINT_DIR="$CURRENT8" EVAL_MAIN=0 EVAL_LENGTHS=128k,1m EVAL_SUITES="$SUITES" LIMIT=50 \
    bash eval.sh "$D8/$c.yaml"
done
```

S1 是 B′=633 的消融；S2 起 K=12 取 660。对齐同一批样本和 8B full_word_first 基线，在 S4/K12、S5/K24、S5/K48 中按套件汇总选一个 K。以下选择段在后续作业中也要执行。K=12 仅为命令示例。

```bash
K=12
case "$K" in
  12) W=660; SUFFIX=;     WIN=eval_v2_s4 ;;
  24) W=329; SUFFIX=_k24; WIN=eval_v2_s5_k24 ;;
  48) W=164; SUFFIX=_k48; WIN=eval_v2_s5_k48 ;;
  *) echo "K 必须为 12、24 或 48" >&2; exit 1 ;;
esac
CFG="$D8/arc_v2_256k${SUFFIX}.yaml"
FINAL="$D8/eval_v2_final${SUFFIX}.yaml"
NEW="$ROOT/ckpt-logKV/qwen8b-256k-v2-k$K"
TABLE="$V2/8b_base_k${K}_surprisal"
# 胜出配置完整评测，含 512K 和 1M
EVAL_CHECKPOINT_DIR="$CURRENT8" EVAL_MAIN=1 bash eval.sh "$D8/$WIN.yaml"
```

## Phase 2. 从 8B Base 开始 256K CPT

```bash
C="calibration/v2/8b/base/k$K"
probe "$BASE8" "$BASE8" "$C"
fit_lambda "$BASE8" "$BASE8" "$C/lambda.json" "$K" "$W"
python logkv_v2_data.py titles "$CFG" "$LOCAL_SCRATCH/eval_book_titles.txt"
test -d "$RAW_PROLONG"
python data.py --tokenizer_dir "$BASE8" --data_dir "$RAW_PROLONG" --output_root "$V2/8b_filtered" \
  --context_length 262144 --exclude_titles_file "$LOCAL_SCRATCH/eval_book_titles.txt"
python logkv_v2_data.py packing "$CFG" "$LOCAL_SCRATCH/packing.json"
```

复核 packing.json 的抽样块与最长文档长度。若决定仅保留长文档，在 data.py 命令加 `--min_document_tokens 262144`，使用新的 output_root 并同步修改 8B 训练父 YAML 的 data_dir，再重查 packing。已完成且口径相同的数据和预计算表可以复用；脚本要求新生成的目标目录为空或不存在。训练子集为 9600 个不同块，表在本地盘暂存后复制到共享盘（仅 bits.npy 就需要约 5.04 GB，两侧均需预留空间）。标题过滤针对 LONG_PPL_BOOKS 中选中的评测书；另行选取的校准书也应来自训练集以外。

```bash
python logkv_v2_data.py precompute "$CFG" "$TABLE" --gpus 8 --local-dir "$LOCAL_SCRATCH"
train_only "$D8/arc_v2_smoke${SUFFIX}.yaml"
```

8B 的单步 smoke 复用正式表的前 16 块。确认 optimizer step、GPU 峰值和节点主存余量后再提交正式作业。单节点 8 卡时每卡 micro batch 1、梯度累积 2；16 个进程时累积 1。总进程数须整除 16。输入 offload 粗估单进程约 72 GiB 主存（8 进程约 576 GiB），还需为数据加载和运行时留空间，以实机峰值为准。

```bash
train_only "$CFG"
```

正式训练 600 步，共 2,516,582,400 个预测 token。完成后把 NEW 指向含最终 lit_model.pth 的目录，校准与评测都使用它。

## Phase 2b / 3. 重校准、正式评测与 int8 对照

```bash
C="calibration/v2/8b/final/k$K"
probe "$NEW" "$BASE8" "$C"
fit_lambda "$NEW" "$BASE8" "$C/lambda.json" "$K" "$W"
EVAL_CHECKPOINT_DIR="$NEW" bash eval.sh "$FINAL"

for yaml in "$FINAL" "$D8/eval_v2_final_int8_k$K.yaml"; do
  EVAL_CHECKPOINT_DIR="$NEW" EVAL_MAIN=0 EVAL_LENGTHS=128k,1m EVAL_SUITES="$SUITES" LIMIT=50 \
    bash eval.sh "$yaml"
done
```

完整评测覆盖 32K 至 1M，含 512K。最后一组沿用指南的 128K、1M 同样本对照，同时需要 512K 对照时把该行改为 EVAL_LENGTHS=128k,512k,1m。比较任务质量、cache_budget、CUDA 峰值、TTFT 和 decode ms/token；生成记录中的显存峰值覆盖整次请求。定位 prefill 瓶颈时可另以 LIMIT=1、独立的 LOGKV_PREFILL_PROFILE_DIR 分别跑 overlap=0/1。dense 对照使用本目录 eval_full_cpt_dense.yaml，在能容纳的长度实测，例如：

```bash
EVAL_MAIN=0 EVAL_LENGTHS=128k EVAL_SUITES="$SUITES" LIMIT=50 bash eval.sh "$D8/eval_full_cpt_dense.yaml"
```

此 dense YAML 默认读取原 32K Gamma 权重；若要与 256K CPT 最终模型做同权重对照，请在命令前加 EVAL_CHECKPOINT_DIR="$NEW"，并用独立输出目录。未跑的 dense 长度在结果表标记为未测。
