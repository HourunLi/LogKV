#!/bin/bash
# source /home/miniconda3/bin/activate megatron-lm-014
if ! source /home/ma-user/anaconda3/bin/activate torch218; then
    echo "❌ 无法激活 torch218，停止执行，避免使用错误的 Python 环境。"
    exit 1
fi

# Set caches before Python imports Hugging Face and freezes its cache paths.
export HF_HOME=/home/ma-user/work/bucket-pangu-green/lihourun/data/hf_cache
export LONGBENCH2_DIR=${LONGBENCH2_DIR:-${HF_HOME}/longbench2}
export BABILONG_DIR=${BABILONG_DIR:-${HF_HOME}/babilong}
export HF_DATASETS_CACHE="${HF_HOME}/hf_cache"
export HF_EVALUATE_CACHE="${HF_HOME}/evaluate"
export HF_MODULES_CACHE="${HF_HOME}/modules"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export RULER_CACHE_DIR="${HF_HOME}/ruler_cache"
export NLTK_DATA="${HF_HOME}/nltk_data"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_IN_MEMORY_MAX_SIZE=0
export HF_DATASETS_TRUST_REMOTE_CODE=1
export TOKENIZERS_PARALLELISM=false
export HF_ALLOW_CODE_EVAL=1

PYTHON_BIN=$(python -c 'import sys; print(sys.executable)') || exit 1
echo "🐍 流水线 Python: ${PYTHON_BIN}"
echo "LongBench v2 data directory (ordinary files): ${LONGBENCH2_DIR}"
# DeepSeek 3Bv2 Sandwich Training Script with YAML Configuration
# Optimized for H200 GPUs (141GB VRAM)

export CUDA_DEVICE_MAX_CONNECTIONS=32
export CUDNN_LOGERR_DBG=1
export CUDNN_LOGDEST_DBG=stderr
# logKV 流式 attention 每 chunk 产生大量不等长的小分配（评测数千条样本、训练
# T/2 个 chunk），expandable_segments 让分配器按段扩展而非整块缓存，
# 显著缓解长时运行的碎片化 OOM。
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export PATH=/usr/local/cuda-12.8/bin:${PATH}
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}

export NVTE_WITH_USER_CUDA=1 # must turn on when multiple-nodes
export CUDNN_PATH=/usr # must turn on when multiple-nodes
export NVTE_CUDA_INCLUDE_DIR=/usr/local/cuda-12.8/include # must turn on when multiple-nodes

export NCCL_NVLS_ENABLE=0
export NCCL_NET_PLUGIN=none
# IB/RoCE ACK 超时是指数而非秒数：4.096us x 2^N，网卡只取低 5 bit（有效 1..31）。
# 12000 截成 uint8 是 224，低 5 bit 为 0 = 无限等待：尾包丢失后永不重传，NCCL
# 内核以 100% 利用率空等，表现为随机卡死。22 约 17s 重传一次，重试耗尽后报错。
export NCCL_IB_TIMEOUT=22
# LogKV 路由决策与注意力重叠（侧流）。先在目标 GPU 上运行
# python unused/check_route_overlap.py，输出 bitwise_equal=true 后再设为 1。
export LOGKV_ROUTE_OVERLAP=${LOGKV_ROUTE_OVERLAP:-0}
export NCCL_NET_GDR_LEVEL=2  # Enable GPUDirect RDMA if RDMA is available # optim0129
export NCCL_MIN_NCHANNELS=4  # Increase NCCL channels # optim0129

# ==============================================================================
# Distributed Training Setup
# ==============================================================================
# Detect GPUs visible to this job (including CUDA_VISIBLE_DEVICES); ModelArts
# allocation is an upper bound. GPUS_PER_NODE may explicitly select fewer GPUs.
GPUS_PER_NODE=$("${PYTHON_BIN}" - <<'PY_GPU_COUNT'
import os
import sys

import torch

visible = torch.cuda.device_count()
if visible < 1:
    raise SystemExit("ERROR: no CUDA GPUs are visible; check CUDA_VISIBLE_DEVICES and the CUDA runtime.")
try:
    allocated = int(os.environ.get("MA_NUM_GPUS") or visible)
    available = min(visible, allocated)
    selected = int(os.environ.get("GPUS_PER_NODE") or available)
except ValueError:
    raise SystemExit("ERROR: GPUS_PER_NODE and MA_NUM_GPUS must be positive integers.")
if allocated < 1 or not 1 <= selected <= available:
    raise SystemExit(
        f"ERROR: GPUS_PER_NODE={selected} must be within 1..{available} "
        f"(visible={visible}, MA_NUM_GPUS={allocated})."
    )
print(f"GPU detection: visible={visible}, MA_NUM_GPUS={allocated}, using={selected}", file=sys.stderr)
print(selected)
PY_GPU_COUNT
) || exit 1
source "$(dirname -- "${BASH_SOURCE[0]}")/modelarts_nodes.sh" || exit 1
MASTER_PORT=${MASTER_PORT:-6000}

if [[ ! ${MASTER_PORT} =~ ^[0-9]+$ ]]; then
    echo "❌ 致命错误：MASTER_PORT 必须是非负整数，当前值为 '${MASTER_PORT}'"
    exit 1
fi

TRAIN_MASTER_PORT=${TRAIN_MASTER_PORT:-${MASTER_PORT}}
EVAL_MASTER_PORT=${EVAL_MASTER_PORT:-$((MASTER_PORT + 1))}
NIAH_MASTER_PORT=${NIAH_MASTER_PORT:-$((MASTER_PORT + 2))}
export LITGPT_EXPECTED_WORLD_SIZE=${LITGPT_EXPECTED_WORLD_SIZE:-$((NUM_NODES * GPUS_PER_NODE))}

echo "🌍 正在启动多机多卡训练: Node ${NODE_RANK} / ${NUM_NODES}"
echo "🧮 期望 world size: ${LITGPT_EXPECTED_WORLD_SIZE} (= ${NUM_NODES} nodes × ${GPUS_PER_NODE} gpus)"
echo "🔗 Train rendezvous: ${MASTER_ADDR}:${TRAIN_MASTER_PORT}"
echo "🔗 Eval rendezvous: ${MASTER_ADDR}:${EVAL_MASTER_PORT}"
echo "🔗 NIAH rendezvous: ${MASTER_ADDR}:${NIAH_MASTER_PORT}"

# ==============================================================================
# 🌟 自动化实验流水线 (Train -> Eval)
# ==============================================================================
# 设定你这次实验的 YAML 配置文件路径
# 1. 🌟 核心拦截：检查用户是否传了参数 ($1 代表传入的第一个参数)
if [ -z "$1" ]; then
    echo "❌ 致命错误：未提供 YAML 配置文件！"
    echo "💡 正确用法：bash $0 <你的yaml文件路径>"
    exit 1
fi

# 2. 把传入的第一个参数赋值给 CONFIG_FILE 变量
CONFIG_FILE=$1

# 3. 🌟 安全拦截：检查这个文件在硬盘上到底存不存在
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ 致命错误：找不到配置文件 $CONFIG_FILE"
    exit 1
fi

echo "🔍 正在从 $CONFIG_FILE 中提取配置..."

# 支持 `config:` 继承；arc.yaml 这类薄入口本身不再重复写 save_path。
LAUNCH_SETTINGS=$("${PYTHON_BIN}" - "${CONFIG_FILE}" <<'EOF'
import os
import shlex
import sys

import yaml


def load(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "config" in cfg:
        base = load(os.path.join(os.path.dirname(path), cfg.pop("config")))
        cfg = {**base, **cfg}
    return cfg


path = sys.argv[1]
cfg = load(path)
eval_config = cfg.get("post_train_eval_config")
dense_ulysses = cfg.get("log_kv_dense_mode") and int(cfg.get("ulysses_size") or 1) > 1
dense_smoke = dense_ulysses and cfg.get("dense_flash_probe")
for name, value in (
    ("RAW_SAVE_DIR", cfg.get("save_path") or ""),
    ("CONFIG_WORLD_SIZE", cfg.get("expected_world_size") or ""),
    ("DENSE_ULYSSES", str(bool(dense_ulysses)).lower()),
    ("DENSE_TRAIN_ONLY", str(bool(dense_ulysses and cfg.get("train_only") and not eval_config)).lower()),
    ("DENSE_SMOKE", str(bool(dense_smoke)).lower()),
    ("POST_TRAIN_EVAL_CONFIG", os.path.join(os.path.dirname(path), eval_config) if eval_config else ""),
    ("CONFIG_POST_TRAIN_EVAL_SUITES", ",".join(cfg.get("eval_suites") or [])),
):
    print(f"{name}={shlex.quote(str(value))}")
EOF
) || exit 1
eval "${LAUNCH_SETTINGS}"
eval SAVE_DIR="\"${RAW_SAVE_DIR}\""

# 安全检查：如果没提取到，立刻报错退出
if [ -z "$SAVE_DIR" ] || [ "$SAVE_DIR" == "None" ]; then
    echo "❌ 提取失败：在 ${CONFIG_FILE} 里没有找到 'save_path' 配置！"
    exit 1
fi

echo "✅ 成功提取模型保存路径: ${SAVE_DIR}"

if [ -n "${CONFIG_WORLD_SIZE}" ] && [ "${CONFIG_WORLD_SIZE}" != "$((NUM_NODES * GPUS_PER_NODE))" ]; then
    echo "❌ ${CONFIG_FILE} 要求 ${CONFIG_WORLD_SIZE} 张卡，当前为 ${NUM_NODES} 节点 × ${GPUS_PER_NODE} 卡。" >&2
    exit 1
fi
if [ "${DENSE_SMOKE}" = true ] && [ "${NUM_NODES}" != 1 ]; then
    echo "❌ Dense smoke 需要单机 8 卡。" >&2
    exit 1
fi
if [ -n "${POST_TRAIN_EVAL_CONFIG}" ] && [ ! -f "${POST_TRAIN_EVAL_CONFIG}" ]; then
    echo "❌ 找不到评测配置 ${POST_TRAIN_EVAL_CONFIG}" >&2
    exit 1
fi

# ==============================================================================
# 从训练 YAML（跟随 'config:' 继承）提取注意力设置，
# 让评测与训练使用相同的 dense 或 logKV 模式。
# ==============================================================================
read -r LOG_KV_B LOG_KV_RECENT LOG_KV_PREFILL LOG_KV_SECOND_ORDER_SCALE LOG_KV_DENSE_MODE LOG_KV_SEMANTIC LOG_KV_CLUSTER_K_MAX LOG_KV_CLUSTER_LAMBDA_REL LOG_KV_SEG_ETA LOG_KV_SEG_G0 LOG_KV_SEG_GAP_MAX LOG_KV_SEG_BLOCK_LEVEL LOG_KV_SEG_FORGET LOG_KV_SEMANTIC_S_H_PATH LOG_KV_SEMANTIC_FLUSH_GRANULARITY LOG_KV_SEMANTIC_CLUSTER_CHUNK_SIZE LOG_KV_SEMANTIC_CAPACITY_BETA LOG_KV_SEMANTIC_CAPACITY_HARD_CAP_MULT LOG_KV_SEMANTIC_LEGACY_ROUTE LOG_KV_SEMANTIC_UNIFIED_ROUTE LOG_KV_SEMANTIC_MERGE_PASSES LOG_KV_SEMANTIC_ANCHOR_MODE LOG_KV_SEMANTIC_PACK_BACKEND LOG_KV_SEMANTIC_CENTROID_BACKEND LOG_KV_SEMANTIC_REPLAY_UPDATES LOG_KV_ALPHA_EXACT_TOKENS LOG_KV_ALPHA_SPAN_MAX_TOKENS LOG_KV_BETA_NOVELTY LOG_KV_BETA_ADAPTIVE_MERGE LOG_KV_GAMMA_LEVEL0_REINSERT LOG_KV_GAMMA_TOP_MERGE LOG_KV_GAMMA_LEVEL_SLACK LOG_KV_GAMMA_CUE_TOKENS LOG_KV_GAMMA_LITERALS LOG_KV_GAMMA_CUE_GUARD LOG_KV_GAMMA_QUERY_CUE LOG_KV_RETENTION_HEADS LOG_KV_V2_MODE LOG_KV_V2_B LOG_KV_BITS LOG_KV_SINK LOG_KV_SHARED LOG_KV_CAP LOG_KV_GROUPS LOG_KV_SURPRISAL LOG_KV_COPY_POOL_TOKENS LOG_KV_COPY_POOL_POLICY LOG_KV_COPY_POOL_SEED ENABLE_TENSORBOARD TRAIN_L_ALLOC TRAIN_PERSISTENT TRAIN_S SAVE_CKPT MAX_STEPS NUM_EPOCHS TRAIN_ONLY SMOKE_MEMORY_LOG TOKENIZER_CANDIDATES <<< "$(python - "${CONFIG_FILE}" <<'EOF'
import json
import math
import os
import sys

import yaml


def load(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "config" in cfg:
        base = load(os.path.join(os.path.dirname(path), cfg.pop("config")))
        cfg = {**base, **cfg}
    return cfg


cfg = load(sys.argv[1])
banned = sorted(k for k in cfg if k.startswith("eval_log_kv_"))
if banned:
    raise SystemExit(
        "eval_log_kv_* keys are no longer supported; train and eval share the same LogKV config. "
        "Remove: " + ", ".join(banned)
    )
arch_name = cfg.get("arch_name", "Qwen/Qwen3-0.6B-Base")
ckpt_dir = cfg.get("ckpt_dir") or os.path.join("checkpoints", arch_name)
resume_dir = cfg.get("resume_dir")
tokenizer_dir = cfg.get("tokenizer_dir")
try:
    max_steps = int(float(cfg.get("max_steps", 0) or 0))
except (TypeError, ValueError):
    max_steps = 0
try:
    num_epochs = int(float(cfg.get("num_epochs", 10) or 0))
except (TypeError, ValueError):
    num_epochs = 0

candidates = []
for d in (tokenizer_dir, resume_dir, ckpt_dir, os.path.join("checkpoints", arch_name)):
    if d and d not in candidates:
        candidates.append(d)

semantic_s_h_path = cfg.get("log_kv_semantic_s_h_path")
seg_gap_max = cfg.get("log_kv_seg_gap_max")


def semantic_budget(k_max, b_prime, n):
    """L_alloc/persistent-entries/readout-S for a (K_max, B') pair -- same
    formula as LogStructuredKVCache.__init__'s semantic branch
    (docs/algorithm-spec.md, memory budget)."""
    k_max = max(int(k_max), 1)
    b_prime = max(int(b_prime), 1)
    l_alloc = max(2, math.ceil(math.log2(n / max(k_max * b_prime, 1) + 1.0)) + 2)
    if cfg.get("log_kv_budget_mode") in ("direct", "direct_int8"):
        b_prime = int(cfg["log_kv_B_prime"])
        l_alloc = max(1, math.ceil(math.log2(n / (k_max * b_prime) + 1)))
        if cfg.get("log_kv_shared_tier"):
            exact = int(cfg.get("log_kv_alpha_exact_tokens", 0))
            quotas = cfg.get("log_kv_group_budgets_path")
            if quotas:
                if not os.path.isfile(quotas):
                    return ("pending-quota",) * 3
                with open(quotas, encoding="utf-8") as f:
                    exact = min(min(layer) for layer in json.load(f))
            archived = n - int(cfg.get("log_kv_recent_size", 0)) - exact
            private = 1
            while private < 6 and k_max * b_prime * (2**private - 1 + 2**(private - 1)) < archived:
                private += 1
            l_alloc = private + 1
    persistent = k_max * l_alloc * b_prime
    anchors = 1 if cfg.get("log_kv_semantic_anchor_mode") in ("mid", "post_rope_mean") else 3
    return l_alloc, persistent, persistent * anchors


context_length = int(float(cfg.get("context_length") or cfg.get("max_seq_length") or 32768))
train_k, train_b = int(cfg.get("log_kv_cluster_k_max", 1)), int(cfg.get("log_kv_B", 512))
train_l_alloc, train_persistent, train_s = semantic_budget(train_k, train_b, context_length)
print(
    cfg.get("log_kv_B", 512),
    cfg.get("log_kv_recent_size", 1024),
    cfg.get("log_kv_prefill_block", 256),
    cfg.get("log_kv_second_order_scale", 1.0),
    str(bool(cfg.get("log_kv_dense_mode", False))).lower(),
    str(bool(cfg.get("log_kv_semantic_clusters", False))).lower(),
    cfg.get("log_kv_cluster_k_max", 1),
    cfg.get("log_kv_cluster_lambda_rel", 1.0),
    cfg.get("log_kv_seg_eta", 1.0),
    cfg.get("log_kv_seg_g0", 2048.0),
    "__none__" if seg_gap_max is None else seg_gap_max,
    cfg.get("log_kv_seg_block_level", 0),
    cfg.get("log_kv_seg_forget", 0.5),
    "__none__" if semantic_s_h_path is None else semantic_s_h_path,
    cfg.get("log_kv_semantic_flush_granularity", 2),
    cfg.get("log_kv_semantic_cluster_chunk_size", 0),
    cfg.get("log_kv_semantic_capacity_beta", 0.0),
    cfg.get("log_kv_semantic_capacity_hard_cap_mult", 0.0),
    str(bool(cfg.get("log_kv_semantic_legacy_route", False))).lower(),
    str(bool(cfg.get("log_kv_semantic_unified_route", False))).lower(),
    1 if cfg.get("log_kv_semantic_merge_passes") is None else cfg["log_kv_semantic_merge_passes"],
    cfg.get("log_kv_semantic_anchor_mode") or "multi",
    cfg.get("log_kv_semantic_pack_backend") or "auto",
    cfg.get("log_kv_semantic_centroid_backend") or "sequential",
    str(bool(cfg.get("log_kv_semantic_replay_updates", False))).lower(),
    # Alpha/Beta default on (semantic only); YAML 0/false disables them.
    256 if cfg.get("log_kv_alpha_exact_tokens") is None else cfg["log_kv_alpha_exact_tokens"],
    64 if cfg.get("log_kv_alpha_span_max_tokens") is None else cfg["log_kv_alpha_span_max_tokens"],
    str(True if cfg.get("log_kv_beta_novelty") is None else bool(cfg["log_kv_beta_novelty"])).lower(),
    str(True if cfg.get("log_kv_beta_adaptive_merge") is None else bool(cfg["log_kv_beta_adaptive_merge"])).lower(),
    # Gamma defaults on; YAML false / "fold" restores the earlier ladder behaviour.
    str(True if cfg.get("log_kv_gamma_level0_reinsert") is None else bool(cfg["log_kv_gamma_level0_reinsert"])).lower(),
    cfg.get("log_kv_gamma_top_merge") or "lightest",
    2 if cfg.get("log_kv_gamma_level_slack") is None else int(cfg["log_kv_gamma_level_slack"]),
    # Gamma cues default on (64 opening tokens); YAML 0 keeps the K/V-only span scores.
    64 if cfg.get("log_kv_gamma_cue_tokens") is None else int(cfg["log_kv_gamma_cue_tokens"]),
    # Gamma literals default off; YAML true values first occurrences of random-looking literals.
    str(bool(cfg.get("log_kv_gamma_literals") or False)).lower(),
    # Gamma cue guard default off; YAML true keeps cues from ordinary openings and topic words.
    str(bool(cfg.get("log_kv_gamma_cue_guard") or False)).lower(),
    # Gamma query-aware cue default off; YAML true also takes cues from each prompt closing question.
    str(bool(cfg.get("log_kv_gamma_query_cue") or False)).lower(),
    # niahLogKV learned retention heads (train_retention.py output); unset = off.
    cfg.get("log_kv_retention_heads") or "__none__",
    cfg.get("log_kv_budget_mode", "classic"), cfg.get("log_kv_B_prime", 0),
    cfg.get("log_kv_storage_bits", 0), cfg.get("log_kv_sink_tokens", 0),
    str(bool(cfg.get("log_kv_shared_tier"))).lower(), cfg.get("log_kv_private_cap", 64),
    cfg.get("log_kv_group_budgets_path") or "__none__", cfg.get("log_kv_gamma_surprisal") or "__none__",
    int(cfg.get("log_kv_copy_pool_tokens") or 0), cfg.get("log_kv_copy_pool_policy") or "per_token",
    int(cfg.get("log_kv_copy_pool_seed") or 0),
    str(True if cfg.get("enable_tensorboard") is None else bool(cfg["enable_tensorboard"])).lower(),
    train_l_alloc,
    train_persistent,
    train_s,
    str(bool(cfg.get("save_ckpt", False))).lower(),
    max_steps,
    num_epochs,
    str(cfg.get("benchmark") == "none" and cfg.get("niah_benchmark") == "none" and cfg.get("eval_lengths") == []).lower(),
    str(bool(cfg.get("smoke_memory_log"))).lower(),
    ":".join(candidates),
)
EOF
)"

if [ -z "${LOG_KV_B}" ]; then
    echo "❌ 致命错误：解析 ${CONFIG_FILE} 的 logKV 配置失败。"
    exit 1
fi

check_tensorboard() {
    "${PYTHON_BIN}" - <<'PY_TENSORBOARD'
from tempfile import TemporaryDirectory
from lightning.fabric.loggers import TensorBoardLogger

# Probe the actual Lightning backend, including writer initialization. Merely
# importing tensorboard does not validate its package metadata/dependencies.
with TemporaryDirectory(prefix="logkv-tensorboard-") as root:
    logger = TensorBoardLogger(root_dir=root, name="preflight")
    logger.experiment.add_scalar("preflight", 0, 0)
    logger.experiment.close()
PY_TENSORBOARD
}

checkpoint_exists() {
    [ -f "$1" ] || { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; }
}

checkpoint_finished() {
    if [ "${DENSE_ULYSSES}" = true ] && { [ "${SAVE_CKPT}" != true ] || [ -e "${SAVE_DIR}/.dense_checkpoint_in_progress" ]; }; then
        return 1
    fi
    python - "${SAVE_DIR}" "${MAX_STEPS}" "${NUM_EPOCHS}" "${POST_TRAIN_EVAL_CONFIG}" "${DENSE_ULYSSES}" <<'EOF'
import os
import sys

import yaml


save_dir = sys.argv[1]
dense_ulysses = sys.argv[5] == "true"
require_final_step = bool(sys.argv[4]) or dense_ulysses
try:
    max_steps = int(float(sys.argv[2] or 0))
except (TypeError, ValueError):
    max_steps = 0
try:
    num_epochs = int(float(sys.argv[3] or 0))
except (TypeError, ValueError):
    num_epochs = 0

meta_path = os.path.join(save_dir, "checkpoint_meta.yaml")
if not os.path.exists(meta_path):
    # 兼容旧产物：过去 save_path/lit_model.pth 只在最终保存时才出现。
    sys.exit(int(require_final_step))

with open(meta_path, encoding="utf-8") as f:
    meta = yaml.safe_load(f) or {}

if meta.get("in_progress", False):
    sys.exit(1)

try:
    global_step = int(meta.get("global_step", -1))
except (TypeError, ValueError):
    global_step = -1
if dense_ulysses and (not meta.get("dense_ulysses") or global_step != max_steps):
    sys.exit(1)
if require_final_step:
    sys.exit(0 if max_steps > 0 and global_step >= max_steps and meta.get("finished", False) else 1)
try:
    completed_epochs = int(meta.get("completed_epochs", -1))
except (TypeError, ValueError):
    completed_epochs = -1
try:
    data_epoch = int(meta.get("data_epoch", -1))
except (TypeError, ValueError):
    data_epoch = -1

epoch_reached = completed_epochs >= num_epochs if num_epochs > 0 and completed_epochs >= 0 else False
if not epoch_reached and num_epochs > 0 and data_epoch > num_epochs:
    epoch_reached = True
step_reached = max_steps > 0 and global_step >= max_steps

if epoch_reached or step_reached:
    sys.exit(0)

# Fallback for malformed configs without explicit targets.
sys.exit(0 if meta.get("finished", False) and max_steps <= 0 and num_epochs <= 0 else 1)
EOF
}

checkpoint_step_label() {
    if [ "${DENSE_ULYSSES}" = true ] && [ -e "${SAVE_DIR}/.dense_checkpoint_in_progress" ]; then
        echo "Dense 根目录保存未完成，将查找完整的 step checkpoint"
        return
    fi
    python - "${SAVE_DIR}" "${MAX_STEPS}" "${NUM_EPOCHS}" <<'EOF'
import os
import sys

import yaml


save_dir, max_steps, num_epochs = sys.argv[1], sys.argv[2], sys.argv[3]
meta_path = os.path.join(save_dir, "checkpoint_meta.yaml")
if not os.path.exists(meta_path):
    print("legacy/no-meta")
    raise SystemExit
with open(meta_path, encoding="utf-8") as f:
    meta = yaml.safe_load(f) or {}
print(
    f"step={meta.get('global_step', 'unknown')}/{max_steps}, "
    f"epoch={meta.get('completed_epochs', 'unknown')}/{num_epochs} "
    f"(current={meta.get('data_epoch', 'unknown')}), "
    f"finished={meta.get('finished', False)}, "
    f"in_progress={meta.get('in_progress', False)}"
)
EOF
}

if [ "${DENSE_TRAIN_ONLY}" = true ]; then
    BENCHMARKS=none
    NIAH_BENCHMARKS=none
    EVAL_LENGTHS=none
elif [ "${TRAIN_ONLY}" = true ] && [ -z "${POST_TRAIN_EVAL_CONFIG}" ]; then
    BENCHMARKS=${BENCHMARKS:-none}
    NIAH_BENCHMARKS=${NIAH_BENCHMARKS:-none}
    EVAL_LENGTHS=${EVAL_LENGTHS:-none}
fi

if [ -n "${POST_TRAIN_EVAL_CONFIG}" ] && { [ "${SAVE_CKPT}" != true ] || [ "${MAX_STEPS}" -le 0 ]; }; then
    echo "❌ post_train_eval_config 需要 save_ckpt: true 和正整数 max_steps。" >&2
    exit 1
fi

# 流水线前置检查：eval 阶段固定评测 ${SAVE_DIR}，如果既没有现成权重、
# 训练又不会保存（save_ckpt: false），训练完就会在 eval 的 tokenizer/权重
# 加载处崩溃。在开训前拦截，避免白跑几小时。
if [ "${SAVE_CKPT}" != "true" ] && { [ "${BENCHMARKS:-}" != none ] || [ "${NIAH_BENCHMARKS:-}" != none ] || [ "${EVAL_LENGTHS:-}" != none ]; } && ! checkpoint_exists "${SAVE_DIR}/lit_model.pth"; then
    echo "❌ 致命错误：${CONFIG_FILE} 中 save_ckpt 未开启，且 ${SAVE_DIR} 下没有现成权重。"
    echo "   训练结束后将没有 checkpoint 可评测。请在 YAML 中设置 save_ckpt: true。"
    exit 1
fi

has_tokenizer() {
    [ -n "$1" ] && { [ -f "$1/tokenizer.json" ] || [ -f "$1/tokenizer.model" ]; }
}

TOKENIZER_SOURCE=""
IFS=':' read -r -a TOKENIZER_CANDIDATE_ARRAY <<< "${TOKENIZER_CANDIDATES}"
for RAW_TOK_DIR in "${TOKENIZER_CANDIDATE_ARRAY[@]}"; do
    eval TOK_DIR="\"${RAW_TOK_DIR}\""
    if has_tokenizer "${TOK_DIR}"; then
        TOKENIZER_SOURCE="${TOK_DIR}"
        break
    fi
done

LOG_KV_ARGS="--log_kv_dense_mode ${LOG_KV_DENSE_MODE} --log_kv_B ${LOG_KV_B} --log_kv_recent_size ${LOG_KV_RECENT} --log_kv_prefill_block ${LOG_KV_PREFILL} --log_kv_second_order_scale ${LOG_KV_SECOND_ORDER_SCALE}"
if [ "${LOG_KV_SEMANTIC}" = "true" ]; then
    LOG_KV_ARGS="${LOG_KV_ARGS} --log_kv_semantic_clusters true --log_kv_cluster_k_max ${LOG_KV_CLUSTER_K_MAX} --log_kv_cluster_lambda_rel ${LOG_KV_CLUSTER_LAMBDA_REL} --log_kv_seg_eta ${LOG_KV_SEG_ETA} --log_kv_seg_g0 ${LOG_KV_SEG_G0} --log_kv_seg_block_level ${LOG_KV_SEG_BLOCK_LEVEL} --log_kv_seg_forget ${LOG_KV_SEG_FORGET} --log_kv_semantic_flush_granularity ${LOG_KV_SEMANTIC_FLUSH_GRANULARITY} --log_kv_semantic_cluster_chunk_size ${LOG_KV_SEMANTIC_CLUSTER_CHUNK_SIZE} --log_kv_semantic_capacity_beta ${LOG_KV_SEMANTIC_CAPACITY_BETA} --log_kv_semantic_capacity_hard_cap_mult ${LOG_KV_SEMANTIC_CAPACITY_HARD_CAP_MULT} --log_kv_semantic_legacy_route ${LOG_KV_SEMANTIC_LEGACY_ROUTE} --log_kv_semantic_unified_route ${LOG_KV_SEMANTIC_UNIFIED_ROUTE} --log_kv_semantic_merge_passes ${LOG_KV_SEMANTIC_MERGE_PASSES} --log_kv_semantic_anchor_mode ${LOG_KV_SEMANTIC_ANCHOR_MODE} --log_kv_semantic_pack_backend ${LOG_KV_SEMANTIC_PACK_BACKEND} --log_kv_semantic_centroid_backend ${LOG_KV_SEMANTIC_CENTROID_BACKEND} --log_kv_semantic_replay_updates ${LOG_KV_SEMANTIC_REPLAY_UPDATES} --log_kv_alpha_exact_tokens ${LOG_KV_ALPHA_EXACT_TOKENS} --log_kv_alpha_span_max_tokens ${LOG_KV_ALPHA_SPAN_MAX_TOKENS} --log_kv_beta_novelty ${LOG_KV_BETA_NOVELTY} --log_kv_beta_adaptive_merge ${LOG_KV_BETA_ADAPTIVE_MERGE} --log_kv_gamma_level0_reinsert ${LOG_KV_GAMMA_LEVEL0_REINSERT} --log_kv_gamma_top_merge ${LOG_KV_GAMMA_TOP_MERGE} --log_kv_gamma_level_slack ${LOG_KV_GAMMA_LEVEL_SLACK} --log_kv_gamma_cue_tokens ${LOG_KV_GAMMA_CUE_TOKENS} --log_kv_gamma_literals ${LOG_KV_GAMMA_LITERALS} --log_kv_gamma_cue_guard ${LOG_KV_GAMMA_CUE_GUARD} --log_kv_gamma_query_cue ${LOG_KV_GAMMA_QUERY_CUE}"
    if [ "${LOG_KV_SEG_GAP_MAX}" != "__none__" ]; then
        LOG_KV_ARGS="${LOG_KV_ARGS} --log_kv_seg_gap_max ${LOG_KV_SEG_GAP_MAX}"
    fi
    if [ "${LOG_KV_SEMANTIC_S_H_PATH}" != "__none__" ]; then
        LOG_KV_ARGS="${LOG_KV_ARGS} --log_kv_semantic_s_h_path ${LOG_KV_SEMANTIC_S_H_PATH}"
    fi
    if [ "${LOG_KV_RETENTION_HEADS}" != "__none__" ]; then
        LOG_KV_ARGS="${LOG_KV_ARGS} --log_kv_retention_heads ${LOG_KV_RETENTION_HEADS}"
    fi
fi

EVAL_LOG_KV_ARGS="${LOG_KV_ARGS}"
V2_EVAL_ARGS=()
if [[ "${LOG_KV_V2_MODE}" == direct || "${LOG_KV_V2_MODE}" == direct_int8 ]]; then
    V2_EVAL_ARGS=(--log_kv_budget_mode "${LOG_KV_V2_MODE}" --log_kv_B_prime "${LOG_KV_V2_B}"
        --log_kv_storage_bits "${LOG_KV_BITS}" --log_kv_sink_tokens "${LOG_KV_SINK}"
        --log_kv_shared_tier "${LOG_KV_SHARED}" --log_kv_private_cap "${LOG_KV_CAP}"
        --log_kv_copy_pool_tokens "${LOG_KV_COPY_POOL_TOKENS}" --log_kv_copy_pool_policy "${LOG_KV_COPY_POOL_POLICY}"
        --log_kv_copy_pool_seed "${LOG_KV_COPY_POOL_SEED}")
    if [ "${LOG_KV_GROUPS}" != __none__ ]; then V2_EVAL_ARGS+=(--log_kv_group_budgets_path "${LOG_KV_GROUPS}"); fi
    if [ "${LOG_KV_SURPRISAL}" != __none__ ]; then V2_EVAL_ARGS+=(--log_kv_gamma_surprisal "${LOG_KV_SURPRISAL}"); fi
fi

DIAG_ARGS=${DIAG_ARGS:-}
# 打分头文件由 retention.sh 写出（训练与评测共用 eval_niah_*.yaml 里的同一路径）；缺失时在加载模型前停下。
if [ "${LOG_KV_SEMANTIC}" = "true" ] && [ "${LOG_KV_ALPHA_EXACT_TOKENS}" != "0" ] \
        && [ -n "${LOG_KV_RETENTION_HEADS}" ] && [ "${LOG_KV_RETENTION_HEADS}" != "__none__" ] \
        && [ ! -f "${LOG_KV_RETENTION_HEADS}" ]; then
    echo "❌ 致命错误：打分头文件 ${LOG_KV_RETENTION_HEADS} 不存在（${CONFIG_FILE} 的 log_kv_retention_heads）。"
    HEADS_TRAINERS=$(grep -lE "^(log_kv_retention_heads|retention_out):[[:space:]]*${LOG_KV_RETENTION_HEADS}[[:space:]]*$" \
        "$(dirname "${CONFIG_FILE}")"/eval_niah_*.yaml 2>/dev/null || true)
    if [ -n "${HEADS_TRAINERS}" ]; then
        echo "   先用写出它的 YAML 训练打分头："
        for HEADS_TRAINER in ${HEADS_TRAINERS}; do
            echo "   bash retention.sh ${HEADS_TRAINER}"
        done
    else
        echo "   先用 retention.sh 训练它：YAML 的 log_kv_retention_heads（或 retention_out）指向这个路径。"
    fi
    exit 1
fi
TOKENIZER_ARGS=""
if [ -n "${TOKENIZER_SOURCE}" ]; then
    TOKENIZER_ARGS="--tokenizer_dir ${TOKENIZER_SOURCE}"
    echo "🔤 tokenizer source: ${TOKENIZER_SOURCE}"
else
    echo "⚠️ 未在候选目录中找到 tokenizer.json/tokenizer.model: ${TOKENIZER_CANDIDATES}"
    echo "   如 eval 仍报 tokenizer 缺失，请在 YAML 中设置 tokenizer_dir。"
fi
if [ "${LOG_KV_DENSE_MODE}" = "true" ]; then
    echo "🧩 dense train/eval: 普通因果注意力，评测使用完整 KV"
else
    echo "🧩 logKV train config: B=${LOG_KV_B}, recent_size=${LOG_KV_RECENT}, prefill_block=${LOG_KV_PREFILL}, second_order_scale=${LOG_KV_SECOND_ORDER_SCALE}, semantic=${LOG_KV_SEMANTIC} (K=${LOG_KV_CLUSTER_K_MAX}, g_max=${LOG_KV_SEG_GAP_MAX}, l_block=${LOG_KV_SEG_BLOCK_LEVEL}, flush=${LOG_KV_SEMANTIC_FLUSH_GRANULARITY}, tree_chunk=${LOG_KV_SEMANTIC_CLUSTER_CHUNK_SIZE}, capacity_beta=${LOG_KV_SEMANTIC_CAPACITY_BETA}, hard_cap_mult=${LOG_KV_SEMANTIC_CAPACITY_HARD_CAP_MULT}, legacy_route=${LOG_KV_SEMANTIC_LEGACY_ROUTE}, anchors=${LOG_KV_SEMANTIC_ANCHOR_MODE}, pack=${LOG_KV_SEMANTIC_PACK_BACKEND}, centroid=${LOG_KV_SEMANTIC_CENTROID_BACKEND}, replay_updates=${LOG_KV_SEMANTIC_REPLAY_UPDATES})"
    echo "🧮 semantic zero-copy reference: K=${LOG_KV_CLUSTER_K_MAX},B=${LOG_KV_B},B_prime=${LOG_KV_V2_B} -> max_layer_L_alloc=${TRAIN_L_ALLOC}, persistent_entries=${TRAIN_PERSISTENT}, readout_S=${TRAIN_S}"
fi
if [ -n "${DIAG_ARGS}" ]; then
    echo "🧪 extra eval args: ${DIAG_ARGS}"
fi

ensure_checkpoint_tokenizer() {
    if has_tokenizer "${SAVE_DIR}"; then
        return 0
    fi
    if [ -z "${TOKENIZER_SOURCE}" ]; then
        return 1
    fi
    if [ "${NODE_RANK}" -eq 0 ]; then
        echo "🔤 ${SAVE_DIR} 缺少 tokenizer，正在从 ${TOKENIZER_SOURCE} 复制 tokenizer/config 文件..."
        mkdir -p "${SAVE_DIR}"
        cp -f "${TOKENIZER_SOURCE}"/*.json "${SAVE_DIR}/" 2>/dev/null || true
        cp -f "${TOKENIZER_SOURCE}"/*.model "${SAVE_DIR}/" 2>/dev/null || true
    fi
    return 0
}

# ==============================================================================
# 🌟 核心新增：检查 Checkpoint 是否已存在且已训练到目标 max_steps/num_epochs
# （checkpoint_exists 只看文件在不在，不看训练进度——单独用它会导致 max_steps
#  调高后仍然误判"已完成"直接跳过训练；必须叠加 checkpoint_finished 的
#  global_step/epoch 比较）
# ==============================================================================
check_cpt_dataset() {
    "${PYTHON_BIN}" - "${CONFIG_FILE}" "${SAVE_DIR}" "$1" <<'PY_CPT_DATASET'
import sys
from pathlib import Path

from demo import _load_yaml_config, build_train_dataset, expand_env_vars

cfg = expand_env_vars(_load_yaml_config(sys.argv[1], ""))
if cfg.get("ulysses_size", 1) > 1:
    required = cfg["max_steps"] * cfg["global_batch_size"]
    tok_dir = cfg.get("tokenizer_dir") or cfg.get("resume_dir") or cfg["ckpt_dir"]
    dataset = build_train_dataset(
        context_length=cfg["context_length"], seed=cfg.get("data_shuffle_seed", 42),
        tok_dir=tok_dir,
        data_dir=cfg["data_dir"], dataset_dir=cfg.get("dataset_dir", "data"),
        data_mix_yaml=cfg.get("data_mix_yaml"), indexed=True,
    )
    selection_size = cfg.get("ulysses_selection_size")
    selected = dataset.select_cpt_blocks(required if selection_size is None else selection_size, required)
    if sys.argv[3] == "verify":
        from demo import _checkpoint_exists, _coerce_yaml_sci_floats, _read_checkpoint_metadata, dense_ulysses_recipe

        root = Path(sys.argv[2])
        if not _checkpoint_exists(root / "lit_model.pth"):
            raise SystemExit(f"Dense Ulysses checkpoint missing or empty: {root}")
        expected = dense_ulysses_recipe(_coerce_yaml_sci_floats(cfg), tok_dir, selected)
        if _read_checkpoint_metadata(root).get("dense_ulysses") != expected:
            raise SystemExit(f"Dense Ulysses checkpoint recipe mismatch: {root}")
    suffix = f" from a selection of {len(selected):,}" if cfg.get("log_kv_dense_mode") else ""
    print(f"CPT dataset preflight passed: {required:,} distinct blocks{suffix}")
PY_CPT_DATASET
}

if [ "${DENSE_SMOKE}" != true ] && checkpoint_exists "${SAVE_DIR}/lit_model.pth" && checkpoint_finished; then
    echo "================================================="
    if [ "${DENSE_TRAIN_ONLY}" = true ]; then
        echo "检测到目标步数，正在核对已有 Dense checkpoint 与本次配置。"
    else
        echo "⏩ [Node ${NODE_RANK}] 阶段一跳过：检测到已完成的 checkpoint 于 ${SAVE_DIR}/lit_model.pth"
    fi
    echo "⏩ checkpoint 状态：$(checkpoint_step_label)"
    if [ "${DENSE_TRAIN_ONLY}" != true ]; then echo "⏩ 直接进入评测阶段！"; fi
    echo "================================================="
else
    echo "================================================="
    echo "🚀 [Node ${NODE_RANK}] 阶段一：开始/继续执行 Continual Pre-Training"
    echo "⏩ checkpoint 状态：$(checkpoint_step_label)"
    echo "================================================="

    if [ -n "${POST_TRAIN_EVAL_CONFIG}" ] || [ "${DENSE_TRAIN_ONLY}" = true ]; then
        check_cpt_dataset train || exit 1
    fi
    if [ "${DENSE_SMOKE}" = true ]; then
        # Only a completed save in demo.py clears this marker, even when old smoke weights exist.
        mkdir -p "${SAVE_DIR}" && touch "${SAVE_DIR}/.dense_checkpoint_in_progress" || exit 1
    fi

    if [ "${ENABLE_TENSORBOARD}" == "true" ]; then
        if ! check_tensorboard >/dev/null 2>&1; then
            echo "🔧 ${PYTHON_BIN} 的 Lightning TensorBoard 后端不可用，正在安装并复检..."
            if ! "${PYTHON_BIN}" -m pip install "tensorboard>=2.14"; then
                echo "❌ TensorBoard 安装失败，停止训练；也可在配置中显式设置 enable_tensorboard: false。" >&2
                exit 1
            fi
            if ! check_tensorboard; then
                echo "❌ 安装后 Lightning TensorBoard 后端仍不可用，停止训练。Python: ${PYTHON_BIN}" >&2
                exit 1
            fi
        fi
        echo "✅ Lightning TensorBoard 后端检查通过。Python: ${PYTHON_BIN}"
    fi

    if [ "${SMOKE_MEMORY_LOG}" = true ]; then
        # Load this before training so the failure report can run even if the checkout is unmounted.
        SMOKE_MEMORY_REPORT=$(<litgpt/cgroup_memory.py)
        echo "Host memory before torchrun"
        (cd / && "${PYTHON_BIN}" -I -c "${SMOKE_MEMORY_REPORT}")
    fi

    "${PYTHON_BIN}" -m torch.distributed.run \
        --nnodes=${NUM_NODES} \
        --nproc_per_node=${GPUS_PER_NODE} \
        --node_rank=${NODE_RANK} \
        --master_addr=${MASTER_ADDR} \
        --master_port=${TRAIN_MASTER_PORT} \
        demo.py --config "${CONFIG_FILE}"

    TRAIN_STATUS=$?
    if [ $TRAIN_STATUS -ne 0 ]; then
        if [ "${SMOKE_MEMORY_LOG}" = true ]; then
            echo "Host memory after torchrun failure"
            (cd / && "${PYTHON_BIN}" -I -c "${SMOKE_MEMORY_REPORT}")
        fi
        echo "❌ [Node ${NODE_RANK}] 训练失败 (Exit Code: ${TRAIN_STATUS})，停止流水线，不进入评测。"
        echo "   请查看上方训练进程的第一个 Traceback；不能把非零退出码默认当作 NCCL 正常退出。"
        echo "   ${SAVE_DIR} 是训练输出目录，缺少输出权重不代表训练从该目录加载。"
        exit "${TRAIN_STATUS}"
    fi

    echo "🎉 [Node ${NODE_RANK}] 阶段一（训练）结束"

    # 强制操作系统彻底回收显存
    if [ "${DENSE_TRAIN_ONLY}" != true ]; then sleep 15; fi
fi

# ==============================================================================
# 🌟 阶段一产物核验：save_ckpt: true 时训练必须产出权重。缺失说明训练中途
# 未完成保存，即使进程返回成功也在这里立刻失败，
# 否则 eval 阶段只会报一个误导性的「加载 checkpoint 出错」。
# ==============================================================================
if [ "${SAVE_CKPT}" == "true" ] && ! checkpoint_exists "${SAVE_DIR}/lit_model.pth"; then
    echo "❌ 致命错误：训练进程返回成功，但输出权重 ${SAVE_DIR}/lit_model.pth 不存在。"
    echo "   这是训练产物检查失败，不是初始模型加载路径；实际输入见训练日志中的 Training checkpoint source。"
    echo "   排查（在训练日志中从后往前找）："
    echo "   ➤ 无 'Reached max_steps' / 'Data exhausted' → 训练循环中途崩溃，向上翻最后一个 Traceback；"
    echo "   ➤ 有 'Training complete' 但无 'Saving final checkpoint' → 生效配置 save_ckpt 为 false；"
    echo "   ➤ 有 'Saving to ... lit_model.pth' 但无 'Done.' → 保存阶段被杀（墙钟/内存/磁盘配额）。"
    exit 1
fi

if [ "${DENSE_ULYSSES}" = true ] && [ "${SAVE_CKPT}" = true ]; then
    if ! checkpoint_finished; then
        echo "❌ Dense Ulysses 未保存目标步数的最终 checkpoint。$(checkpoint_step_label)" >&2
        exit 1
    fi
    check_cpt_dataset verify || exit 1
fi

if checkpoint_exists "${SAVE_DIR}/lit_model.pth"; then
    if ! ensure_checkpoint_tokenizer; then
        echo "❌ 致命错误：${SAVE_DIR} 下有 lit_model.pth，但没有 tokenizer.json/tokenizer.model。"
        echo "   请在 ${CONFIG_FILE} 中设置 tokenizer_dir 指向基座模型 tokenizer 目录，或手动复制 tokenizer 文件。"
        exit 1
    fi
fi

if [ "${DENSE_TRAIN_ONLY}" = true ]; then
    echo "Dense Ulysses CPT 已完成，本次只训练。"
    exit 0
fi

if [ -n "${POST_TRAIN_EVAL_CONFIG}" ]; then
    if [ "${DENSE_ULYSSES}" != true ] && ! checkpoint_finished; then
        echo "❌ CPT 尚未保存最终 checkpoint，跳过评测。$(checkpoint_step_label)" >&2
        exit 1
    fi
    echo "🧭 [Node ${NODE_RANK}] CPT 已完成，按 ${POST_TRAIN_EVAL_CONFIG} 启动评测。"
    if [ "${DENSE_SMOKE}" = true ]; then
        # Each length has a single request and Dense evaluation uses a full model per rank.
        GPUS_PER_NODE=1
        export LITGPT_EXPECTED_WORLD_SIZE=1
        unset EVAL_LENGTHS EVAL_SUITES EVAL_MAIN MAIN_ONLY NIAH_ONLY LIMIT LONG_EVAL_LIMIT YARN_MODE DIAG_ARGS
    fi
    # eval.sh prepends the runtime paths and resolves the torchrun rank from the original node index.
    PATH="${PATH#/usr/local/cuda-12.8/bin:}" \
        LD_LIBRARY_PATH="${LD_LIBRARY_PATH#/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.8/lib64:}" \
        PYTHON_BIN="${PYTHON_BIN}" GPUS_PER_NODE="${GPUS_PER_NODE}" NODE_RANK="${NODE_INDEX}" \
        EVAL_MASTER_PORT="${EVAL_MASTER_PORT}" NIAH_MASTER_PORT="${NIAH_MASTER_PORT}" \
        EVAL_CHECKPOINT_DIR="${SAVE_DIR}" EVAL_SUITES="${EVAL_SUITES:-${CONFIG_POST_TRAIN_EVAL_SUITES}}" \
        exec bash eval.sh "${POST_TRAIN_EVAL_CONFIG}"
fi

# ==============================================================================
# 🌟 文件锁 Barrier：每个节点写独立文件，避免共享文件系统缓存问题
# ==============================================================================
BARRIER_DIR="${SAVE_DIR}/.eval_barrier_d"
mkdir -p "${BARRIER_DIR}"

echo "================================================="
echo "🎯 [Node ${NODE_RANK}] 写入 Barrier 文件，等待所有 ${NUM_NODES} 个节点就绪..."
echo "================================================="

# REPAIR_HF_CACHE=1：节点 0 先修复共享 HF 缓存（与 eval.py 的 HF_DATASETS_CACHE 相同）里不可读的
# dataset_info.json，原件留作 *.truncated；修完才写本节点的 barrier，其他节点因此在修复结束后才开始评测。
HF_DATASETS_ROOT=${HF_DATASETS_ROOT:-/home/ma-user/work/bucket-pangu-green/lihourun/data/hf_cache/hf_cache}
if [ "${REPAIR_HF_CACHE:-0}" = "1" ] && [ "${NODE_RANK}" = "0" ]; then
    echo "🛠 [Node 0] 修复 ${HF_DATASETS_ROOT} 下不可读的 dataset_info.json"
    if ! "${PYTHON_BIN}" unused/repair_dataset_info.py --scan "${HF_DATASETS_ROOT}" --write --check; then
        echo "❌ [Node 0] HF 缓存修复失败（见上方输出），不进入评测。"
        exit 1
    fi
fi

# 每个节点写自己的独立 barrier 文件（文件存在性比文件内容跨节点可见更快）
touch "${BARRIER_DIR}/node_${NODE_RANK}"

CUR_COUNT=0
LOOP_ITER=0
while [ "${CUR_COUNT}" -lt "${NUM_NODES}" ]; do
    # 统计有多少个节点的 barrier 文件已经存在
    CUR_COUNT=$(ls -1 "${BARRIER_DIR}"/node_* 2>/dev/null | wc -l)
    LOOP_ITER=$((LOOP_ITER + 1))
    echo "🔄 [Node ${NODE_RANK}] 第 ${LOOP_ITER} 轮检查: ${CUR_COUNT}/${NUM_NODES} 节点已就绪"
    sleep 5
done

echo "✅ [Node ${NODE_RANK}] 所有 ${NUM_NODES} 个节点已就绪，启动评测"

# 🌟 核心缓冲：休眠 30 秒确保 NCCL 彻底回收 + 避免 barrier 竞争
sleep 30

# 拼接 benchmark 列表（避免换行空格被解析进 task 名）。支持用环境变量覆盖；
# BENCHMARKS=none（或 NIAH_ONLY=1）跳过主评测，只跑 NIAH。
DEFAULT_BENCHMARKS="boolq,piqa,social_iqa,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},mmlu,ceval-valid,ifeval,truthfulqa_gen,truthfulqa_mc1,truthfulqa_mc2"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_2wikimqa,longbench_dureader,longbench_gov_report,longbench_hotpotqa"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_lcc,longbench_lsht,longbench_multi_news,longbench_multifieldqa_en,longbench_multifieldqa_zh"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_musique,longbench_narrativeqa,longbench_passage_count,longbench_passage_retrieval_en"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_qasper,longbench_qmsum,longbench_repobench-p,longbench_samsum,longbench_trec,longbench_triviaqa,longbench_vcsum"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_2wikimqa_e,longbench_gov_report_e,longbench_hotpotqa_e,longbench_lcc_e,longbench_multi_news_e"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_multifieldqa_en_e,longbench_passage_count_e,longbench_passage_retrieval_en_e,longbench_qasper_e"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},longbench_repobench-p_e,longbench_samsum_e,longbench_trec_e,longbench_triviaqa_e"
# 原生 32K 下的逐轮问（eval_tasks/niah_turns）与书的困惑度曲线（eval_tasks/long_ppl，数据 LONG_PPL_BOOKS）。
# 默认清单里是可选的：窗口不到 32K（4K 训练）或没设 LONG_PPL_BOOKS 时，eval.py 打印原因后跳过。
DEFAULT_OPTIONAL_BENCHMARKS="niah_turns_32k,long_ppl_books_32k"
DEFAULT_BENCHMARKS="${DEFAULT_BENCHMARKS},${DEFAULT_OPTIONAL_BENCHMARKS}"
export EVAL_OPTIONAL_TASKS=  # 按名字指定的任务必须跑
if [ -z "${BENCHMARKS:-}" ]; then
    export EVAL_OPTIONAL_TASKS=${DEFAULT_OPTIONAL_BENCHMARKS}
fi
BENCHMARKS=${BENCHMARKS:-${DEFAULT_BENCHMARKS}}
# 全部捞针评测：RULER 单针（single_1/2/3）、lm-eval 自带的多针，以及 eval_tasks/niah_cue 里改写提示的
# cue 适用边界变体。NIAH_BENCHMARKS=none 跳过；只跑一部分时写逗号分隔的任务名。
DEFAULT_NIAH_BENCHMARKS="niah_single_1,niah_single_2,niah_single_3"
DEFAULT_NIAH_BENCHMARKS="${DEFAULT_NIAH_BENCHMARKS},niah_multikey_1,niah_multikey_2,niah_multikey_3,niah_multivalue,niah_multiquery"
DEFAULT_NIAH_BENCHMARKS="${DEFAULT_NIAH_BENCHMARKS},niah_single_1_qend,niah_single_1_preamble,niah_single_1_paraphrase"
DEFAULT_NIAH_BENCHMARKS="${DEFAULT_NIAH_BENCHMARKS},niah_single_2_qend,niah_single_2_preamble,niah_single_2_paraphrase"
DEFAULT_NIAH_BENCHMARKS="${DEFAULT_NIAH_BENCHMARKS},niah_single_3_qend,niah_single_3_preamble,niah_single_3_paraphrase"
# niahLogKV: word-valued needles (no digit), the generalisation check for learned retention heads.
DEFAULT_NIAH_BENCHMARKS="${DEFAULT_NIAH_BENCHMARKS},niah_single_2_words,niah_single_2_words_qend,niah_single_2_words_paraphrase"
NIAH_BENCHMARKS=${NIAH_BENCHMARKS:-${DEFAULT_NIAH_BENCHMARKS}}

# 任务列表去掉空白和多余逗号；none / skip / off / false / 0 或只剩空白都表示跳过该阶段，
# 不会把空值交给 eval.py（否则 --benchmark 没有参数）。NIAH_ONLY=1 跳过主评测、只跑 NIAH。
normalize_benchmarks() {
    local value
    value=$(printf '%s' "$1" | tr -d '[:space:]' | tr -s ',' | sed -e 's/^,//' -e 's/,$//')
    case "$(printf '%s' "${value}" | tr '[:upper:]' '[:lower:]')" in
        ""|none|skip|off|false|0) echo none ;;
        *) echo "${value}" ;;
    esac
}
BENCHMARKS=$(normalize_benchmarks "${BENCHMARKS}")
NIAH_BENCHMARKS=$(normalize_benchmarks "${NIAH_BENCHMARKS}")
if [ "${NIAH_ONLY:-0}" = "1" ]; then
    BENCHMARKS=none
fi
for TASK_LIST in "${BENCHMARKS}" "${NIAH_BENCHMARKS}"; do
    case "${TASK_LIST}" in
        -*) echo "❌ 任务列表 '${TASK_LIST}' 以 - 开头：eval.py 的参数请放进 DIAG_ARGS，不要写在任务列表的位置。"
            exit 1 ;;
    esac
done
echo "🧭 [Node ${NODE_RANK}] 主评测: ${BENCHMARKS}"
echo "🧭 [Node ${NODE_RANK}] NIAH 评测: ${NIAH_BENCHMARKS}"

# NIAH 任务需要的 metadata：tokenizer 路径 + 测试的上下文长度（YAML 的 eval_max_seq_lengths，默认 1K-32K）。
# 长于训练长度的评测（YaRN、block_size 覆盖）在最后的长文本评测里逐档跑（见下面）；单独评测用 eval.sh。
EVAL_MAX_SEQ_LENGTHS=$(python - "${CONFIG_FILE}" <<'EOF'
import json
import os
import sys

import yaml


def load(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "config" in cfg:
        base = load(os.path.join(os.path.dirname(path), cfg.pop("config")))
        cfg = {**base, **cfg}
    return cfg


print(json.dumps([int(x) for x in load(sys.argv[1]).get("eval_max_seq_lengths") or [1024, 2048, 4096, 8192, 16384, 32768]]))
EOF
)
META='{"pretrained": "'"${SAVE_DIR}"'", "max_seq_lengths": '"${EVAL_MAX_SEQ_LENGTHS}"'}'

# 评测结果：rank0 写入 JSON（带时间戳），与 litgpt evaluate 惯例一致放在 checkpoint 下 evaluate/
EVAL_OUTPUT_DIR="${SAVE_DIR}/evaluate"
# 用 tokenizer 生成样本或截断提示的任务（RULER、niah_turns、long_ppl、infinitebench）也在主评测里时，主评测同样要 metadata（同 eval.sh）。
MAIN_METADATA_ARGS=()
if [ "${BENCHMARKS}" != "none" ] && [[ "${BENCHMARKS}" == *niah_* || "${BENCHMARKS}" == *ruler* || "${BENCHMARKS}" == *long_ppl* \
        || "${BENCHMARKS}" == *infinitebench* ]]; then
    MAIN_METADATA_ARGS=(--metadata "${META}")
fi

if [ "${BENCHMARKS}" != "none" ] && [ -n "${BENCHMARKS}" ]; then
    "${PYTHON_BIN}" -m torch.distributed.run \
        --nnodes=${NUM_NODES} \
        --nproc_per_node=${GPUS_PER_NODE} \
        --node_rank=${NODE_RANK} \
        --master_addr=${MASTER_ADDR} \
        --master_port=${EVAL_MASTER_PORT} \
        eval.py \
        --checkpoint_dir ${SAVE_DIR} \
        --benchmark "${BENCHMARKS}" \
        --output_path "${EVAL_OUTPUT_DIR}" \
        "${MAIN_METADATA_ARGS[@]}" \
        ${EVAL_LOG_KV_ARGS} "${V2_EVAL_ARGS[@]}" \
        ${DIAG_ARGS} \
        ${TOKENIZER_ARGS}

    EVAL_STATUS=$?
    if [ $EVAL_STATUS -ne 0 ]; then
        echo "❌ [Node ${NODE_RANK}] 主评测阶段崩溃 (Exit Code: $EVAL_STATUS)！"
        exit $EVAL_STATUS
    fi
else
    echo "⏩ [Node ${NODE_RANK}] 跳过主评测 BENCHMARKS=${BENCHMARKS}"
fi

if [ "${NIAH_BENCHMARKS}" != "none" ] && [ -n "${NIAH_BENCHMARKS}" ]; then
    "${PYTHON_BIN}" -m torch.distributed.run \
        --nnodes=${NUM_NODES} \
        --nproc_per_node=${GPUS_PER_NODE} \
        --node_rank=${NODE_RANK} \
        --master_addr=${MASTER_ADDR} \
        --master_port=${NIAH_MASTER_PORT} \
        eval.py \
        --checkpoint_dir ${SAVE_DIR} \
        --benchmark "${NIAH_BENCHMARKS}" \
        --metadata "${META}" \
        --output_path "${EVAL_OUTPUT_DIR}" \
        ${EVAL_LOG_KV_ARGS} "${V2_EVAL_ARGS[@]}" \
        ${DIAG_ARGS} \
        ${TOKENIZER_ARGS}

    EVAL_STATUS=$?
    if [ $EVAL_STATUS -ne 0 ]; then
        echo "❌ [Node ${NODE_RANK}] NIAH 评测阶段崩溃 (Exit Code: $EVAL_STATUS)！"
        exit $EVAL_STATUS
    fi
else
    echo "⏩ [Node ${NODE_RANK}] 跳过 NIAH 评测 NIAH_BENCHMARKS=${NIAH_BENCHMARKS}"
fi

# ==============================================================================
# 长文本评测（训练后接着跑，见 long_eval_plan.py）：32K–1M 逐档，每档窗口为长度 + 1024，YaRN 按长度取
# 倍数（YARN_MODE=fixed 时都用最长一档的倍数）。NIAH 阶段跑 RULER，主阶段跑 BABILong、long_ppl、long_ppl_books、
# niah_turns、longbench2 与 256K 及以下的 InfiniteBench，每个任务 LONG_EVAL_LIMIT（默认 100）条，结果写到
# evaluate/long<L>（fixed：evaluate/yarn<F>/long<L>）。
#   EVAL_LENGTHS=none 关掉；EVAL_LENGTHS=64k,256k 只测这些长度（默认 YAML 的 eval_lengths，否则全部）；
#   EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench 只跑这些类；NIAH_ONLY=1 只跑 RULER。
# 上面主线已经测过的（主评测的任务、NIAH 阶段在各自长度上的捞针）不再重测，32K 档只补其余的任务。训练长度不到 32K 的
# checkpoint 跳过（YaRN 以 32K 为原长）。LongBench v2 只读 LONGBENCH2_DIR 的普通文件，缺数据时报错。
# 其它数据由 LONG_PPL_DATA、LONG_PPL_BOOKS、BABILONG_DATASET、INFINITEBENCH_DIR 或 YAML 同名小写键给出；
# long_ppl / long_ppl_books / InfiniteBench 在默认类别下缺数据时打印原因后跳过。
# ==============================================================================
LONG_EVAL_SETTINGS=$(python - "${CONFIG_FILE}" "${BENCHMARKS}" "${NIAH_BENCHMARKS}" "${EVAL_MAX_SEQ_LENGTHS}" <<'LONG_EVAL_PY'
import json
import os
import shlex
import sys

import yaml

from long_eval_plan import LENGTHS


def load(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "config" in cfg:
        base = load(os.path.join(os.path.dirname(path), cfg.pop("config")))
        cfg = {**base, **cfg}
    return cfg


cfg = load(sys.argv[1])
main, niah, lengths = sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
done = [t for t in main.split(",") if t and main != "none"]
done += [f"{t}@{n}" for t in niah.split(",") if t and niah != "none" for n in lengths]
values = dict(
    TRAIN_CONTEXT=int(float(cfg.get("context_length") or cfg.get("max_seq_length") or 32768)),
    CONFIG_EVAL_LENGTHS=",".join(str(x) for x in (LENGTHS if cfg.get("eval_lengths") is None else cfg["eval_lengths"])),
    CONFIG_LONG_PPL_DATA=cfg.get("long_ppl_data") or "",
    CONFIG_LONG_PPL_BOOKS=cfg.get("long_ppl_books") or "",
    CONFIG_BABILONG_DATASET=cfg.get("babilong_dataset") or "",
    CONFIG_INFINITEBENCH_DIR=cfg.get("infinitebench_dir") or "",
    LONG_EVAL_SKIP=",".join(done),
)
for name, value in values.items():
    print(f"{name}={shlex.quote(str(value))}")
LONG_EVAL_PY
) || exit 1
eval "${LONG_EVAL_SETTINGS}"
LONG_EVAL_LENGTHS=${EVAL_LENGTHS:-${CONFIG_EVAL_LENGTHS}}
case "$(printf '%s' "${LONG_EVAL_LENGTHS}" | tr '[:upper:]' '[:lower:]')" in
    none|off|false|0) LONG_EVAL_LENGTHS="" ;;
esac
if [ -z "${LONG_EVAL_LENGTHS}" ]; then
    echo "⏩ [Node ${NODE_RANK}] 跳过长文本评测 EVAL_LENGTHS=${EVAL_LENGTHS}"
elif [ "${TRAIN_CONTEXT}" -lt 32768 ]; then
    echo "⏩ [Node ${NODE_RANK}] 跳过长文本评测：训练长度 ${TRAIN_CONTEXT} 不到 32K（长文本的 YaRN 以 32K 为原长；要测请用 eval.sh）"
else
    LONG_PPL_DATA=${LONG_PPL_DATA:-${CONFIG_LONG_PPL_DATA}}
    LONG_PPL_BOOKS=${LONG_PPL_BOOKS:-${CONFIG_LONG_PPL_BOOKS}}
    BABILONG_DATASET=${BABILONG_DATASET:-${CONFIG_BABILONG_DATASET}}
    INFINITEBENCH_DIR=${INFINITEBENCH_DIR:-${CONFIG_INFINITEBENCH_DIR}}
    if [ -n "${LONG_PPL_DATA}" ]; then export LONG_PPL_DATA; fi
    if [ -n "${LONG_PPL_BOOKS}" ]; then export LONG_PPL_BOOKS; fi
    if [ -n "${BABILONG_DATASET}" ]; then export BABILONG_DATASET; fi
    if [ -n "${INFINITEBENCH_DIR}" ]; then export INFINITEBENCH_DIR; fi
    LONG_EVAL_PLAN=$("${PYTHON_BIN}" long_eval_plan.py "${LONG_EVAL_LENGTHS}" "${EVAL_SUITES:-}" "${YARN_MODE:-per_length}" \
        "${NIAH_ONLY:-0}" "" "${EVAL_OUTPUT_DIR}" "${LONG_EVAL_SKIP}") || exit 1
    mapfile -t LONG_EVAL_PASSES <<< "${LONG_EVAL_PLAN}"
    echo "🧭 [Node ${NODE_RANK}] 长文本评测 (YARN_MODE=${YARN_MODE:-per_length}, EVAL_SUITES=${EVAL_SUITES:-all}):"
    printf '   %s\n' "${LONG_EVAL_PASSES[@]}"
    for PASS in "${LONG_EVAL_PASSES[@]}"; do
        [ -n "${PASS}" ] || continue
        IFS='|' read -r PASS_OUTPUT PASS_OVERRIDES PASS_LENGTHS PASS_MAIN PASS_NIAH PASS_OPTIONAL <<< "${PASS}"
        export EVAL_OPTIONAL_TASKS=${PASS_OPTIONAL}
        PASS_META='{"pretrained": "'"${SAVE_DIR}"'", "max_seq_lengths": '"${PASS_LENGTHS}"'}'
        for STAGE in main niah; do
            if [ "${STAGE}" = main ]; then
                PASS_TASKS=${PASS_MAIN}; PASS_PORT=${EVAL_MASTER_PORT}
            else
                PASS_TASKS=${PASS_NIAH}; PASS_PORT=${NIAH_MASTER_PORT}
            fi
            [ "${PASS_TASKS}" != "none" ] || continue
            echo "🧭 [Node ${NODE_RANK}] 长文本 ${PASS_OUTPUT} ${STAGE}: ${PASS_TASKS} | ${PASS_OVERRIDES}"
            "${PYTHON_BIN}" -m torch.distributed.run \
                --nnodes=${NUM_NODES} \
                --nproc_per_node=${GPUS_PER_NODE} \
                --node_rank=${NODE_RANK} \
                --master_addr=${MASTER_ADDR} \
                --master_port=${PASS_PORT} \
                eval.py \
                --checkpoint_dir ${SAVE_DIR} \
                --benchmark "${PASS_TASKS}" \
                --metadata "${PASS_META}" \
                --output_path "${PASS_OUTPUT}" \
                --config_overrides "${PASS_OVERRIDES}" \
                --limit "${LONG_EVAL_LIMIT:-100}" \
                ${EVAL_LOG_KV_ARGS} "${V2_EVAL_ARGS[@]}" \
                ${DIAG_ARGS} \
                ${TOKENIZER_ARGS}
            EVAL_STATUS=$?
            if [ $EVAL_STATUS -ne 0 ]; then
                echo "❌ [Node ${NODE_RANK}] 长文本评测 ${PASS_OUTPUT} ${STAGE} 崩溃 (Exit Code: $EVAL_STATUS)！"
                exit $EVAL_STATUS
            fi
        done
    done
fi

# 清理 barrier 目录（rank 0 负责）
if [ ${NODE_RANK} -eq 0 ] && [ -d "${BARRIER_DIR}" ]; then
    rm -rf "${BARRIER_DIR}"
fi

echo "================================================="
echo "🎊 [Node ${NODE_RANK}] 全部流水线 (Training + Evaluation) 执行完美结束！"
echo "================================================="

set +x
