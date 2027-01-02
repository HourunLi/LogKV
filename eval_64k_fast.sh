#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

arms=(fast compact)
if (( $# == 1 )) && [[ $1 == --with-ref ]]; then
    arms=(ref fast compact)
elif (( $# )); then
    echo "Usage: $0 [--with-ref]" >&2
    exit 2
fi

root=/home/ma-user/work/bucket-pangu-green/lihourun/efficiency/64k/logkv_ab
flags=(LOGKV_EVAL_SHARED_POS LOGKV_PREFILL_PAGE_PLAN LOGKV_ALPHA_PREFETCH_K_ONLY
       LOGKV_FUSED_LADDER_READ LOGKV_FUSED_LADDER_MOVE LOGKV_DECODE_GQA)
# eval.py uses setdefault for fast flags, so inherited values would contaminate the comparison.
unset "${flags[@]}" LOGKV_PREFILL_PROFILE_DIR DIAG_ARGS
for arm in "${arms[@]}"; do
    result="$root/$arm/long64k/niah/eval_results.json"
    old=""
    if [[ -f "$result" ]]; then old=$(cksum < "$result"); fi
    fast=1
    compact=0
    if [[ $arm == ref ]]; then fast=0; fi
    if [[ $arm == compact ]]; then compact=1; fi
    echo "===== 64K RULER $arm ====="
    CUDA_VISIBLE_DEVICES=0 GPUS_PER_NODE=1 MA_NUM_HOSTS=1 LITGPT_EXPECTED_WORLD_SIZE=1 \
        MAIN_EVAL_MASTER_PORT=29610 NIAH_EVAL_MASTER_PORT=29611 \
        MAIN_ONLY=0 NIAH_ONLY=0 YARN_MODE=per_length LOGKV_EVAL_MLP_CHUNK=2048 \
        EVAL_MAIN=0 EVAL_LENGTHS=64k EVAL_SUITES=ruler LIMIT=2 \
        LOGKV_ROUTE_OVERLAP=0 LOGKV_EVAL_FAST="$fast" LOGKV_COMPACT_RECENT="$compact" \
        LOGKV_EVAL_TOKEN_HASH=1 EVAL_OVERWRITE=1 EVAL_BARRIER_TAG="eff_dh_64k_$arm" \
        EVAL_OUTPUT_ROOT="$root/$arm" \
        bash eval.sh exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand.yaml
    if [[ ! -s "$result" || "$old" == "$(cksum < "$result")" ]]; then
        echo "STOP $arm: missing or unchanged $result" >&2
        exit 1
    fi
done

"${PYTHON_BIN:-python3}" - "$root" "${flags[*]}" "${arms[@]}" <<'PY'
import json
import math
import re
import sys
from pathlib import Path

if not __debug__:
    raise SystemExit("Use Python without -O or PYTHONOPTIMIZE")
root, flags, *arms = sys.argv[1:]
n = 13
summaries = {}
for arm in arms:
    path = Path(root) / arm / "long64k/niah/eval_results.json"
    d = json.loads(path.read_text())
    m = d["inference_metrics"]
    expected = set() if arm == "ref" else set(flags.split())
    if arm == "compact":
        expected.add("LOGKV_COMPACT_RECENT")
    assert set(m["requested_logkv_optimizations"]) == expected, (arm, "flags")
    assert d["log_kv_ablation"] == "dh_exact_first_all_on_demand" and d["log_kv_B_prime"] == 354, arm
    assert d["ulysses_size"] == 1 and d["log_kv_recent_size"] == d["log_kv_prefill_block"] == 2048, arm
    fields = ("checkpoint_dir", "benchmark", "metadata", "inference_mlp_chunk_size", "eval_prefill_chunk", "git_commit", "git_dirty")
    config = {k: v for k, v in d.items() if k in fields or k.startswith("log_kv_")}
    kv = d["cache_budget"]["persistent_cache_bytes"]
    assert kv == 3984536448 - (453574656 if arm == "compact" else 0), (arm, "KV bytes", kv)
    rows = {}
    for r in m["generate_until"]:
        parts = dict(s.split("=", 1) for s in r["sample_id"].split("|") if "=" in s)
        key = parts["task"], int(parts["doc"])
        assert key not in rows and r["rank"] == 0, (arm, key)
        assert r["decode_tokens"] == max(0, r["generated_tokens"] - 1), (arm, key)
        for k in ("prompt_token_sha256", "generated_token_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", r[k]), (arm, key, k)
        rows[key] = r
    tasks = {task for task, doc in rows}
    assert len(tasks) == n and set(rows) == {(t, i) for t in tasks for i in (0, 1)}, (arm, list(rows))
    if arm == arms[0]:
        first_config, first_rows = config, rows
    else:
        assert config == first_config, (arm, "configuration or version differs")
        assert rows.keys() == first_rows.keys(), (arm, "sample IDs")
        for k in ("prompt_len", "prompt_token_sha256", "generated_tokens", "generated_token_sha256", "decode_tokens"):
            bad = [key for key in rows if rows[key][k] != first_rows[key][k]]
            if bad:
                raise SystemExit(f"STOP {arm} {k} differs in {bad}")

    # doc=0 warms up each task and participates only in parity checks.
    warm = [rows[t, 1] for t in sorted(tasks)]
    def total(k):
        return sum(r[k] for r in warm)
    pre, dec, count = total("prefill_time_s"), total("decode_time_s"), total("decode_tokens")
    peak = max(r["peak_memory_allocated_bytes"] for r in warm)
    assert pre > 0 and count > 0 and dec > 0 and peak > 0, arm
    summaries[arm] = (peak / 2**30, kv / 2**30, pre / n, total("prompt_len") / pre, 1000 * dec / count, count)
    assert all(map(math.isfinite, summaries[arm])), arm

print("Matched", 2*n, "prompts and generated token sequences per arm, including warm-up")
if "ref" not in arms:
    print("No reference run. Output parity against the original path is unverified.")
print("Commit", d.get("git_commit"), "dirty", d.get("git_dirty"))
print("Arm N Peak_GiB KV_GiB TTFT_s Prefill_tok_s Decode_ms_tok Decode_tokens")
for arm, (peak, kv, ttft, throughput, ms, count) in summaries.items():
    print(f"{arm} {n} {peak:.5f} {kv:.5f} {ttft:.5f} {throughput:.2f} {ms:.5f} {count}")
PY
