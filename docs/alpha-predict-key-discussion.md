# Alpha admission experiments and next decisions

**2026-12-14. Keep native `cache` as the reference.** Hybrid improved one 1.7B batch and regressed on an 8B batch. The local 10% discount rescued three spans in isolated updates and zero answers in generation. The next decision depends on the [four 8B evaluations already launched](../README.md#alpha-长评结果回收与研究计划). The numbers below come from run summaries and per-sample reports. The original prompts, model outputs and traces remain on ModelArts.

## What each comparison tests

[Alpha](alpha-logkv.md) selects whole spans before archival. Each layer uses its own K/V and pre-flush centroids. The native score combines normalized within-span K/V variance and [Beta novelty](beta-logkv.md). Closed incumbents get a 1.1 multiplier. After mandatory spans, the selector tries candidates in order. If space is short, it collects low-density victims until the candidate fits. The incoming density times length must strictly exceed the sum of the victims’ density times length.

- `predict_key` uses an EMA of earlier candidate keys in position order within the current flush (decay 0.9). It normalizes squared prediction error by key energy, averages the largest quarter of token errors per span and group (at least one), then averages the two highest group scores. Pure predictive admission changes order, victims and valuation together.
- Hybrid changes only the attempt order. Native scores still price the swap and select victims. A shorter span can rank higher yet lose to the total cost of the whole spans needed to make room.
- The diagnostic `relax10` keeps native order and valuation. It discounts the eviction cost for a specific subset of candidates. The budget and capacity check stay unchanged.
- `variance` omits Beta novelty and averages K/V variance scores across groups. The oracle promotes known target spans for diagnosis. Neither the oracle nor final-layer token surprisal drives these comparisons.

[Selector](../litgpt/alpha_log_kv.py) · [Trace and archived replay](../unused/niah_needle_trace.py) · [1.7B configuration](../exp/qwen1.7b-32k/arc_gamma_k12_b128_p1024_2k.yaml)

## Paired generation at 32K and P1024

Each row compares the same prompts within a batch. Retention counts sample–layer pairs holding the complete answer at the end of prefill. IDs are local to each batch.

| Batch and policy vs cache | Correct | Rescued / regressed | Full-answer retention | Gained / lost |
|---|---:|---:|---:|---:|
| 1.7B K12, first 32, pure predictive | 8 → 4 | 0 / 4 | 187 → 126 of 896 | 52 / 113 |
| 1.7B K12, seed 42, pure predictive | 4 → 4 | 0 / 0 | 169 → 119 of 896 | 39 / 89 |
| 1.7B K12, seed 42, Hybrid | 4 → 6 | 2 / 0 | 169 → 127 of 896 | 30 / 72 |
| 8B K12 checkpoint, K24 routing, Hybrid | 52 → 47 | 5 / 10 | 321 → 282 of 2,304 | 52 / 91 |

The first 32 regressed on #7, #8, #15 and #25. Their rendered prompts were unavailable for exact replay. Seed 42 is a new batch. Its three arms were joined by `prompt_hash`. Hybrid gained 56 and lost 48 full-answer pairs against pure predictive admission, rescuing the same two answers as against cache.

| Seed-42 rescue | Full layers, cache → Hybrid | Added layers | Lost layers | Correct output |
|---|---:|---|---|---|
| #3 | 11 → 9 | 8, 20, 21 | 9, 23, 24, 25, 27 | 8835373 |
| #28 | 17 → 14 | 20, 25 | 3, 7, 15, 17, 26 | 9874152 |

In these two cases the tracked answer was either fully present (7/7) or absent in each layer. Layer 20 is a shared observation. Two selected rescues cannot establish that it caused either answer. On 8B, Hybrid rescued #6, #11, #17, #39 and #40, and regressed on #7, #8, #9, #25, #29, #43, #45, #46, #47 and #63.

The preliminary long-evaluation observations involve different comparisons. K12 Hybrid looked better than the older copy-pool policies, which also change candidate construction, timing, group sharing and duplicate representation. K24 Hybrid looked close to K24 native Alpha, with a possible native advantage. Neither observation supplies paired task-by-length counts. Use the same routing and Alpha pool to isolate attempt order.

## Why ranking and retention diverged

An earlier independent 32-prompt trace had 29 comparable prompts × 28 layers. Prompts #3, #10 and #23 had no comparable first competition. The trace ranks the best span overlapping the needle sentence and adds the lengths of all overlapping spans to the token mass ranked strictly higher. This estimate can miss the rank of the answer digits and the cost of whole-span swaps.

| First competition | Median tokens needed | Fits P1024 | Predictive gained / lost vs row | Prompts positive / tied / negative |
|---|---:|---:|---:|---:|
| cache | 1,245 | 18% | 148 / 47 | 22 / 1 / 6 |
| variance | 1,576 | 10% | 193 / 20 | 28 / 0 / 1 |
| predict_key | 1,430 | 31% | — | — |

The net gains were 101 sample–layer pairs over cache and 173 over variance. The median got worse against cache even as more estimates fit P1024. At P2048 the fit rates were 76% predictive and 83% native. A larger exact pool needs a real generation test under the same byte ceiling.

The same trace gave `novelty_tok` a 50% P1024 fit rate and a median of 1,032 tokens. It scores individual keys against old centroids before pooling the highest token scores. Native Beta instead compares a span mean to old centroids. A ranking result alone gives no reason to replace native admission.

**Seed-42 losses.** Of the 89 pairs held only by cache, 73 failed only at first admission, 16 only at later eviction and none at both. All 73 had sufficient evictable capacity. Their predictive median rank was in the top 41%, median score shortfall 7.96 and median proposed displacement 33 incumbent tokens. Repricing and reordering the identical incoming state with cache kept the tracked answers at that update in 62/73 cases. Eleven still failed. These are native wins to protect.

**Seed-42 gains.** For the 39 pairs held only by predictive admission, inspect the first answer miss on the native trajectory. Predictive ranking needed fewer tokens on 35 and more on four. The paired median saving was 764 tokens. Twenty pairs across 15 prompts crossed from above P1024 to within budget, 15 fit both orders and four fit neither. In the 20 crossovers, native ranking exceeded P1024 by a median 415.5 tokens. These selected cases cannot estimate the frequency of possible rescues in unseen prompts.

## The 10% discount

At each candidate, compute the sum of lengths at strictly higher effective density plus its own length for both rankings. Apply the discount to **every** candidate satisfying `cache_needed > 1024 >= predict_key_needed`. A swap then requires `native_density × length > 0.90 × native_victim_cost` and enough space. Only the diagnostic uses this rule.

At the first miss, 18 of 20 crossovers failed the threshold and two lost the answer to an accepted eviction. No attempt lacked evictable capacity. The controls were #5/L10, #22/L12 and #25/L12, where both rankings fit. Medians below cover threshold rejections only, counting each triggering swap once.

| Group | Rejections | Score margin | Free slots | Victim cost |
|---|---:|---:|---:|---:|
| Crossovers | 18 | −9.7941 | 2 | 24.5926 |
| Controls | 3 | −4.76195 | 4 | 16.2797 |

The crossovers had a larger median shortfall. Only three were within 10% of the native victim cost. In a same-state replay, each modified decision was discarded before the next flush.

| Selected updates | Changed | Answer spans gained / lost | Other spans gained / lost | Displaced incumbent tokens |
|---|---:|---:|---:|---:|
| 20 crossovers | 11 | 3 / 0 | 10 / 18 | 237 |
| 3 controls | 0 | 0 / 0 | 0 / 0 | 0 |

The three successful updates displaced 67 incumbent tokens. The other changed updates displaced 170. Counts sum positions across sample–layer updates. The small, selected control group gives no general safety guarantee.

**Live generation.** With the discount active from the start, both arms scored 0/15 on the selected prompts. There were no rescues and no correct baseline answers at risk of regression. Both arms had zero tracked span tokens and 0/7 answer tokens at the target flush end, all subsequent recorded flushes, prefill end and generation end.

| Target | Flush end | Shortfall / cost | Span retained at target flush end in both arms |
|---|---:|---:|---:|
| #6/L17 | 10239 | 1.11% | 0/22 |
| #10/L12 | 12287 | 8.34% | 0/21 |
| #17/L17 | 10239 | 9.04% | 0/20 |

Later flushes cannot explain the initial absence. Earlier decisions may have changed the state, eligibility or score margin. The target may also have entered and been evicted during the same flush. The end-of-flush snapshots cannot distinguish these explanations. Pause wider discount sweeps.

## Saved artifacts and optional three-prompt check

The seed-42 run uses `admission_ab.jsonl` as its source of prompts, hashes and checkpoint. Keep these files together on the evaluation machine. Earlier 32-prompt traces and the 8B batch have separate identities.

| File | Evidence |
|---|---|
| `hybrid_admission_ab.jsonl` | Same-prompt cache and Hybrid generation |
| `answer_retention_timeline.jsonl` | 89 losses and the 73 first-admission cases |
| `cache_gain_timeline.jsonl` | 39 gains on the cache trajectory |
| `cache_swap_margin_20plus3.jsonl` | Native first misses, victims and margins |
| `cache_swap_relax10_20plus3.jsonl` | Isolated re-selection on the same 23 updates |
| `cache_relax10_generation_ab_15.jsonl` | Live paired generation and tracked spans |

The targeted prefill replay is implemented. Its ModelArts result is unconfirmed. If the decision path matters again, check for the output first. This command needs only the archive and the 15-prompt generation file. It replays both arms on three GPUs without generating answers.

```bash
ab="${AB_JSONL:-./predict_key_s2_seed42.nh84Ec/admission_ab.jsonl}"
run_dir="$(dirname "$ab")"
GLOO_SOCKET_IFNAME=lo PYTHONHASHSEED=42 bash diag.sh --torchrun \
  --nnodes=1 --nproc-per-node=3 --master-addr=127.0.0.1 --master-port=29649 \
  unused/niah_needle_trace.py \
  --config exp/qwen1.7b-32k/arc_gamma_k12_b128_p1024_2k.yaml \
  --replay-cache-gains "$ab" --expected-gain-layers 39 \
  --relax-flush-replay "$run_dir/cache_relax10_generation_ab_15.jsonl" \
  --expected-rescued-spans 3 \
  --out "$run_dir/cache_relax10_target_flush_replay_3.jsonl"
```

Require `matches_saved_retention` in both arms before interpreting differences. Check target coverage, ranks, `tokens_needed`, eligibility, cost factor, capacity, native and effective margins, then `admitted_then_evicted` and the evicting span in the printed summary.

## Separate 1.7B budget estimate

For 32K, BF16, 28 layers and recent 2048, CPU cache allocation gives 2,031,878,912 persistent bytes at K12, P1024, B128, B′116. A proposed K24, P2048, B64, B′52 layout uses 2,026,582,656 bytes (−0.26%). Both have seven levels. This is a capacity estimate only. It changes K and P together. The [8B P0 experiment](../README.md#k24-alpha-cache-等预算对照) keeps K24 fixed and uses length-specific direct INT8 widths.
