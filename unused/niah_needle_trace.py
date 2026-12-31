"""Where do RULER niah_single_2/3 needles end up in LogKV? (GPU diagnostic)

Runs lm-eval's own NIAH samples through the model and cache that eval.py builds from an experiment
YAML. For each sample it reports:

- whether greedy decoding reproduces the value (RULER's case-insensitive substring match);
- per layer, where the needle tokens sit after prefill: Alpha exact pool, recent window, or a
  ladder entry, with the mass w of the entry that covers each needle token in each KV group;
- for every flush in which the needle span is an Alpha candidate, its rank and the exact-pool
  tokens a pure density order would need to hold it ("tokens_needed": spans that outrank it plus
  the needle itself, with the same 1.1x bonus for spans already in the pool), under the cache's
  own score and under diagnostic scores that do not change the run:
    variance     Alpha's within-span K/V variance ratio, mean over KV groups
    novelty_tok  per-token distance to the nearest live centroid, top quarter of the span's tokens
    predict_key  per-token energy-normalised error of the key vs an EMA of the keys before it in
                 stream order, top quarter of the span: the local, layer-wise analogue of surprisal
    instruction  per-token max cosine to the instruction prefix keys, top quarter of the span
    rarity       running in-document unigram surprisal of the token ids, top quarter of the span
    cue          Gamma's cue value alone (64 opening tokens), whether or not the config enables cues
    cue_guard    the same with the cue guard (line-ended opening, cues counted at most 16 times)
    query_cue    the guarded cue with the prompt's closing question (last 64 tokens) added as cues
    literal      Gamma's literal value alone, whether or not the config enables literals
- with --oracle, the needle span is forced into the exact pool at the chosen layers, which bounds
  what better selection can buy.

Score prefetching is disabled while tracing so that every selection runs inside the route.
--d8-from D7.jsonl screens the archived 128K prompts in depth-interleaved batches
with Alpha F. Only the first 16 F errors get paired gold NLL and continuous Oracle generation.
--d9-from D8.jsonl --d7-prompts D7.jsonl reuses those F errors and screens for F successes.
P3 changes the acceptance price on every live swap, including during gold-prefix scoring.
--d11-from D9.jsonl reuses both D9 arms and runs only p3_guard. A discounted swap
must beat every victim's density. Full-price swaps remain eligible.
--d12-from D11.jsonl samples eight prompts by depth. Replay only prefill under F,
P3 and D11. Only F also prices both alternatives on its own incoming pool.
--d15-from F.json P3.json reads paired 128K RULER reports. Replay only prefill
for 8 Multivalue and 8 Multiquery prompts. Write summary and target timelines
to --out and all live swaps to per-prompt streams in <output stem>.swaps/.
--d19-from P3_REPORT_OR_DIRECTORY excludes the original 200 D13 prompts and
runs paired P3 / local joint generation on fresh 128K Multivalue and Multiquery
prompts. Use the P3 YAML. --samples is per task (default 32).
--d21-from D19.jsonl replays the full-hit losses, zero-hit gains and three-hit
losses. Both live policies score all four targets at every fixed D19 prefix.
--d22b-from D19.jsonl runs both policies with greedy and width-2 beam search
on all 64 D19 prompts. Only the top sequence by mean log probability is scored.
--d23-from D19.jsonl P3_REPORT_OR_DIRECTORY repeats D22-B on 32 fresh prompts
per task, excluding both D13 and D19 by prompt hash.
--d26-from D23.jsonl replays all 64 prompts under P3, comparing standard
beam 2 with a greedy path reserved within the same two live slots.
--d28b-from D26.jsonl traces only anchored P3 on the 16 changed prompts
and two Multivalue controls, using archived standard Beam as the reference.
With --admission-ab, each prompt runs with the native selector and the selected second arm.
With --admission-score oracle, protect only native spans touching the needle's key or value
at every flush, inside the same budget. Both arms also score the gold answer under teacher
forcing (mean nats per answer token, excluding a standalone separator and EOS).
With --admission-score admission_only --ab-input ORACLE.jsonl, rerun only cache mistakes
from that archive. Protect each evidence span only on its first closed flush. --samples
must match the number of mistakes. Reuse both archived arms for the three-way report.
With --admission-score novelty_tok --ab-input ORACLE.jsonl, run only token novelty
on all archived prompts and compare generation and Answer NLL by baseline correctness.
Without --ab-input, novelty_tok runs both arms on fresh seeded prompts. Use
--held-out-from D5.jsonl to pin the checkpoint and reject repeated prompts.
--d7-from D6.jsonl runs fresh cache/novelty_tok pairs on UUIDs and Multikey at
32K and numbers at 64K and 128K. --samples is per task and length.
Add --resume-d7 to validate completed groups in --out and append the remaining groups.
--replay-d3 D3.jsonl runs only native prefill, comparing predictive, token novelty and
P3 decisions from the same incoming pool at evidence admission and eviction flushes.
Both runs use the same Alpha budget and start with an empty cache. Use --ab-input AB.jsonl
with --admission-ab --admission-score hybrid to rerun the archived prompts and compare all
three policies by prompt hash.
Use --replay-ab AB.jsonl to trace answer tokens during predict_key prefill in every layer
where only cache kept the entire answer, regardless of answer correctness. Older A/B files
can be paired with --prompts INPUT.jsonl (original RULER rows or rows with a rendered `prompt`).
Add --first-admission-timeline TIMELINE.jsonl to replay only layers with first-admission losses
and compare both scores on the exact candidates at each recorded rejection.
Use --replay-cache-gains AB.jsonl for a cache-only prefill on prompts where predict_key kept
the full answer in additional layers. Record both ranks at the first answer-token miss in each
such layer, and report how often the predictive density order fits the archived P1024 budget.
Add --cache-gain-timeline TIMELINE.jsonl to replay only the saved P1024 crossovers and any
--control-layer SAMPLE LAYER pairs. Record the native selector's actual swaps at the saved miss.
Alternatively --relax-cache-swaps takes those saved swap rows and compares two final selections
on each recorded flush. Only candidates crossing the budget under predictive ranking get a
10% discount on the eviction cost. The native selection drives every subsequent flush.
Use --relax-generation-ab with the saved relaxation results to run paired greedy generation
on the same prompts. The relaxed arm applies the budget crossover rule at every flush and
tracks the saved rescued spans through prefill and generation.
Use --relax-flush-replay with those generation results to replay only tracked prompts through
prefill and record the actual candidate decisions at their saved flushes.

    python unused/niah_needle_trace.py --config exp/qwen1.7b-32k/arc_attach_alpha_beta_k12_b128_2k.yaml \
        --hf-tokenizer <Qwen3-1.7B-Base dir> --task niah_single_2 --samples 8 --out trace.jsonl

With torchrun, --samples is shared across ranks. D15 always takes 8 per task.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import litgpt.alpha_log_kv as al  # noqa: E402
from litgpt.log_kv_cache import LogStructuredKVCache  # noqa: E402
from long_eval_plan import ORIGINAL, overrides_for  # noqa: E402
from unused import niah_pool_dynamics as dynamics  # noqa: E402

D7_GROUPS = (("niah_single_3", 32768), ("niah_multikey_1", 32768),
             ("niah_single_2", 65536), ("niah_single_2", 131072))

NEEDLE_RE = re.compile(r"One of the special magic (?:numbers|uuids) for ([^.\r\n]+?) is: (\S+)\.")
INSTRUCTION_END = "\n"  # The RULER instruction is the first line of the prompt.
SCORES = ("cache", "variance", "novelty_tok", "predict_key", "instruction", "rarity", "cue", "cue_guard", "query_cue", "literal")
CUE_TOKENS = 64  # The diagnostic cue score's opening region (the cache uses its own setting).
KEY_EMA_DECAY = 0.9  # predict_key: EMA weight on earlier keys (lambda^gap); most weight on the nearest.
MODELARTS_MOUNTS = (Path("/home/ma-user/work/bucket-pangu-green/lihourun"), Path("/data/lihourun"))
_ACTIVE: list = [None]  # The tracer the class-level patches report to.


def _top_quarter(values, lengths):
    """Mean of the top quarter (at least one) of each span's token values; values [G, n_tok]."""
    out = []
    for part in torch.split(values, lengths, dim=1):
        k = max(1, part.size(1) // 4)
        out.append(part.topk(k, dim=1).values.mean(1))
    return torch.stack(out, 1)  # [G, n_spans]


def _top_groups(per_group):
    return per_group.topk(min(2, per_group.size(0)), dim=0).values.mean(0)


def _predict_key_error(x, positions):
    """Causal key self-information: energy-normalised squared error of each key against an EMA of
    the keys before it in stream order. High where a key is unpredictable from its left context --
    the local, layer-wise analogue of surprisal. x [G, n_tok, D]; positions [n_tok]; out [G, n_tok].

    Context is this flush's candidate keys at earlier positions, which is exactly the set the span
    rank competes against. A persistent per-(layer, group) EMA carried across flushes would widen
    the context but needs extra ordered state; this within-flush form is the cheapest first look.
    """
    n = x.size(1)
    if n < 2:
        return x.new_zeros(x.size(0), n)
    order = np.argsort(positions, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(n)
    xs = x[:, torch.as_tensor(order, device=x.device)]  # [G, n, D] in stream order
    i = torch.arange(n, device=x.device)
    gap = (i[:, None] - i[None, :] - 1).clamp_min(0).float()
    w = torch.where(i[:, None] > i[None, :], KEY_EMA_DECAY ** gap, torch.zeros((), device=x.device))
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)  # convex combo of earlier keys; row 0 is zero
    pred = torch.einsum("ij,gjd->gid", w, xs)
    err = (xs - pred).square().mean(-1) / xs.square().mean(-1).clamp_min(1e-12)  # [G, n]
    err[:, 0] = 0.0  # first archived token has no left context
    return err[:, torch.as_tensor(inv, device=x.device)]  # back to candidate order


def _predict_key_span_scores(keys, positions, lengths):
    return _top_groups(_top_quarter(_predict_key_error(keys, positions), lengths))


def _novelty_tok_scores(x, lengths, centroids, centroid_valid):
    if centroids is None or centroid_valid is None or not bool(centroid_valid[0].any()):
        return None
    c, valid = centroids[0].float(), centroid_valid[0]
    energy = x.square().mean(-1).clamp_min(1e-12)
    dist = energy[..., None] + c.square().mean(-1)[:, None, :] - 2 * (x @ c.transpose(1, 2)) / x.size(-1)
    dist = dist.masked_fill(~valid[:, None, :], float("inf")).amin(-1).clamp_min(0) / energy
    return _top_groups(_top_quarter(dist[valid.any(-1)], lengths))


def swap_attempt_details(span, attempt, spans, old, densities):
    total_score = densities[span] * len(spans[span])
    victims = [dict(span=i, positions=spans[i], incumbent=bool(old[i]), cost=densities[i] * len(spans[i]))
               for i in attempt["victims"]]
    return dict(room_tokens=attempt["room"], available_tokens=attempt["available"], victims=victims,
                eviction_cost=attempt["cost"], score_margin=total_score - attempt["cost"],
                accepted=attempt["accepted"])


def compare_admission(cut, predict_scores, cache_scores, budget, sink_tokens, answer_positions):
    lengths = cut.length_rows[0].tolist()
    positions = cut.positions[0][cut.token_rows[0]]
    spans = [p.tolist() for p in np.split(positions, np.cumsum(lengths)[:-1])]
    answers = [answer_positions.intersection(span) for span in spans]
    targets = {i: dict(span=i, positions=spans[i], answer_positions=sorted(tokens))
               for i, tokens in enumerate(answers) if tokens}
    if set().union(*answers) != answer_positions:
        raise RuntimeError("recorded answer positions were not all candidates at the replayed flush")

    selections = {}
    for policy, scores in (("predict_key", predict_scores), ("cache", cache_scores)):
        trace = []
        selection = al.choose_spans(cut, scores, budget, sink_tokens, diagnostics=trace)
        selections[policy] = selection
        densities, attempts = trace[0]["densities"], trace[0]["attempts"]
        ranked = sorted(range(len(spans)), key=lambda i: (-densities[i], i))
        ranks = {i: rank for rank, i in enumerate(ranked, start=1)}
        attempt_ranks = {i: rank for rank, i in enumerate(attempts, start=1)}
        selected = set(selection.positions[0])
        for i, target in targets.items():
            kept = answers[i] <= selected
            total_score = densities[i] * lengths[i]
            detail = dict(rank=ranks[i], attempt_rank=attempt_ranks.get(i), density=densities[i],
                          total_score=total_score, kept=kept)
            attempt = attempts.get(i)
            if attempt is not None:
                detail.update(swap_attempt_details(i, attempt, spans, cut.old_rows[0], densities))
                if not attempt["accepted"]:
                    detail["rejection"] = "capacity" if attempt["available"] < lengths[i] else "score_threshold"
                if attempt["accepted"] and not kept:
                    detail["displaced_by_span"] = next(j for j, swap in attempts.items()
                                                       if swap["accepted"] and i in swap["victims"])
            target[policy] = detail
    return selections["predict_key"], list(targets.values())


def describe_cache_miss(span_pos, old, answer_spans, answers, selection, diagnostics):
    spans = [p.tolist() for p in span_pos]
    selected = set(selection.positions[0])
    attempts, densities = diagnostics["attempts"], diagnostics["densities"]
    misses = []
    for span in answer_spans:
        lost = (answers - selected).intersection(spans[span])
        if not lost:
            continue
        evictor = next((i for i, a in attempts.items() if a["accepted"] and span in a["victims"]), None)
        trigger = span if evictor is None else evictor
        attempt = attempts[trigger]
        if evictor is not None:
            reason = "evicted"
        elif attempt["available"] < len(spans[span]):
            reason = "capacity"
        else:
            reason = "score_threshold"
        detail = swap_attempt_details(trigger, attempt, spans, old, densities)
        if reason == "capacity":
            detail["score_margin"] = None
        # An incumbent appears in the attempt order only if the mandatory tail displaced it first.
        misses.append(dict(answer_span=span, answer_positions=sorted(lost), answer_incumbent=bool(old[span]),
                           trimmed_for_mandatory=bool(old[span] and span in attempts),
                           reason=reason, trigger_span=trigger, trigger_positions=spans[trigger],
                           **detail))
    return misses


def per_span_tokens_needed(density, lengths):
    """Token mass at strictly higher density plus the candidate's own length, as in _record."""
    descending = np.argsort(-density)
    sorted_negative = -density[descending]
    prefix = np.r_[0, np.cumsum(np.asarray(lengths)[descending])]
    return prefix[np.searchsorted(sorted_negative, -density, side="left")] + lengths


def choose_relaxed_spans(cut, host, budget, sink_tokens, needed, *, diagnostics=None):
    qualified = (needed["cache"] > budget) & (needed["predict_key"] <= budget)
    selection = al.choose_spans(cut, host, budget, sink_tokens,
                                diagnostics=diagnostics,
                                swap_cost_factors=np.where(qualified, 0.9, 1.0).tolist())
    return selection, qualified


def replay_relaxed_swaps(cut, host, budget, sink_tokens, baseline, needed, span_pos, old_positions, answers, ids):
    alternative, qualified = choose_relaxed_spans(cut, host, budget, sink_tokens, needed)
    native, relaxed = set(baseline.positions[0]), set(alternative.positions[0])
    old_positions = set(old_positions)
    added, lost = [], []
    for i, span in enumerate(span_pos):
        positions = span.tolist()
        before, after = positions[0] in native, positions[0] in relaxed
        if before == after:
            continue
        detail = dict(span=i, positions=positions, token_ids=ids[span].tolist(),
                      answer_positions=sorted(answers.intersection(positions)),
                      preflush_pool_positions=sorted(old_positions.intersection(positions)),
                      eligible=bool(qualified[i]), cache_tokens_needed=int(needed["cache"][i]),
                      predict_key_tokens_needed=int(needed["predict_key"][i]))
        (added if after else lost).append(detail)
    return dict(cost_factor=0.9, eligible_spans=int(qualified.sum()), added_spans=added, lost_spans=lost,
                displaced_preflush_positions=sorted((native - relaxed) & old_positions))


def describe_flush_candidates(cut, selection, density, needed, diagnostics, budget, relaxed):
    """Use the live selector's attempt order, including swaps later undone in the same flush."""
    lengths = cut.length_rows[0]
    positions = cut.positions[0][cut.token_rows[0]]
    spans = [p.tolist() for p in np.split(positions, np.cumsum(lengths)[:-1])]
    old = cut.old_rows[0]
    kept = set(selection.positions[0])
    ranks = {name: np.searchsorted(np.sort(-score), -score, side="left") + 1 for name, score in density.items()}
    attempts = diagnostics["attempts"]
    evictions = {}
    for span, attempt in attempts.items():
        if attempt["accepted"]:
            for victim in attempt["victims"]:
                evictions[victim] = span
    order = {span: i for i, span in enumerate(attempts, 1)}
    candidates = []
    for span, pos in enumerate(spans):
        eligible = bool(needed["cache"][span] > budget >= needed["predict_key"][span])
        factor = 0.9 if relaxed and eligible else 1.0
        candidate = dict(span=span, positions=pos, incumbent=bool(old[span]), kept=pos[0] in kept,
                         ranks={name: int(value[span]) for name, value in ranks.items()},
                         tokens_needed={name: int(value[span]) for name, value in needed.items()},
                         eligible_for_relax10=eligible, cost_factor=factor, attempt=None,
                         evicted_by_span=evictions.get(span))
        if span in attempts:
            attempt = attempts[span]
            detail = swap_attempt_details(span, attempt, spans, old, diagnostics["densities"])
            capacity_ok = attempt["available"] >= len(pos)
            detail.update(order=order[span], capacity_ok=capacity_ok)
            if capacity_ok and attempt["victims"]:
                detail["effective_threshold"] = detail["eviction_cost"] * factor
                detail["effective_margin"] = diagnostics["densities"][span] * len(pos) - detail["effective_threshold"]
            candidate["attempt"] = detail
        candidates.append(candidate)
    return candidates


def d4_decision(i, spans, old, kept, diagnostics, partial=False):
    """Separate the local price test from the result after the entire flush."""
    density, attempts = diagnostics["densities"], diagnostics["attempts"]
    higher = [j for j, d in enumerate(density) if d > density[i]]
    size = len(spans[i])
    detail = dict(rank=1 + len(higher), tokens_needed=size + sum(len(spans[j]) for j in higher),
                  density=density[i], total_score=density[i] * size, kept=spans[i][0] in kept)
    if i in attempts:
        a = attempts[i]
        detail.update(swap_attempt_details(i, a, spans, old, density))
        detail["attempt_rank"] = list(attempts).index(i) + 1
        detail["capacity_ok"] = a["available"] >= size
        price = al.consumed_swap_cost(a["cost"], a["available"], size, a["victims"], density)
        detail.update(consumed_cost=price, consumed_margin=detail["total_score"] - price,
                      effective_threshold=a["threshold"])
        detail["effective_margin"] = detail["total_score"] - detail["effective_threshold"]
    if not detail["kept"]:
        for j, a in attempts.items():
            if a["accepted"] and i in a["victims"]:
                detail["evicted_by"] = dict(span=j, positions=spans[j], density=density[j],
                                            **swap_attempt_details(j, a, spans, old, density))
                if partial:
                    price = a["threshold"]
                    detail["evicted_by"].update(effective_threshold=price,
                                                effective_margin=density[j] * len(spans[j]) - price)
                break
    return detail


def d4_reason(native, incumbent, guarded=False):
    if native["kept"]:
        return "kept"
    if incumbent:
        return "later_eviction"
    if native["accepted"]:
        return "same_flush_eviction"
    if not native["capacity_ok"]:
        return "capacity"
    # Hold this exact attempt's victims fixed. Earlier P3 swaps may change them in a full replay.
    if native["consumed_margin"] <= 0:
        return "score_insufficient"
    return "density_guard" if guarded else "whole_span_threshold"


def d4_components(keys, values, centroids, valid):
    """Reference decomposition on the same top two KV groups as Beta scoring."""
    def distortion(x):
        energy = x.square().mean((1, 2))
        return (energy - x.mean(1).square().mean(-1)).clamp_min(0) / energy.clamp_min(1e-12)

    variance = (distortion(keys) + distortion(values)) * .5
    distance = (keys.mean(1)[:, None] - centroids[0].float()).square().mean(-1)
    nearest = distance.masked_fill(~valid[0], torch.inf).amin(-1)
    ratio = torch.where(valid[0].any(-1), nearest, 0.) / keys.square().mean((1, 2)).clamp_min(1e-12)
    beta = ratio / (1 + ratio)
    groups = (variance + beta).topk(min(2, len(variance))).indices
    return dict(distortion=float(variance[groups].mean()), beta_novelty=float(beta[groups].mean()))


def d4_flush(tracer, cut, k, v, host, budget, sink_tokens, centroids, valid, end, old_positions, *, f_only=False):
    trace = []
    partial = f_only and tracer.admission_score in ("p3", "p3_guard")
    guarded = partial and tracer.admission_score == "p3_guard"
    native = al.choose_spans(cut, host, budget, sink_tokens, diagnostics=trace,
                             swap_policy=tracer.admission_score if partial else "full")
    if end is None:
        return native  # Same live decision on unobserved flushes, including gold-prefix scoring.
    kept = set(native.positions[0])
    tokens, old = cut.token_rows[0], cut.old_rows[0]
    lengths = cut.length_rows[0].tolist()
    positions = cut.positions[0][tokens]
    spans = [p.tolist() for p in np.split(positions, np.cumsum(lengths)[:-1])]
    evidence = tracer.evidence_positions
    # Pending tails are already mandatory. Observe the first closed decision and any later loss.
    targets = [i for i, span in enumerate(spans) if cut.closed_rows[0][i] and not evidence.isdisjoint(span)
               and (not old[i] or span[0] not in kept)]
    if not targets:
        return native
    layer = tracer.layer_of[id(tracer.current)]
    evidence_keys = evidence - tracer.answer_positions
    rows = []
    for i in targets:
        detail = d4_decision(i, spans, old, kept, trace[0], partial=partial)
        rows.append(dict(span=i, positions=spans[i], length=lengths[i], incumbent=bool(old[i]),
                         key_positions=sorted(evidence_keys.intersection(spans[i])),
                         answer_positions=sorted(tracer.answer_positions.intersection(spans[i])),
                         reason=d4_reason(detail, old[i], guarded), **{tracer.admission_score if f_only else "cache": detail}))
    if f_only:
        # Record only the live policy, including any later loss of admitted evidence.
        tracer.d4[layer].append(dict(flush_end=end, candidates=len(spans), cold=not bool(valid.any()), targets=rows))
        return native
    x = k[0][:, torch.as_tensor(tokens, device=k.device)].float()
    starts = np.cumsum(lengths) - lengths
    predict = _predict_key_span_scores(x, positions, lengths).cpu().tolist()
    novelty = _novelty_tok_scores(x, lengths, centroids, valid)
    policies = {"predict_key": predict, "p3": host}
    if novelty is not None:
        policies["novelty_tok"] = novelty.cpu().tolist()

    for i, row in zip(targets, rows):
        block = slice(starts[i], starts[i] + lengths[i])
        values = v[0][:, torch.as_tensor(tokens[block], device=v.device)].float()
        parts = d4_components(x[:, block], values, centroids, valid)
        row.update(parts, cache_score=host[i])
    effects = {}
    for name, scores in policies.items():
        diag = []
        alt = al.choose_spans(cut, scores, budget, sink_tokens, diagnostics=diag,
                              swap_policy="p3" if name == "p3" else "full")
        selected = set(alt.positions[0])
        for row in rows:
            row[name] = d4_decision(row["span"], spans, old, selected, diag[0], partial=name == "p3")
        added, lost = selected - kept, kept - selected
        effects[name] = dict(
            other_added=sum(p[0] in added and evidence.isdisjoint(p) for p in spans),
            other_lost=sum(p[0] in lost and evidence.isdisjoint(p) for p in spans),
            evidence_gained=sorted(added & evidence), evidence_lost=sorted(lost & evidence),
            displaced_old_positions=sorted(lost.intersection(old_positions)))
    tracer.d4[layer].append(dict(flush_end=end, candidates=len(spans), targets=rows, effects=effects))
    return native


class Tracer:
    """Wraps Alpha selection; records needle ranks and optionally forces the needle in."""

    def __init__(self, oracle: str, literal_texts=None, *, admission_ab=False):
        self.oracle_spec = oracle
        self.literal_texts = literal_texts
        self.admission_ab = admission_ab
        self.admission_score = "cache"
        self.selection_flushes = 0
        self.answer_trace = {}
        self.span_watch_positions = {}
        self.target_flushes = set()
        self.cache_gain_layers = None
        self.cache_gain_targets = {}
        self.relax_cache_swaps = False
        self.answer_positions = set()
        self.evidence_positions = set()
        self.first_admissions = 0
        self.cold_flushes = 0
        self.d4 = None
        self.f_study = None
        self.admission_targets = {}
        self.admission_decisions = {}
        self.layer_of: dict[int, int] = {}
        self.current = None
        self.reset_sample(set(), 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    def reset_sample(self, needle: set[int], instruction_len: int, ids: np.ndarray, kinds: np.ndarray):
        self.needle, self.instruction_len, self.ids = needle, instruction_len, ids
        self.instruction_keys: dict[int, torch.Tensor] = {}
        self.flushes: dict[int, list[dict]] = {}
        self.cues = al.CueStream(CUE_TOKENS)
        self.guarded = al.CueStream(CUE_TOKENS, guard=True)
        self.queried = al.CueStream(CUE_TOKENS, guard=True)
        self.literals = al.LiteralStream(self.literal_texts) if self.literal_texts else None
        if len(ids):
            self.cues.ingest(ids[None], kinds[None], [0])
            self.guarded.ingest(ids[None], kinds[None], [0])
            line_end = np.zeros(int(ids.max()) + 1, dtype=bool)
            line_end[ids[kinds == 2]] = True
            self.queried.set_queries([al.query_region(ids, line_end)])
            self.queried.ingest(ids[None], kinds[None], [0])
            if self.literals is not None:
                self.literals.ingest(ids[None], [0])

    def oracle(self, layer: int) -> bool:
        spec = self.oracle_spec
        if spec == "none":
            return False
        if spec == "all":
            return True
        if spec.startswith("from:"):
            return layer >= int(spec[5:])
        if spec.startswith("layers:"):
            return layer in {int(x) for x in spec[7:].split(",")}
        raise ValueError(f"bad --oracle {spec!r}")

    def install(self, model):
        """Map this model's caches to layers and make this tracer the active one."""
        self.layer_of = {id(block.attn.kv_cache): i for i, block in enumerate(model.transformer.h)}
        _ACTIVE[0] = self
        if getattr(LogStructuredKVCache, "_niah_trace_installed", False):
            return
        route, select = LogStructuredKVCache._alpha_route_flush, al.select_spans

        def traced_route(cache, k, v, positions, positions_host, span_ends, *, record):
            tracer = _ACTIVE[0]
            tracer.current = cache
            try:
                layer = tracer.layer_of[id(cache)] if tracer.answer_trace else None
                events = tracer.answer_trace.get(layer)
                if events is not None and tracer.target_flushes and not tracer.watches_flush(positions_host[0]):
                    events = None
                if events is not None:
                    watched = tracer.span_watch_positions.get(layer, tracer.answer_positions)
                    before = watched.intersection(cache._alpha_positions[0])
                    offered = watched.intersection(positions_host[0])
                result = route(cache, k, v, positions, positions_host, span_ends, record=record)
                if events is not None and (before or offered or layer in tracer.span_watch_positions):
                    after = watched.intersection(cache._alpha_positions[0])
                    events.append(dict(flush_end=int(max(positions_host[0])), offered=sorted(offered),
                                       pool_before=sorted(before), pool_after=sorted(after)))
                return result
            finally:
                tracer.current = None

        def traced_select(k, v, old_spans, old_positions, new_positions, *args, hybrid=False, alpha_score="cache",
                          swap_policy="full", **kwargs):
            tracer = _ACTIVE[0]
            if swap_policy != "full":
                raise ValueError("Admission diagnostics require the full-price baseline YAML")
            if tracer.f_study:
                if alpha_score != "novelty_tok" or hybrid:
                    raise ValueError("Alpha F diagnostics require novelty_tok without Hybrid")
            elif alpha_score != "cache":
                raise ValueError("Admission diagnostics require the native cache baseline YAML")
            args = (k, v, old_spans, old_positions, new_positions, *args)
            if tracer.cache_gain_layers is not None:
                layer = tracer.layer_of.get(id(tracer.current))
                if layer not in tracer.cache_gain_layers:
                    return select(*args, hybrid=hybrid, **kwargs)
            if tracer.admission_ab:
                tracer.selection_flushes += 1
                watch = tracer.d4 is not None or (tracer.f_study and tracer.admission_score == "oracle")
                observe = watch and not (tracer.evidence_positions.isdisjoint(new_positions[0])
                                         and tracer.evidence_positions.isdisjoint(old_positions[0]))
                if tracer.f_study:
                    if tracer.f_study in ("D12", "D15") or tracer.admission_score in ("p3", "p3_guard"):
                        # Evidence controls logging only. P3 updates the real pool on every flush.
                        return tracer.select(*args, observe=observe, **kwargs)
                    if not observe:
                        return select(*args, alpha_score=alpha_score, **kwargs)
                elif tracer.admission_score == "cache" and not observe and not tracer.watches_flush(new_positions[0]):
                    return select(*args, hybrid=False, **kwargs)
            return tracer.select(*args, hybrid=hybrid, **kwargs)

        LogStructuredKVCache._alpha_route_flush = traced_route
        LogStructuredKVCache._alpha_prefetch_scores = lambda cache: None
        LogStructuredKVCache._niah_trace_installed = True
        al.select_spans = traced_select

    def watches_flush(self, new_positions):
        return bool(self.target_flushes and
                    (self.layer_of.get(id(self.current)), int(max(new_positions, default=-1))) in self.target_flushes)

    def select(self, k, v, old_spans, old_positions, new_positions, ends, old_width, budget, max_span,
               *, sink_tokens=0, beta_novelty=False, centroids=None, centroid_valid=None, cues=None, retention=None,
               hybrid=False, observe=True):
        cut = al.cut_spans(old_spans, old_positions, new_positions, ends, old_width, max_span, sink_tokens)
        if cut is None:
            return al._empty_selection(len(ends))
        tokens = cut.token_rows[0]
        if self.admission_score == "novelty_tok" and not self.f_study:
            if centroids is None or centroid_valid is None or cues is not None or retention is not None or hybrid:
                raise ValueError("novelty_tok needs cluster centers and unmodified Alpha selection without cues or retention")
            lengths = cut.length_rows[0].tolist()
            keys = k[0][:, torch.as_tensor(tokens, device=k.device)].float()
            novelty = _novelty_tok_scores(keys, lengths, centroids, centroid_valid)
            # Before the first live centroid all spans tie. Keep the native tie order.
            if novelty is None:
                self.cold_flushes += 1
                scores = [0.] * len(lengths)
            else:
                scores = novelty.cpu().tolist()
            return al.choose_spans(cut, scores, budget, sink_tokens)
        chosen = None          # selection values; None falls back to the cache host below
        order_scores = None    # when set, only orders swap attempts (host still values them)
        targets = None         # replay-ab first-admission comparison, when a saved target matches
        trace_flush = self.watches_flush(new_positions[0])
        relaxed = self.admission_score == "relax10"
        oracle = self.admission_score in ("oracle", "admission_only")
        if (self.admission_score != "cache" and not oracle and not self.f_study) or trace_flush:
            # The same scorer runs even when the flush has no needle (each cache serves one request).
            keys = k[0][:, torch.as_tensor(tokens, device=k.device)].float()
            predict = _predict_key_span_scores(keys, cut.positions[0][tokens], cut.length_rows[0].tolist()).cpu()
            if self.admission_score not in ("cache", "relax10"):
                predict = predict.tolist()
                if cues is not None:
                    predict = al.add_cue_values(cut, predict, *cues)
        elif hybrid and not oracle:
            order_scores = al.predict_key_order_scores(k, cut).cpu().tolist()
            if cues is not None:
                order_scores = al.add_cue_values(cut, order_scores, *cues)
        if self.admission_score == "predict_key":
            chosen = predict  # predict_key values and orders the spans
            if self.admission_ab:
                layer = self.layer_of.get(id(self.current))
                by_flush = self.admission_targets.get(layer)
                if by_flush and len(new_positions[0]):
                    flush_end = int(max(new_positions[0]))
                    targets = by_flush.get(flush_end)
                if targets is None:
                    return al.choose_spans(cut, chosen, budget, sink_tokens)
        scores = al.score_spans(k, v, cut, beta_novelty=beta_novelty, centroids=centroids,
                                centroid_valid=centroid_valid, retention=retention,
                                alpha_score="novelty_tok" if self.f_study else "cache")
        host = scores.float().cpu().tolist()
        if self.admission_score == "hybrid":
            order_scores = predict  # cache values the swaps; predict_key only orders attempts
        if cues is not None:
            host = al.add_cue_values(cut, host, *cues)
        if self.f_study in ("D12", "D15"):
            if cues is not None or retention is not None or not beta_novelty:
                raise ValueError(f"{self.f_study} requires unmodified Alpha F scores")
            layer = self.layer_of[id(self.current)]
            if self.f_study == "D15":
                return self.d15.select(layer, cut, k, v, host, budget, sink_tokens, new_positions[0],
                                       cold=not bool(centroid_valid.any()))
            history = self.pool_flushes[layer]
            return dynamics.select(history, self.admission_score, cut, host, budget, sink_tokens,
                                   new_positions[0], cold=not bool(centroid_valid.any()))
        if self.d4 is not None or self.admission_score in ("p3", "p3_guard"):
            if not beta_novelty or cues is not None or retention is not None:
                raise ValueError("D4 requires native Beta scoring without cues or a retention head")
            return d4_flush(self, cut, k, v, host, budget, sink_tokens, centroids, centroid_valid,
                            int(max(new_positions[0])) if observe else None, old_positions[0], f_only=bool(self.f_study))
        if oracle:
            positions = cut.positions[0][tokens]
            spans = np.split(positions, np.cumsum(cut.length_rows[0])[:-1])
            protected = set()
            for i, span in enumerate(spans):
                # A pending tail is mandatory. Once it closes, it competes as new
                # exactly once. Incumbents get fresh native scores at the next flush.
                if self.admission_score == "admission_only" and (cut.old_rows[0][i] or not cut.closed_rows[0][i]):
                    continue
                if not self.evidence_positions.isdisjoint(span):
                    host[i] = 1e30
                    protected.update(span)
                    if self.admission_score == "admission_only":
                        self.first_admissions += 1
            selection = al.choose_spans(cut, host, budget, sink_tokens)
            if not protected.issubset(selection.positions[0]) or len(selection.positions[0]) > budget:
                raise RuntimeError(f"Oracle could not retain the required whole spans within P{budget}")
            return selection
        if relaxed or trace_flush:
            lengths = cut.length_rows[0]
            bonus = np.where(cut.old_rows[0], np.float32(1.1), np.float32(1.0))
            density = {
                "cache": np.asarray(host, dtype=np.float32) * bonus,
                "predict_key": predict.numpy() * bonus,
            }
            needed = {name: per_span_tokens_needed(score, lengths) for name, score in density.items()}
            diagnostics = [] if trace_flush else None
            if relaxed:
                selection, _ = choose_relaxed_spans(cut, host, budget, sink_tokens, needed, diagnostics=diagnostics)
            else:
                selection = al.choose_spans(cut, host, budget, sink_tokens, diagnostics=diagnostics)
            if trace_flush:
                layer = self.layer_of[id(self.current)]
                flush_end = int(max(new_positions[0]))
                self.admission_decisions[layer, flush_end] = dict(
                    layer=layer, flush_end=flush_end, pool_tokens_before=len(old_positions[0]),
                    candidates=describe_flush_candidates(cut, selection, density, needed, diagnostics[0], budget, relaxed),
                )
            return selection
        if targets is not None:
            selection, spans = compare_admission(cut, chosen, host, budget, sink_tokens, targets)
            self.admission_decisions[layer, flush_end] = dict(
                flush_end=flush_end, budget=budget, pool_tokens_before=len(old_positions[0]),
                candidates=len(cut.length_rows[0]), spans=spans,
            )
            return selection
        layer = self.layer_of.get(id(self.current), -1)
        all_pos, old = cut.positions[0], cut.old_rows[0]
        tokens = cut.token_rows[0]
        lengths = list(cut.length_rows[0])
        span_pos = np.split(all_pos[tokens], np.cumsum(lengths)[:-1])
        needle_spans = [i for i, pos in enumerate(span_pos) if self.needle.intersection(pos.tolist())]
        needle_tokens = set(np.flatnonzero(np.isin(all_pos, list(self.needle))).tolist()) if needle_spans else set()
        if chosen is None:
            chosen = list(host)
        if layer >= 0 and needle_spans and self.oracle(layer):
            for i in needle_spans:
                chosen[i] = 1e30
        saved_miss = self.cache_gain_targets.get(layer, {}).get("first_answer_miss")
        diagnostics = [] if needle_spans and saved_miss and int(all_pos[tokens].max()) == saved_miss["flush_end"] else None
        selection = al.choose_spans(cut, chosen, budget, sink_tokens, order_scores=order_scores, diagnostics=diagnostics)
        if layer >= 0:
            needed = self._record(layer, k, v, cut, old, span_pos, lengths, host, needle_spans, needle_tokens,
                                  selection, centroids, centroid_valid, beta_novelty,
                                  rank_all=diagnostics is not None and self.relax_cache_swaps)
        if diagnostics is not None:
            self.flushes[layer][-1]["cache_swaps"] = describe_cache_miss(
                span_pos, old, needle_spans, self.answer_positions, selection, diagnostics[0])
            if self.relax_cache_swaps:
                self.flushes[layer][-1]["relaxed_selection"] = replay_relaxed_swaps(
                    cut, host, budget, sink_tokens, selection, needed, span_pos, old_positions[0],
                    self.answer_positions, self.ids)
        return selection

    @torch.no_grad()
    def _record(self, layer, k, v, cut, old, span_pos, lengths, host, needle_spans, needle_tokens,
                selection, centroids, centroid_valid, beta_novelty, *, rank_all=False):
        tokens = torch.as_tensor(cut.token_rows[0], device=k.device)
        positions = np.concatenate(span_pos)
        if layer not in self.instruction_keys and self.instruction_len:
            early = torch.as_tensor(np.flatnonzero(positions < self.instruction_len), device=k.device)
            if early.numel():
                keys = k[0][:, tokens[early]].float()
                self.instruction_keys[layer] = torch.nn.functional.normalize(keys, dim=-1)
        if not needle_spans:
            return
        x = k[0][:, tokens].float()  # [G, n_tok, D]
        scores = {"cache": torch.tensor(host, device=k.device)}
        if beta_novelty:
            variance = al.score_spans(k, v, cut, beta_novelty=False)
            scores["variance"] = variance.float()
        else:
            scores["variance"] = scores["cache"]
        novelty = _novelty_tok_scores(x, lengths, centroids, centroid_valid)
        if novelty is not None:
            scores["novelty_tok"] = novelty
        if layer in self.instruction_keys:
            sim = torch.nn.functional.normalize(x, dim=-1) @ self.instruction_keys[layer].transpose(1, 2)
            scores["instruction"] = _top_groups(_top_quarter(sim.amax(-1), lengths))
        scores["predict_key"] = _predict_key_span_scores(x, positions, lengths)
        # As in the cache: evidence as of the end of the block being archived.
        stop = int(positions.max()) + 1
        cue = al.add_cue_values(cut, [0.0] * sum(len(r) for r in cut.length_rows), self.cues, [stop])
        scores["cue"] = torch.tensor(cue[:len(lengths)], device=k.device)
        guarded = al.add_cue_values(cut, [0.0] * sum(len(r) for r in cut.length_rows), self.guarded, [stop])
        scores["cue_guard"] = torch.tensor(guarded[:len(lengths)], device=k.device)
        queried = al.add_cue_values(cut, [0.0] * sum(len(r) for r in cut.length_rows), self.queried, [stop])
        scores["query_cue"] = torch.tensor(queried[:len(lengths)], device=k.device)
        if self.literals is not None:
            literal = al.add_cue_values(cut, [0.0] * sum(len(r) for r in cut.length_rows), self.literals, [stop])
            scores["literal"] = torch.tensor(literal[:len(lengths)], device=k.device)
        seen = self.ids[: int(positions.max()) + 1]
        counts = np.bincount(seen, minlength=int(self.ids.max()) + 1)
        distinct = max(int((counts > 0).sum()), 1)
        surprisal = -np.log((counts[self.ids[positions]] + 0.5) / (len(seen) + 0.5 * distinct))
        scores["rarity"] = _top_groups(_top_quarter(
            torch.as_tensor(surprisal, dtype=torch.float32, device=k.device)[None], lengths))
        length_t = torch.as_tensor(lengths, dtype=torch.float32, device=k.device)
        # choose_spans favours spans already in the pool by 1.1x; rank every score the same way.
        bonus = torch.as_tensor(np.where(old, 1.1, 1.0), dtype=torch.float32, device=k.device)
        needle_len = int(sum(lengths[i] for i in needle_spans))
        kept = set(selection.keep[0])
        entry = {
            "flush_end": int(positions.max()), "candidates": len(lengths),
            "needle_old": bool(old[needle_spans].any()),
            "needle_kept": bool(needle_tokens) and needle_tokens <= kept, "needle_len": needle_len,
            "ranks": {}, "tokens_needed": {},
        }
        all_needed = {} if rank_all else None
        for name, value in scores.items():
            density = value.float() * bonus
            if rank_all and name in ("cache", "predict_key"):
                all_needed[name] = per_span_tokens_needed(density.cpu().numpy(), lengths)
            best = max(float(density[i]) for i in needle_spans)
            above = density > best
            entry["ranks"][name] = int(above.sum()) + 1
            # Exact-pool tokens a pure density order needs to hold the needle span.
            entry["tokens_needed"][name] = int(length_t[above].sum()) + needle_len
        self.flushes.setdefault(layer, []).append(entry)
        return all_needed


@torch.no_grad()
def needle_fate(cache, needle_positions, value_positions):
    """Where the needle tokens are now: exact pool, recent window, or ladder entries (min w per group)."""
    exact = set(cache._alpha_positions[0]) if getattr(cache, "alpha_exact_tokens", 0) else set()
    recent = set(cache._recent_pos_host[0][:cache.recent_count])
    ladder = [p for p in needle_positions if p not in exact and p not in recent]
    widths = []
    if ladder:
        w, lo, hi = cache.level_w[0], cache.level_p_lo[0], cache.level_p_hi[0]  # [G, K, L, B]
        live = w > 0
        for p in ladder:
            cover = live & (lo <= p) & (hi >= p)
            best = torch.where(cover, w, torch.full_like(w, float("inf"))).flatten(1).amin(1)
            widths.extend(best[torch.isfinite(best)].tolist())
    value_exact = sum(p in exact or p in recent for p in value_positions)
    return {
        "exact": sum(p in exact for p in needle_positions), "recent": sum(p in recent for p in needle_positions),
        "tokens": len(needle_positions), "value_exact": value_exact, "value_tokens": len(value_positions),
        "ladder_w_median": float(np.median(widths)) if widths else None,
        "ladder_w_max": float(max(widths)) if widths else None,
    }


def locate(prompt, offsets, answers=None):
    """Locate the queried binding, including when distractor keys precede it."""
    matches = [m for m in NEEDLE_RE.finditer(prompt) if answers is None or m.group(2) in answers]
    if len(matches) != 1:
        raise RuntimeError(f"expected one matching needle sentence for {answers!r}, found {len(matches)}")
    match = matches[0]
    s, e = match.span()
    ks, ke = match.span(1)
    vs, ve = match.span(2)
    needle = [i for i, (a, b) in enumerate(offsets) if a < e and b > s]
    key = [i for i, (a, b) in enumerate(offsets) if a < ke and b > ks]
    value = [i for i, (a, b) in enumerate(offsets) if a < ve and b > vs]
    return needle, key, value, match.group(2), s / max(len(prompt), 1)


def evidence_stats(cache, evidence):
    """Count only the pool footprint of key/value spans. Recent tokens cost no Alpha slots."""
    pool = cache._alpha_positions[0]
    recent = set(cache._recent_pos_host[0][:cache.recent_count])
    matched = evidence.intersection(pool)
    start = total = 0
    for size, _ in cache._alpha_spans[0]:
        if not matched.isdisjoint(pool[start:start + size]):
            total += size
        start += size
    return dict(full=evidence.issubset(matched | recent), pool_tokens=total, extra_tokens=total - len(matched))


def answer_suffix(tokenizer, prompt, answer):
    """Use the RULER continuation convention, with no BOS, EOS or final period."""
    separator = "" if prompt[-1].isspace() else " "
    encoded = tokenizer(separator + answer, add_special_tokens=False, return_offsets_mapping=True)
    start = next(i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > len(separator))
    return list(encoded["input_ids"]), start


@torch.inference_mode()
def answer_nll(model, prompt, suffix, greedy, greedy_logits, reset):
    """Use greedy logits only if *every conditioning token* matches the gold prefix.

    Otherwise replay the prompt in the reset cache and feed the gold prefix one step
    at a time, exactly like generation. Project only the last position each time.
    """
    ids, start = suffix
    target = torch.tensor(ids, device=prompt.device, dtype=torch.long)
    if len(greedy_logits) == len(ids) and greedy[:len(ids) - 1].tolist() == ids[:-1]:
        logits = greedy_logits
    else:
        logits = []
        try:
            pos = torch.arange(len(prompt), device=prompt.device)
            x = prompt
            for i in range(len(ids)):
                end = len(prompt) + i
                out = model(x.view(1, -1), pos, input_pos_maxp1=end, lm_head_start=len(x) - 1)
                logits.append(out[0, -1].clone())
                x = target[i:i + 1]
                pos = pos[-1:] + 1
        finally:
            reset()
    losses = torch.nn.functional.cross_entropy(torch.stack(logits[start:]).float(), target[start:], reduction="none")
    values = losses.tolist()
    if not all(map(math.isfinite, values)):
        raise RuntimeError("Non-finite Answer NLL")
    return dict(answer_nll=statistics.mean(values), answer_token_nll=values)


def span_retention(target, flushes, generation_steps):
    positions = set(target["positions"])
    answer = set(target["answer_positions"])
    events = [dict(flush_end=f["flush_end"], pool_positions=sorted(positions.intersection(f["pool_after"])))
              for f in flushes]
    steps = [sorted(positions.intersection(pool)) for pool in generation_steps]
    saved_flush = next((f["pool_positions"] for f in events if f["flush_end"] == target["flush_end"]), None)
    return dict(target, at_saved_flush=saved_flush, prefill_pool_positions=steps[0],
                final_pool_positions=steps[-1], pool_positions_by_generation_step=steps,
                answer_kept_through_generation=all(answer.issubset(pool) for pool in steps),
                span_kept_through_generation=all(positions.issubset(pool) for pool in steps), flushes=events)


def trace_sample(model, tracer, ids, offsets, prompt, answers, decode, generate, reset, max_new, kinds,
                 *, lost_layers=None, first_admission=None, cache_gain_layers=None, cache_gain_targets=None,
                 generation_spans=(), trace_flushes=False, gold_suffix=None):
    needle, key_tokens, value_tokens, value, depth = locate(prompt, offsets, answers)
    tracer.selection_flushes = 0
    tracer.first_admissions = 0
    tracer.cold_flushes = 0
    tracer.cache_gain_layers = cache_gain_layers
    tracer.cache_gain_targets = cache_gain_targets or {}
    tracer.target_flushes = {(span["layer"], span["flush_end"]) for span in generation_spans} if trace_flushes else set()
    if tracer.admission_ab or cache_gain_layers is not None:
        if not value_tokens or value not in answers:
            raise ValueError(f"could not locate the full answer {answers!r} in the needle span ({value!r})")
    if not tracer.admission_ab:
        instruction_len = next((i for i, (a, b) in enumerate(offsets) if prompt[a:b].count(INSTRUCTION_END)), 0) + 1
        ranked_positions = value_tokens if cache_gain_layers is not None else needle
        tracer.reset_sample(set(ranked_positions), instruction_len, np.asarray(ids, dtype=np.int64), kinds)
    snapshot = {}
    tracer.answer_trace = {layer: [] for layer in lost_layers} if lost_layers is not None else {}
    tracer.answer_positions = set(value_tokens)
    tracer.evidence_positions = set(key_tokens) | tracer.answer_positions
    if gold_suffix is not None and (not key_tokens or len(answers) != 1):
        raise ValueError("Answer NLL requires one answer and a locatable needle key")
    greedy_logits = []
    trace_prefill = tracer.f_study and tracer.d4 is not None
    screening = tracer.f_study == "D8" and tracer.admission_score == "novelty_tok"
    tracer.span_watch_positions = {}
    for target in generation_spans:
        positions = target["positions"]
        matched_answer = set(positions) & tracer.answer_positions
        if (not matched_answer or matched_answer != set(target["answer_positions"])
                or any(p < 0 or p >= len(ids) for p in positions)
                or [ids[p] for p in positions] != target["token_ids"]):
            raise ValueError(f"saved span on layer {target['layer']} does not match the tokenized prompt")
        tracer.span_watch_positions.setdefault(target["layer"], set()).update(positions)
    generation_steps = {layer: [] for layer in tracer.span_watch_positions}
    tracer.answer_trace.update({layer: [] for layer in generation_steps})
    tracer.admission_targets = {}
    tracer.admission_decisions = {}
    for layer, losses in (first_admission or {}).items():
        by_flush = tracer.admission_targets.setdefault(layer, {})
        for loss in losses:
            by_flush.setdefault(loss["flush_end"], set()).add(loss["position"])
    forward = model.forward

    def traced_forward(*args, **kwargs):
        out = forward(*args, **kwargs)
        if gold_suffix is not None and not screening and len(greedy_logits) < len(gold_suffix[0]):
            greedy_logits.append(out[0, -1].clone())
        if not snapshot:  # The first call is the prefill.
            for i, block in enumerate(model.transformer.h):
                cache = block.attn.kv_cache
                track_sentence = cache_gain_layers is None and gold_suffix is None
                snapshot[i] = needle_fate(cache, needle if track_sentence else (), value_tokens)
                if gold_suffix is not None:
                    stats = evidence_stats(cache, tracer.evidence_positions)
                    if tracer.admission_score == "oracle" and not stats["full"]:
                        raise RuntimeError(f"Oracle lost key or answer at prefill layer {i}")
                    snapshot[i]["evidence"] = stats
                if trace_prefill:
                    exact = set(cache._alpha_positions[0]) | set(cache._recent_pos_host[0][:cache.recent_count])
                    losses = {p for f in tracer.d4[i] for t in f["targets"] if t["reason"] != "kept"
                              for p in t["key_positions"] + t["answer_positions"]}
                    if losses != tracer.evidence_positions - exact:
                        raise RuntimeError(f"{tracer.f_study} layer {i}: prefill loss trace disagrees with the actual pool")
                if i in tracer.answer_trace:
                    exact = set(cache._alpha_positions[0]) | set(cache._recent_pos_host[0][:cache.recent_count])
                    snapshot[i]["missing_answer_positions"] = sorted(tracer.answer_positions - exact)
            if trace_prefill:
                tracer.d4 = None  # Do not mix decode or teacher-forced updates into the prefill trace.
        # These are the exact-pool positions after prefill or a decode forward, before sampling.
        for layer, steps in generation_steps.items():
            cache = model.transformer.h[layer].attn.kv_cache
            steps.append(tracer.span_watch_positions[layer].intersection(cache._alpha_positions[0]))
        return out

    prompt_ids = torch.as_tensor(ids, device=next(model.parameters()).device)
    model.forward = traced_forward
    try:
        out = generate(prompt_ids, max_new)
    finally:
        model.forward = forward
        reset()
    if lost_layers is not None:
        layers = [
            classify_answer_loss(layer, snapshot[layer]["missing_answer_positions"], tracer.answer_trace[layer])
            for layer in lost_layers
        ]
        if first_admission is not None:
            for layer in layers:
                index = layer["layer"]
                if layer["losses"] != first_admission[index]:
                    raise RuntimeError(f"layer {index}: first-admission losses differ from the saved timeline")
                layer["first_admission"] = [tracer.admission_decisions[index, end]
                                            for end in sorted(tracer.admission_targets[index])]
        return [row["value_exact"] for row in snapshot.values()], layers
    if cache_gain_layers is not None:
        misses = {i: next((f for f in tracer.flushes.get(i, []) if not f["needle_kept"]), None)
                  for i in cache_gain_layers}
        return [row["value_exact"] for row in snapshot.values()], misses
    if trace_flushes:
        if tracer.admission_decisions.keys() != tracer.target_flushes:
            raise RuntimeError("prefill did not reach every saved target flush")
        return dict(target_flushes=list(tracer.admission_decisions.values()),
                    tracked_spans=[span_retention(target, tracer.answer_trace[target["layer"]],
                                                   generation_steps[target["layer"]]) for target in generation_spans])
    text = decode(out[len(ids):])
    correct = sum(a.lower() in text.lower() for a in answers) / max(len(answers), 1)
    if tracer.admission_ab:
        record = {
            "correct": correct == 1.0, "generated": text[:200], "selection_flushes": tracer.selection_flushes,
            "value_full_layers": [i for i, row in snapshot.items() if value_tokens and row["value_exact"] == len(value_tokens)],
            "value_exact_per_layer": [row["value_exact"] for row in snapshot.values()],
            "value_tokens": len(value_tokens), "depth": round(depth, 4),
        }
        if gold_suffix is not None:
            if not snapshot or not tracer.selection_flushes:
                raise RuntimeError("Answer NLL requires an active Alpha selector and a prefill")
            record["evidence_per_layer"] = [row["evidence"] for row in snapshot.values()]
            if screening or (tracer.f_study == "D9" and tracer.admission_score == "novelty_tok" and not record["correct"]):
                return record  # D8 defers NLL, D9 discards incorrect control candidates.
            if tracer.admission_score == "admission_only":
                record["first_admission_spans"] = tracer.first_admissions
            if tracer.admission_score == "novelty_tok" and not tracer.f_study:
                record["cold_flushes"] = tracer.cold_flushes
                if tracer.cold_flushes == tracer.selection_flushes:
                    raise RuntimeError("novelty_tok never saw a live centroid")
            record.update(answer_nll(model, prompt_ids, gold_suffix, out[len(ids):], greedy_logits, reset))
        if generation_spans:
            record["tracked_spans"] = [
                span_retention(target, tracer.answer_trace[target["layer"]], generation_steps[target["layer"]])
                for target in generation_spans
            ]
        return record
    return {
        "depth": round(depth, 4), "tokens": len(ids), "needle_tokens": len(needle), "value": value,
        "correct": correct, "generated": text[:200],
        "layers": [{"layer": i, **snapshot.get(i, {}), "flushes": tracer.flushes.get(i, [])}
                   for i in range(len(model.transformer.h))],
    }


def classify_answer_loss(layer, missing, events):
    losses = []
    for position in missing:
        for event in events:
            if position in event["pool_after"]:
                continue
            if position in event["pool_before"]:
                reason = "evicted"
            elif position in event["offered"]:
                reason = "never_admitted"
            else:
                continue
            losses.append(dict(position=position, reason=reason, flush_end=event["flush_end"]))
            break
        else:
            raise RuntimeError(f"layer {layer}: missing answer token {position} has no recorded loss")
    return dict(layer=layer, losses=losses, flushes=events)


def summarize(records, budgets=(256, 1024, 2048)):
    n = len(records)
    if not n:
        return
    print(f"samples={n} accuracy={sum(r['correct'] for r in records) / n:.3f}")
    layers = len(records[0]["layers"])
    exact_all = [np.mean([r["layers"][i].get("exact", 0) + r["layers"][i].get("recent", 0)
                          >= r["layers"][i].get("tokens", 1) for r in records]) for i in range(layers)]
    print("fraction of samples whose whole needle is exact (pool or recent), per layer:")
    print("  " + " ".join(f"{x:.2f}" for x in exact_all))
    print("needle span when it first competes (over samples x layers): pool tokens a density order needs")
    for name in SCORES:
        first = [f["tokens_needed"][name] for r in records for layer in r["layers"]
                 for f in layer["flushes"][:1] if name in f["tokens_needed"]]
        if first:
            fit = " ".join(f"P{b}:{np.mean([t <= b for t in first]):.2f}" for b in budgets)
            print(f"  {name:12s} median={int(np.median(first)):6d}  fraction that fits {fit}")


def summarize_nll(records, before, after):
    deltas = [r[after]["answer_nll"] - r[before]["answer_nll"] for r in records]
    print(f"Answer NLL ({after} - {before}) mean={statistics.mean(deltas):+.6f} "
          f"median={statistics.median(deltas):+.6f} improved={sum(d < 0 for d in deltas)} "
          f"tied={deltas.count(0)} worse={sum(d > 0 for d in deltas)}")


def summarize_admission_ab(records, archived=None, *, study="D6"):
    second_arm = records[0]["second_arm"] if records else "predict_key"
    d3 = second_arm == "admission_only"
    novelty = second_arm == "novelty_tok"
    d5 = novelty and "oracle" in records[0]
    second_key = "predict_key" if second_arm == "hybrid" else second_arm
    arms = {"cache": [r["cache"] for r in records], second_arm: [r[second_key] for r in records]}
    comparisons = [("cache", second_arm)]
    if archived is not None:
        by_hash = {r["prompt_hash"]: r["predict_key"] for r in archived}
        result_hashes = {r["prompt_hash"] for r in records}
        if result_hashes != by_hash.keys() or len(records) != len(result_hashes):
            raise ValueError("Hybrid results must contain exactly one row for each archived prompt_hash")
        arms = {"cache": arms["cache"], "predict_key": [by_hash[r["prompt_hash"]] for r in records],
                "hybrid": arms["hybrid"]}
        comparisons = [("cache", "predict_key"), ("cache", "hybrid"), ("predict_key", "hybrid")]
    heading = "Three-arm comparison by prompt_hash" if archived is not None else "A/B"
    if d5:
        heading = "D5 by prompt_hash (archived cache and Oracle, live novelty_tok)"
        arms["oracle"] = [r["oracle"] for r in records]
    elif novelty:
        heading = f"{study} paired generation (cache vs novelty_tok)"
    if d3:
        heading = "D3 by prompt_hash (archived cache mistakes only)"
        arms["oracle"] = [r["oracle"] for r in records]
        comparisons.extend([("cache", "oracle"), ("admission_only", "oracle")])
        print("sample  correct A/B/C  answer_nll A/B/C  delta(B-A)  full_answer_layers A/B/C")
        for r in records:
            correct = "/".join(str(int(r[k]["correct"])) for k in arms)
            nll = "/".join(f"{r[k]['answer_nll']:.6f}" for k in arms)
            full = "/".join(str(len(r[k]["value_full_layers"])) for k in arms)
            print(f"{r['index']:>6}  {correct}  {nll}  {r['answer_nll_delta']:+.6f}  {full}")
    print(f"{heading} samples={len(records)}")
    for policy, results in arms.items():
        correct = sum(r["correct"] for r in results)
        full = sum(len(r["value_full_layers"]) for r in results)
        total = sum(len(r["value_exact_per_layer"]) for r in results)
        print(f"  {policy}: correct={correct}/{len(records)} full_answer_prefill_layers={full}/{total}")
        if second_arm == "oracle" or d3 or novelty:
            evidence = [layer for r in results for layer in r["evidence_per_layer"]]
            print(f"  {policy}: mean_answer_nll={statistics.mean(r['answer_nll'] for r in results):.6f} nats/token "
                  f"key_and_answer_full={sum(e['full'] for e in evidence)}/{total} "
                  f"mean_evidence_pool_tokens={statistics.mean(e['pool_tokens'] for e in evidence):.2f} "
                  f"mean_extra_tokens={statistics.mean(e['extra_tokens'] for e in evidence):.2f}")

    for before, after in comparisons:
        rescued, regressed = [], []
        gained = lost = 0
        for record, a, b in zip(records, arms[before], arms[after]):
            if not a["correct"] and b["correct"]:
                rescued.append(record["index"])
            if a["correct"] and not b["correct"]:
                regressed.append(record["index"])
            a_layers, b_layers = set(a["value_full_layers"]), set(b["value_full_layers"])
            gained += len(b_layers - a_layers)
            lost += len(a_layers - b_layers)
        if archived is not None or d3 or novelty:
            print(f"{before} -> {after}")
        print(f"answers rescued={len(rescued)} {rescued} regressed={len(regressed)} {regressed} "
              f"net={len(rescued) - len(regressed):+d}")
        print(f"full_answer_prefill_layers gained={gained} lost={lost} net={gained - lost:+d}")
        if second_arm == "oracle" or d3 or novelty:
            summarize_nll(records, before, after)
    if d5:
        summarize_nll(records, "oracle", second_arm)
    if novelty:
        for baseline, label, change in ((False, "wrong", "rescued"), (True, "correct", "regressed")):
            group = [r for r in records if r["cache"]["correct"] == baseline]
            if not group:
                continue
            changed = [r["index"] for r in group if r[second_arm]["correct"] != baseline]
            print(f"cache {label}: {change}={len(changed)}/{len(group)} ({len(changed)/len(group):.2%}) {changed}")
            means = {arm: statistics.mean(r[arm]["answer_nll"] for r in group) for arm in arms}
            print("  mean_answer_nll", " ".join(f"{k}={v:.6f}" for k, v in means.items()))
            summarize_nll(group, "cache", second_arm)
            if d5 and not baseline and means["cache"] > means["oracle"]:
                gap = means["cache"] - means["oracle"]
                print(f"  Oracle NLL gain recovered={(means['cache'] - means[second_arm])/gap:.2%}")
    if d3:
        remaining = [r for r in records if not r["admission_only"]["correct"]]
        print(f"Still wrong after first admission: {[r['index'] for r in remaining]}, "
              f"NLL improved vs cache: {sum(r['answer_nll_delta'] < 0 for r in remaining)}")


def _mount_candidates(directory):
    path = Path(os.path.expandvars(directory)).expanduser()
    for root, alternate in (MODELARTS_MOUNTS, MODELARTS_MOUNTS[::-1]):
        if path.is_relative_to(root):
            return path, alternate / path.relative_to(root)
    return (path,)


def _local_tokenizer_dir(*directories):
    for directory in directories:
        if directory:
            for path in _mount_candidates(directory):
                if (path / "tokenizer.json").is_file() or (path / "tokenizer.model").is_file():
                    return str(path)
    return None


def _probe_model_paths(ev, cfg, checkpoint):
    candidates = _mount_candidates(checkpoint or cfg["save_path"])
    for candidate in candidates:
        resolved = ev._probe_checkpoint_dir(str(candidate))
        if (Path(resolved) / "lit_model.pth").is_file():
            tokenizer_dir = _local_tokenizer_dir(cfg.get("tokenizer_dir"), resolved, cfg.get("ckpt_dir"))
            return resolved, tokenizer_dir
    checked = ", ".join(map(str, candidates))
    raise FileNotFoundError(f"No lit_model.pth at {checked} or their step_* subdirectories. "
                            "Pass --checkpoint with the weights directory on this machine.")


def admission_archive(args):
    # Other diagnostics also call build_lm without the admission flags.
    if sources := getattr(args, "d15_from", None) or getattr(args, "d23_from", None):
        return sources[0]
    for name in ("replay_ab", "ab_input", "replay_cache_gains", "replay_d3", "held_out_from",
                 "d7_from", "d8_from", "d9_from", "d11_from", "d12_from", "d19_from", "d21_from", "d22b_from",
                 "d26_from", "d28b_from"):
        if path := getattr(args, name, None):
            return path
    return None


def build_lm(args):
    ev = importlib.import_module("eval")
    cfg = ev._coerce_yaml_sci_floats(ev.expand_env_vars(
        ev._load_yaml_config(os.path.join(os.getcwd(), args.config), args.checkpoint or "") or {}))
    d19 = getattr(args, "d19_from", None)
    replay = any(getattr(args, key, None) for key in ("d21_from", "d22b_from", "d23_from", "d26_from", "d28b_from"))
    ruler_report = getattr(args, "d15_from", None) or d19
    if ruler_report:
        cfg["tokenizer_dir"] = args.hf_tokenizer or args.d15_tokenizer or cfg.get("tokenizer_dir")
    elif replay and args.hf_tokenizer:
        cfg["tokenizer_dir"] = args.hf_tokenizer
    defaults = {k: p.default for k, p in inspect.signature(ev.main).parameters.items()}
    kwargs = {}
    for name in inspect.signature(ev.LogKVLM.__init__).parameters:
        if name.startswith("log_kv_") and name in defaults:
            value = cfg.get(name)
            kwargs[name] = defaults[name] if value is None else value
    paths = None
    # Resolve mount fallbacks once. Per-rank stat results can make ranks enter different collectives.
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            paths = _probe_model_paths(ev, cfg, args.checkpoint)
        except OSError as error:
            paths = error
    paths = ev._broadcast_obj(paths)
    if isinstance(paths, OSError):
        raise paths
    checkpoint, tokenizer_dir = paths
    if admission_archive(args) and Path(checkpoint).resolve() not in {
        p.resolve() for p in _mount_candidates(args.checkpoint)
    }:
        raise ValueError(f"original checkpoint {args.checkpoint} resolved to another step: {checkpoint}")
    overrides = cfg.get("config_overrides")
    # D19 and its follow-ups used the original P3 preset before it gained 16 sinks.
    p3 = (Path(__file__).resolve().parents[1] / "exp/qwen8b-32k"
          / "eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml")
    if (d19 or replay) and kwargs.get("log_kv_sink_tokens") == 16 and Path(args.config).resolve() == p3:
        print("Restoring archived P3 log_kv_sink_tokens=0 for this diagnostic.", file=sys.stderr)
        kwargs["log_kv_sink_tokens"] = 0
    alpha_f = ruler_report or replay or any(getattr(args, key, None) for key in ("d8_from", "d9_from", "d11_from", "d12_from"))
    if alpha_f:
        kwargs["log_kv_B_prime"] = cfg.get("log_kv_B_prime_by_length", {}).get("128k")
        expected = dict(log_kv_alpha_score="novelty_tok", log_kv_alpha_exact_tokens=2048,
                        log_kv_alpha_span_max_tokens=32, log_kv_B_prime=356, log_kv_cluster_k_max=24,
                        log_kv_recent_size=2048, log_kv_alpha_hybrid=False, log_kv_beta_novelty=True,
                        log_kv_shared_tier=True, log_kv_budget_mode="direct_int8")
        if ruler_report or replay or getattr(args, "d12_from", None):
            expected.update(log_kv_semantic_flush_granularity=2048, log_kv_alpha_swap_policy="p3" if d19 or replay else "full")
        if replay:
            expected.update(log_kv_second_order_scale=0.0, log_kv_semantic_anchor_mode="post_rope_mean", log_kv_sink_tokens=0)
        for key, value in expected.items():
            if kwargs.get(key) != value:
                raise ValueError(f"Expected Alpha F {key}={value}, got {kwargs.get(key)}")
    if ruler_report or replay:
        kwargs["eval_prefill_chunk"] = cfg["eval_prefill_chunk"]
    if ruler_report:
        for key, value in args.d15_settings.items():
            if key in kwargs and kwargs[key] != value:
                raise ValueError(f"RULER archive {key}={value}, config gives {kwargs[key]}")
    if getattr(args, "d7_from", None) or alpha_f:
        overrides = overrides_for(args.length, args.length / ORIGINAL, overrides or {})
    lm = ev.LogKVLM(checkpoint, device=args.device, config_overrides=overrides,
                    tokenizer_dir=tokenizer_dir, **kwargs)
    return ev, lm


def ruler_samples(args, hf_tokenizer):
    from lm_eval.tasks.ruler.niah_utils import TEMPLATE
    from lm_eval.tasks.ruler.prepare_niah import generate_samples, get_haystack
    options = {}
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        # Some RULER versions also use a private RNG for needle generation.
        params = inspect.signature(generate_samples).parameters
        if "random_seed" in params:
            options["random_seed"] = args.seed
        elif "seed" in params:
            options["seed"] = args.seed
    value_type = "uuids" if args.task == "niah_single_3" else "numbers"
    multi = {"niah_multikey_1": "num_needle_k", "niah_multivalue": "num_needle_v", "niah_multiquery": "num_needle_q"}
    if args.task in multi:
        options[multi[args.task]] = 4
    return generate_samples(get_haystack(type_haystack="essay"), max_seq_length=args.length, template=TEMPLATE,
                            type_haystack="essay", type_needle_k="words", type_needle_v=value_type,
                            num_samples=args.samples, TOKENIZER=hf_tokenizer, **options)


def render_prompt(sample):
    if "prompt" in sample:
        return sample["prompt"]
    prefix = sample.get("gen_prefix") or ""
    return sample["input"] + (" " + prefix if prefix else "")  # lm-eval's plain-text context


def fresh_prompt_pairs(samples, excluded_hashes):
    pairs = [(s["index"], hashlib.sha256(render_prompt(s).encode()).hexdigest()) for s in samples]
    hashes = {digest for _, digest in pairs}
    if len(hashes) != len(samples) or len({index for index, _ in pairs}) != len(samples):
        raise ValueError("fresh prompts require distinct sample indices and prompt hashes")
    overlap = hashes.intersection(excluded_hashes)
    if overlap:
        raise ValueError(f"fresh sample set overlaps the previous archive by {len(overlap)} prompt hashes")
    return set(pairs)


def read_jsonl(path):
    with open(path, encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def archived_ab_samples(records, second_arm="predict_key"):
    hashes = set()
    samples = []
    for row in records:
        index = row["index"]
        if row.get("second_arm", "predict_key") != second_arm:
            raise ValueError(f"expected a cache versus {second_arm} archive")
        prompt = row.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"sample {index}: A/B archive is missing the original prompt text")
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest != row["prompt_hash"]:
            raise ValueError(f"sample {index}: archived prompt_hash does not match prompt text")
        if digest in hashes:
            raise ValueError(f"sample {index}: duplicate prompt_hash in A/B archive: {digest}")
        hashes.add(digest)
        samples.append(dict(index=index, prompt=prompt, outputs=row["target"], original=row))
    return samples


def oracle_archive_samples(records):
    samples = archived_ab_samples(records, second_arm="oracle")
    if len({s["index"] for s in samples}) != len(samples):
        raise ValueError("duplicate sample index in Oracle archive")
    for row in records:
        if row["oracle_scope"] != "key_value_spans":
            raise ValueError("expected Oracle protection of key and answer spans")
        for arm in ("cache", "oracle"):
            if not isinstance(row[arm]["correct"], bool) or not math.isfinite(row[arm]["answer_nll"]):
                raise ValueError(f"invalid archived {arm} result for sample {row['index']}")
    return samples


def oracle_misses(records, expected):
    misses = [s for s in oracle_archive_samples(records) if not s["original"]["cache"]["correct"]]
    if not misses or len(misses) != expected:
        raise ValueError(f"archive contains {len(misses)} cache mistakes, expected {expected}")
    return misses


def cache_gain_samples(records):
    samples = []
    for sample in archived_ab_samples(records):
        row = sample["original"]
        gained = set(row["predict_key"]["value_full_layers"]) - set(row["cache"]["value_full_layers"])
        if gained:
            samples.append(dict(sample, cache_gain_layers=sorted(gained)))
    return samples


def validate_cache_gain_coverage(expected, records):
    reported = [(r["index"], r["prompt_hash"], r["layer"]) for r in records]
    if set(reported) != expected or len(reported) != len(expected):
        raise RuntimeError("merged cache timeline must cover every requested prompt hash and layer exactly once")


def cache_gain_keys(samples):
    return {(s["index"], s["original"]["prompt_hash"], layer) for s in samples for layer in s["cache_gain_layers"]}


def select_cache_swap_targets(samples, timeline, controls, expected_hits, *, saved_swaps=False):
    gains = cache_gain_keys(samples)
    if saved_swaps:
        keys = {(r["index"], r["prompt_hash"], r["layer"]) for r in timeline}
        if not keys <= gains or len(keys) != len(timeline):
            raise ValueError("saved swaps must be unique archived gain layers with matching prompt hashes")
    else:
        validate_cache_gain_coverage(gains, timeline)
    control_keys = {tuple(pair) for pair in controls}
    if len(control_keys) != len(controls):
        raise ValueError("duplicate --control-layer pair")
    found_controls = set()
    by_hash = {}
    hits = 0
    for row in timeline:
        key = row["index"], row["layer"]
        needed = (row["first_answer_miss"] or {}).get("tokens_needed", {})
        cache, predict = needed.get("cache"), needed.get("predict_key")
        if key in control_keys:
            if cache is None or predict is None or max(cache, predict) > 1024:
                raise ValueError(f"control {key} must fit P1024 under both ranking scores")
            group = "control"
            found_controls.add(key)
        elif cache is not None and predict is not None and cache > 1024 >= predict:
            group = "hit"
            hits += 1
        else:
            if saved_swaps:
                raise ValueError(f"unexpected saved swap layer {key}")
            continue
        if saved_swaps and (group != row.get("group") or not row["first_answer_miss"].get("cache_swaps")):
            raise ValueError(f"saved native swap or group missing or inconsistent for {key}")
        by_hash.setdefault(row["prompt_hash"], {})[row["layer"]] = dict(row, group=group)
    if found_controls != control_keys:
        raise ValueError(f"controls missing from the timeline: {sorted(control_keys - found_controls)}")
    if not hits or (expected_hits is not None and hits != expected_hits):
        raise ValueError(f"timeline contains {hits} P1024 hits (expected {expected_hits or 'at least one'})")
    selected = []
    for sample in samples:
        targets = by_hash.get(sample["original"]["prompt_hash"])
        if targets:
            selected.append(dict(sample, cache_gain_layers=sorted(targets), cache_gain_targets=targets))
    print(f"Selected {hits} P1024 hits and {len(found_controls)} controls", flush=True)
    return selected


def summarize_cache_swaps(records):
    for group in ("hit", "control"):
        rows = [r for r in records if r["group"] == group]
        if not rows:
            continue
        print(f"{group}: sample_layers={len(rows)} prompts={len({r['prompt_hash'] for r in rows})}")
        swaps = []
        for row in rows:
            # One accepted swap can remove more than one answer span.
            distinct = {s["trigger_span"]: s for s in row["first_answer_miss"]["cache_swaps"]}
            swaps.extend(distinct.values())
        for reason in ("score_threshold", "capacity", "evicted"):
            attempts = [s for s in swaps if s["reason"] == reason]
            if not attempts:
                print(f"  {reason}: attempts=0")
                continue
            room = statistics.median(s["room_tokens"] for s in attempts)
            cost = statistics.median(s["eviction_cost"] for s in attempts)
            victim_tokens = statistics.median(sum(len(v["positions"]) for v in s["victims"]) for s in attempts)
            incumbent_tokens = statistics.median(sum(len(v["positions"]) for v in s["victims"] if v["incumbent"])
                                                for s in attempts)
            print(f"  {reason}: attempts={len(attempts)} median_free_slots={room:g} "
                  f"median_victim_tokens={victim_tokens:g} median_incumbent_tokens={incumbent_tokens:g} "
                  f"median_victim_cost={cost:.6g}")
            if reason != "capacity":
                margin = [s["score_margin"] for s in attempts]
                relative_margin = [s["score_margin"] / s["eviction_cost"] for s in attempts if s["eviction_cost"] > 0]
                normalized = f" median_margin_over_cost={statistics.median(relative_margin):+.2%}" if relative_margin else ""
                print(f"    score_margin median={statistics.median(margin):+.6g} "
                      f"range=[{min(margin):+.6g}, {max(margin):+.6g}]{normalized}")


def summarize_relaxed_swaps(records):
    for group in ("hit", "control", "total"):
        rows = [r["first_answer_miss"]["relaxed_selection"] for r in records if group == "total" or r["group"] == group]
        if not rows:
            continue
        added = [s for row in rows for s in row["added_spans"]]
        lost = [s for row in rows for s in row["lost_spans"]]
        rescued = sum(bool(s["answer_positions"]) for s in added)
        damaged = sum(bool(s["answer_positions"]) for s in lost)
        displaced = sum(len(row["displaced_preflush_positions"]) for row in rows)
        print(f"{group}: sample_layers={len(rows)} answer_spans_rescued={rescued} answer_spans_lost={damaged} "
              f"additional_other_spans={len(added) - rescued} lost_other_spans={len(lost) - damaged} "
              f"displaced_native_tokens={sum(len(s['positions']) for s in lost)} displaced_preflush_tokens={displaced}")


def attach_generation_spans(samples, expected):
    count = 0
    for sample in samples:
        spans = []
        for layer, target in sample["cache_gain_targets"].items():
            miss = target["first_answer_miss"]
            replay = miss["relaxed_selection"]
            if replay["cost_factor"] != 0.9:
                raise ValueError("generation A/B requires a saved 10% relaxation replay")
            spans.extend(dict(span, layer=layer, flush_end=miss["flush_end"])
                         for span in replay["added_spans"] if span["answer_positions"])
        sample["generation_spans"] = spans
        count += len(spans)
    if expected is not None and count != expected:
        raise ValueError(f"relaxation replay contains {count} rescued spans (expected {expected})")
    print(f"Generation A/B on {len(samples)} archived prompts, tracking {count} rescued spans", flush=True)


def summarize_relax_generation_ab(records):
    summarize_admission_ab(records)
    for row in records:
        cache, relaxed = row["cache"], row["relax10"]
        print(f"sample {row['index']}: correct={int(cache['correct'])}->{int(relaxed['correct'])} "
              f"({row['answer_change']}) target={row['target']!r} "
              f"cache={cache['generated']!r} relax10={relaxed['generated']!r}")
        for a, b in zip(cache.get("tracked_spans", []), relaxed.get("tracked_spans", [])):
            print(f"  layer {a['layer']} flush={a['flush_end']} span_tokens={len(a['positions'])} "
                  f"answer_tokens={len(a['answer_positions'])}")
            for arm, span in (("cache", a), ("relax10", b)):
                retained = [span["at_saved_flush"], span["prefill_pool_positions"], span["final_pool_positions"]]
                answer = set(span["answer_positions"])
                checkpoints = [f"{len(p)}/{len(answer.intersection(p))}" if p is not None else "n/a" for p in retained]
                print(f"    {arm}: span/answer tokens {checkpoints[0]} -> {checkpoints[1]} -> {checkpoints[2]} "
                      f"(saved flush -> prefill end -> generation end) "
                      f"answer_kept_through_generation={span['answer_kept_through_generation']} "
                      f"span_kept_through_generation={span['span_kept_through_generation']}")


def select_relax_flush_prompts(archive, generation, expected):
    by_hash = {s["original"]["prompt_hash"]: s for s in archived_ab_samples(archive)}
    samples = []
    for row in generation:
        targets = row["relax10"].get("tracked_spans", [])
        if not targets:
            continue
        sample = by_hash.pop(row["prompt_hash"], None)
        if sample is None or row["index"] != sample["index"]:
            raise ValueError("tracked generation prompt is missing or duplicated in the archive")
        original = sample["original"]
        if (any(row[k] != original[k] for k in ("task", "length", "tokens", "alpha_exact_tokens", "target"))
                or not set(_mount_candidates(row["checkpoint"])) & set(_mount_candidates(original["checkpoint"]))):
            raise ValueError(f"sample {sample['index']}: generation and archive settings differ")
        identity_fields = ("layer", "flush_end", "positions", "answer_positions", "token_ids")
        identities = [tuple(span[k] for k in identity_fields) for span in targets]
        if identities != [tuple(span[k] for k in identity_fields) for span in row["cache"].get("tracked_spans", [])]:
            raise ValueError(f"sample {sample['index']}: tracked spans differ between arms")
        if any(span["at_saved_flush"] is None for arm in ("cache", "relax10") for span in row[arm]["tracked_spans"]):
            raise ValueError(f"sample {sample['index']}: target flush missing from a generation arm")
        samples.append(dict(sample, generation_spans=targets, saved_generation=row))
    count = sum(len(s["generation_spans"]) for s in samples)
    if not count or (expected is not None and count != expected):
        raise ValueError(f"generation results contain {count} tracked spans (expected {expected or 'at least one'})")
    print(f"Prefill replay on {len(samples)} archived prompts, tracing {count} saved spans", flush=True)
    return samples


def summarize_relax_flush_replay(records):
    for row in records:
        for arm in ("cache", "relax10"):
            result = row[arm]
            for target in result["tracked_spans"]:
                layer, end = target["layer"], target["flush_end"]
                flush = next(f for f in result["target_flushes"] if (f["layer"], f["flush_end"]) == (layer, end))
                candidates = flush["candidates"]
                offered = {p for c in candidates for p in c["positions"]}
                missing_answers = sorted(set(target["answer_positions"]) - offered)
                print(f"sample={row['index']} layer={layer} flush_end={end} arm={arm} "
                      f"pool_before={flush['pool_tokens_before']} kept_target_tokens={len(target['at_saved_flush'])} "
                      f"answer_positions_outside_candidates={missing_answers} "
                      f"matches_saved_retention={target['matches_saved_retention']}")
                watched = set(target["positions"])
                for c in candidates:
                    if not watched.intersection(c["positions"]):
                        continue
                    attempt = c["attempt"]
                    admitted = bool(attempt and attempt["accepted"])
                    print(f"  span={c['span']} ranks={c['ranks']} tokens_needed={c['tokens_needed']} "
                          f"eligible={c['eligible_for_relax10']} cost_factor={c['cost_factor']} "
                          f"attempt={attempt['order'] if attempt else None} "
                          f"native_margin={attempt['score_margin'] if attempt else None} "
                          f"effective_margin={attempt.get('effective_margin') if attempt else None} "
                          f"capacity_ok={attempt['capacity_ok'] if attempt else None} "
                          f"admitted={admitted} admitted_then_evicted={admitted and c['evicted_by_span'] is not None} "
                          f"evicted_by_span={c['evicted_by_span']} kept={c['kept']}")


def match_first_admission(losses, timeline):
    by_index = {row["index"]: row for row in timeline}
    if len(by_index) != len(timeline) or by_index.keys() != {row["index"] for row, _, _ in losses}:
        raise ValueError("first-admission timeline must cover the samples with losses in the A/B file")
    selected = []
    for row, layers, _ in losses:
        saved = by_index[row["index"]]
        if saved["prompt_hash"] != row["prompt_hash"] or sorted(l["layer"] for l in saved["layers"]) != layers:
            raise ValueError(f"sample {row['index']}: timeline prompt hash or lost layers do not match A/B")
        first = {l["layer"]: l["losses"] for l in saved["layers"]
                 if {loss["reason"] for loss in l["losses"]} == {"never_admitted"}}
        if first:
            selected.append((row, sorted(first), first))
    return selected


def match_replay_prompts(original, candidates, timeline=None):
    losses = []
    for row in original:
        layers = sorted(set(row["cache"]["value_full_layers"]) - set(row["predict_key"]["value_full_layers"]))
        if layers:
            losses.append((row, layers, None))
    if timeline is not None:
        losses = match_first_admission(losses, timeline)
    prompts = {}
    for sample in candidates:
        prompt = render_prompt(sample)
        prompts[hashlib.sha256(prompt.encode()).hexdigest()] = prompt
    missing = [row["index"] for row, _, _ in losses if row["prompt_hash"] not in prompts]
    if missing:
        raise ValueError(f"Original prompt_hash did not match for samples {missing}. "
                         "Provide the original prompt text or RULER rows via --prompts. "
                         "Legacy A/B JSONL stores only hashes, and legacy prompt generation may be unseeded.")
    return [dict(index=row["index"], prompt=prompts[row["prompt_hash"]], outputs=row["target"],
                 original=row, lost_layers=layers, first_admission=first) for row, layers, first in losses]


@torch.inference_mode()
def replay_d3_prefill(lm, tracer, source, ids, prompt, offsets):
    _, key, answer, value, _ = locate(prompt, offsets)
    evidence = set(key + answer)
    if (not key or not answer or [value] != source["target"]
            or sorted(evidence) != source["evidence_positions"]):
        raise ValueError(f"sample {source['index']}: key or answer differs from D3")
    tracer.answer_positions = set(answer)
    tracer.evidence_positions = evidence
    blocks = lm.model.transformer.h
    tracer.d4 = [[] for _ in blocks]
    tracer.selection_flushes = 0
    lm._set_eval_cache()
    tracer.install(lm.model)
    layers = []
    try:
        x = torch.as_tensor(ids, device=next(lm.model.parameters()).device)
        lm.model(x[None], torch.arange(len(ids), device=x.device),
                 input_pos_maxp1=len(ids), lm_head_start=len(ids) - 1)
        if not tracer.selection_flushes:
            raise RuntimeError("D4 requires an active Alpha selector")
        for layer, block in enumerate(blocks):
            cache = block.attn.kv_cache
            recent = set(cache._recent_pos_host[0][:cache.recent_count])
            positions = evidence.intersection(recent.union(cache._alpha_positions[0]))
            flushes = tracer.d4[layer]
            events = [r for f in flushes for r in f["targets"]]
            lost = {p for r in events if not r["cache"]["kept"] for p in r["positions"] if p in evidence}
            if lost != evidence - positions:
                raise RuntimeError(f"sample {source['index']} layer {layer}: unaccounted evidence loss")
            reasons = sorted({r["reason"] for r in events if not r["cache"]["kept"]})
            layers.append(dict(layer=layer, flushes=flushes, loss_reasons=reasons,
                               exact_positions=sorted(positions), recent_positions=sorted(evidence & recent),
                               answer_exact=len(positions.intersection(answer)), evidence=evidence_stats(cache, evidence)))
        baseline = source["cache"]
        if ([r["answer_exact"] for r in layers] != baseline["value_exact_per_layer"]
                or [r["evidence"] for r in layers] != baseline["evidence_per_layer"]):
            raise RuntimeError(f"sample {source['index']}: native prefill did not reproduce archived cache retention")
    finally:
        tracer.d4 = None
        lm._reset_eval_cache()
    return dict(index=source["index"], prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                task=source["task"], length=source["length"], tokens=len(ids), checkpoint=lm.checkpoint_dir,
                alpha_exact_tokens=lm.log_kv_alpha_exact_tokens, cluster_k_max=lm.log_kv_cluster_k_max,
                recent_size=lm.log_kv_recent_size, key_positions=key, answer_positions=answer, layers=layers)


def summarize_d4(records):
    layers = [layer for r in records for layer in r["layers"]]
    flushes = [f for layer in layers for f in layer["flushes"]]
    events = [t for f in flushes for t in f["targets"]]
    first = [t for t in events if not t["incumbent"]]
    print(f"D4 native prefill: prompts={len(records)} layers={len(layers)}")
    print("Layer outcomes (key + answer):", dict(Counter(
        "+".join(layer["loss_reasons"]) or ("kept" if layer["flushes"] else "recent_or_pending")
        for layer in layers)))
    print(f"First closed spans={len(first)}:", dict(Counter(t["reason"] for t in first)))
    print(f"Later evicted spans={len(events) - len(first)}")
    print("Prompts affected by each loss reason:", dict(Counter(
        reason for r in records for reason in {x for layer in r["layers"] for x in layer["loss_reasons"]})))
    rejected = [t for t in first if not t["cache"]["kept"]]
    print("First misses with cache tokens_needed within budget:",
          sum(t["cache"]["tokens_needed"] <= records[0]["alpha_exact_tokens"] for t in rejected), "/", len(rejected))
    for name in ("predict_key", "novelty_tok", "p3"):
        comparable = [t for t in first if name in t]
        gained = [t for t in comparable if not t["cache"]["kept"] and t[name]["kept"]]
        lost = sum(t["cache"]["kept"] and not t[name]["kept"] for t in comparable)
        evicted = [t for t in events if t["incumbent"] and name in t]
        changes = [f["effects"][name] for f in flushes if name in f["effects"]]
        gain_prompts = sum(any(not t["incumbent"] and not t["cache"]["kept"] and name in t and t[name]["kept"]
                               for layer in r["layers"] for f in layer["flushes"] for t in f["targets"])
                           for r in records)
        print(f"{name}: comparable_first={len(comparable)}/{len(first)} gained={len(gained)} lost={lost} "
              f"net={len(gained)-lost:+d} prompts_with_gain={gain_prompts} "
              f"prevented_later_evictions={sum(t[name]['kept'] for t in evicted)}/{len(evicted)} "
              f"gains_by_reason={dict(Counter(t['reason'] for t in gained))}")
        print(f"  observed_flushes={len(changes)} other_spans_added={sum(c['other_added'] for c in changes)} "
              f"other_spans_lost={sum(c['other_lost'] for c in changes)} "
              f"displaced_old_tokens={sum(len(c['displaced_old_positions']) for c in changes)}")


def trace_records(args, ev, lm, hf_tokenizer, samples):
    generation_ab = bool(args.relax_generation_ab)
    flush_replay = bool(args.relax_flush_replay)
    paired = args.admission_ab or generation_ab or flush_replay
    literal_texts = None if paired else lm.tokenizer.gamma_literal_texts
    tracer = Tracer(args.oracle, literal_texts, admission_ab=paired)
    tracer.f_study = getattr(args, "f_study", None)
    tracer.relax_cache_swaps = bool(args.relax_cache_swaps)
    # Boundary kinds for the diagnostic cue score: 1 span end, 2 line end.
    kind_of = np.zeros(max(lm.tokenizer.vocab_size, lm.config.padded_vocab_size), dtype=np.int64)
    kind_of[list(lm.tokenizer.alpha_span_boundary_ids)] = 1
    kind_of[list(lm.tokenizer.alpha_line_end_ids)] = 2

    def generate(prompt, max_new):
        lm._set_eval_cache()
        tracer.install(lm.model)
        return ev.litgpt_generate(lm.model, prompt, max_returned_tokens=prompt.size(0) + max_new,
                                  temperature=0.0, top_k=None, top_p=0.0, eos_id=lm.tokenizer.eos_id)

    for sample in samples:
        prompt = render_prompt(sample)
        ids = lm.tokenizer.encode(prompt).tolist()
        if "original" in sample and len(ids) != sample["original"]["tokens"]:
            raise ValueError(f"sample {sample['index']}: tokenizer did not reproduce original token count")
        encoded = hf_tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        shift = len(ids) - len(encoded["input_ids"])
        if shift < 0 or ids[shift:] != list(encoded["input_ids"]):
            raise RuntimeError("the eval tokenizer and the HF tokenizer disagree on this prompt")
        offsets = [(0, 0)] * shift + [tuple(o) for o in encoded["offset_mapping"]]
        if args.replay_d3:
            yield replay_d3_prefill(lm, tracer, sample["original"], ids, prompt, offsets)
            continue
        prefill_only = args.replay_ab or (args.replay_cache_gains and not generation_ab)
        sample_args = (lm.model, tracer, ids, offsets, prompt, sample["outputs"], lm.tokenizer.decode,
                       generate, lm._reset_eval_cache, 1 if prefill_only else args.max_new,
                       kind_of[np.asarray(ids, dtype=np.int64)])
        with torch.no_grad():
            if tracer.f_study:
                suffix = answer_suffix(hf_tokenizer, prompt, sample["outputs"][0])
                yield alpha_f_record(lm, tracer, sample, sample_args, suffix, args.max_new)
                continue
            if args.ab_input and args.admission_score in ("admission_only", "novelty_tok"):
                original = sample["original"]
                suffix = answer_suffix(hf_tokenizer, prompt, sample["outputs"][0])
                _, key, value, _, _ = locate(prompt, offsets)
                if (suffix != (original["answer_suffix_ids"], original["answer_start"])
                        or sorted(set(key + value)) != original["evidence_positions"]):
                    raise ValueError(f"sample {sample['index']}: answer or evidence tokens differ from Oracle archive")
                arm = tracer.admission_score = args.admission_score
                result = trace_sample(*sample_args, gold_suffix=suffix)
                delta = result["answer_nll"] - original["cache"]["answer_nll"]
                print(f"sample {sample['index']}: cache -> {arm} "
                      f"correct={int(original['cache']['correct'])}->{int(result['correct'])} "
                      f"NLL delta vs cache={delta:+.6f}", flush=True)
                yield dict(index=sample["index"], prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                           checkpoint=lm.checkpoint_dir, second_arm=arm,
                           answer_nll_delta=delta, max_new=args.max_new, **{arm: result})
                continue
            if args.replay_ab:
                original = sample["original"]
                tracer.admission_score = "predict_key"
                exact, layers = trace_sample(*sample_args, lost_layers=sample["lost_layers"],
                                             first_admission=sample["first_admission"])
                if exact != original["predict_key"]["value_exact_per_layer"]:
                    raise RuntimeError(f"sample {sample['index']}: prefill did not reproduce original retention: "
                                       f"expected {original['predict_key']['value_exact_per_layer']}, got {exact}")
                yield dict(index=sample["index"], prompt_hash=original["prompt_hash"], task=args.task,
                           length=args.length, checkpoint=lm.checkpoint_dir,
                           alpha_exact_tokens=lm.log_kv_alpha_exact_tokens, layers=layers)
                continue
            if args.replay_cache_gains and not (generation_ab or flush_replay):
                original = sample["original"]
                targets = sample.get("cache_gain_targets", {})
                exact, misses = trace_sample(*sample_args, cache_gain_layers=sample["cache_gain_layers"],
                                             cache_gain_targets=targets)
                if exact != original["cache"]["value_exact_per_layer"]:
                    raise RuntimeError(f"sample {sample['index']}: cache prefill did not reproduce archived retention")
                for layer, miss in misses.items():
                    needed = miss["tokens_needed"]["predict_key"] if miss is not None else None
                    fit = "unknown" if needed is None else "fits" if needed <= 1024 else "exceeds"
                    record = dict(index=sample["index"], prompt_hash=original["prompt_hash"], layer=layer,
                                  first_answer_miss=miss, p1024=fit)
                    if layer in targets:
                        saved = targets[layer]["first_answer_miss"]
                        if (not miss or not miss.get("cache_swaps") or miss["flush_end"] != saved["flush_end"]
                                or any(miss[field][score] != saved[field][score] for field in ("ranks", "tokens_needed")
                                       for score in ("cache", "predict_key"))):
                            raise RuntimeError(f"sample {sample['index']} layer {layer}: first cache miss differs from timeline")
                        record["group"] = targets[layer]["group"]
                        if args.relax_cache_swaps and (miss["cache_swaps"] != saved["cache_swaps"]
                                                       or "relaxed_selection" not in miss):
                            raise RuntimeError(f"sample {sample['index']} layer {layer}: native swap replay mismatch")
                    yield record
                continue
            tracer.admission_score = "cache" if paired else args.admission_score
            span_args = (dict(generation_spans=sample["generation_spans"], trace_flushes=flush_replay)
                         if generation_ab or flush_replay else {})
            if args.admission_score in ("oracle", "novelty_tok"):
                suffix = answer_suffix(hf_tokenizer, prompt, sample["outputs"][0])
                if args.d7_from and len(ids) + max(args.max_new, len(suffix[0])) > lm.model.max_seq_length:
                    raise ValueError(f"{args.task} sample {sample['index']} exceeds the model window with generation")
                span_args["gold_suffix"] = suffix
            record = trace_sample(*sample_args, **span_args)
            if args.ab_input or generation_ab:
                original_cache = sample["original"]["cache"]
                fields = ("value_tokens", "value_exact_per_layer", "value_full_layers")
                if args.ab_input:
                    fields = ("correct", *fields)
                for field in fields:
                    if record[field] != original_cache[field]:
                        raise RuntimeError(f"sample {sample['index']} ({sample['original']['prompt_hash']}): "
                                           f"cache did not reproduce archived {field}: "
                                           f"expected {original_cache[field]}, got {record[field]}")
            if paired:
                second_arm = args.admission_score if args.admission_score != "cache" else "predict_key"
                tracer.admission_score = "relax10" if generation_ab or flush_replay else second_arm
                alternative = trace_sample(*sample_args, **span_args)
        if flush_replay:
            for arm, result in (("cache", record), ("relax10", alternative)):
                saved = sample["saved_generation"][arm]["tracked_spans"]
                for before, current in zip(saved, result["tracked_spans"]):
                    current["matches_saved_retention"] = all(
                        before[k] == current[k] for k in ("at_saved_flush", "prefill_pool_positions")
                    )
            yield dict(index=sample["index"], prompt_hash=sample["original"]["prompt_hash"],
                       checkpoint=lm.checkpoint_dir, alpha_exact_tokens=lm.log_kv_alpha_exact_tokens,
                       cache=record, relax10=alternative)
            continue
        if paired:
            if not record["correct"] and alternative["correct"]:
                change = "rescued"
            elif record["correct"] and not alternative["correct"]:
                change = "regressed"
            else:
                change = "unchanged"
            cache_layers = set(record["value_full_layers"])
            alternative_layers = set(alternative["value_full_layers"])
            results = {"relax10" if generation_ab else "predict_key": alternative}
            nll_text = ""
            if tracer.admission_score in ("oracle", "novelty_tok"):
                delta = alternative["answer_nll"] - record["answer_nll"]
                results = dict(answer_nll_delta=delta, seed=args.seed, max_new=args.max_new,
                               evidence_positions=sorted(tracer.evidence_positions),
                               answer_suffix_ids=suffix[0], answer_start=suffix[1],
                               cluster_k_max=lm.log_kv_cluster_k_max, recent_size=lm.log_kv_recent_size)
                results[tracer.admission_score] = alternative
                if tracer.admission_score == "oracle":
                    results["oracle_scope"] = "key_value_spans"
                nll_text = f" answer_nll={record['answer_nll']:.5f}->{alternative['answer_nll']:.5f} delta={delta:+.5f}"
            if not generation_ab:
                print(f"sample {sample['index']}: correct={int(record['correct'])}->{int(alternative['correct'])} "
                      f"({change}) full_answer_prefill_layers={len(cache_layers)}->{len(alternative_layers)}{nll_text}",
                      flush=True)
            yield dict(index=sample["index"], task=args.task, length=args.length, tokens=len(ids),
                       prompt=prompt, prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(), target=sample["outputs"],
                       checkpoint=lm.checkpoint_dir, alpha_exact_tokens=lm.log_kv_alpha_exact_tokens,
                       cache=record, second_arm=tracer.admission_score, answer_change=change,
                       value_full_layers_gained=sorted(alternative_layers - cache_layers),
                       value_full_layers_lost=sorted(cache_layers - alternative_layers), **results)
            continue
        record.update(task=args.task, length=args.length, oracle=args.oracle, index=sample["index"])
        print(f"sample {sample['index']}: depth={record['depth']:.2f} correct={record['correct']} "
              f"generated={record['generated'][:60]!r}", flush=True)
        yield record


def run_trace(args, rank, world_size, *, load_model=None):
    original = samples = timeline = None
    expected_gains = None
    expected_pairs = None
    d5 = args.admission_score == "novelty_tok" and bool(args.ab_input)
    fresh = args.admission_score == "novelty_tok" and not args.ab_input
    study = "D7" if args.d7_from else "D6"
    excluded_hashes = set()
    oracle_replay = args.admission_score == "admission_only" or d5
    archive_path = admission_archive(args)
    if archive_path:
        metadata = [None]
        if rank == 0:
            original = read_jsonl(archive_path)
            required_arm = "oracle" if oracle_replay or args.replay_d3 else "predict_key"
            if fresh:
                required_arm = "novelty_tok"
            if not original or not {"cache", required_arm, "prompt_hash"} <= original[0].keys():
                raise ValueError("A/B input must be a nonempty --admission-ab JSONL")
            settings = {(row["checkpoint"], row["alpha_exact_tokens"], row["task"], row["length"]) for row in original}
            if len(settings) != 1:
                raise ValueError("A/B input requires one checkpoint, budget, task and length")
            metadata[0] = (*settings.pop(), len(original))
            if fresh:
                if args.d7_from:
                    if metadata[0][1:4] != (1024, "niah_single_2", 32768) or any(
                        (r["cluster_k_max"], r["recent_size"]) != (24, 2048) or "oracle" in r for r in original
                    ):
                        raise ValueError("D7 needs the D6 niah_single_2 32K K24 P1024 Recent 2K archive")
                elif metadata[0][2:4] != (args.task, args.length):
                    raise ValueError("D6 task and length must match the D5 archive")
                archived_ab_samples(original, second_arm="novelty_tok")  # Verify the archived text and hashes.
                excluded_hashes = {row["prompt_hash"] for row in original}
                metadata[0] = (*metadata[0][:2], args.task, args.length, args.samples)
            elif args.replay_d3:
                samples = archived_ab_samples(original, second_arm="admission_only")
                if (len(samples) != args.samples or len({s["index"] for s in samples}) != args.samples
                        or any(r["cache"]["correct"] or r["oracle_scope"] != "key_value_spans" for r in original)):
                    raise ValueError("D4 requires exactly --samples distinct D3 cache mistakes with key/value protection")
                expected_pairs = {(r["index"], r["prompt_hash"]) for r in original}
                print("D4 verified D3 prompt hashes for samples", sorted(r["index"] for r in original), flush=True)
            elif oracle_replay:
                if d5:
                    samples = oracle_archive_samples(original)
                    if len(samples) != args.samples:
                        raise ValueError(f"D5 requires {args.samples} archived prompts, got {len(samples)}")
                    correct = sum(r["cache"]["correct"] for r in original)
                    print(f"D5: verified {len(samples)} prompts, cache wrong={len(samples)-correct} "
                          f"correct={correct}. Running novelty_tok only.", flush=True)
                else:
                    samples = oracle_misses(original, args.samples)
                    print(f"D3: verified {len(original)} prompts, replaying only cache misses "
                          f"{sorted(s['index'] for s in samples)}", flush=True)
                expected_pairs = {(s["index"], s["original"]["prompt_hash"]) for s in samples}
                metadata[0] = (*metadata[0][:4], len(samples))
            elif args.replay_cache_gains:
                if metadata[0][1] != 1024:
                    raise ValueError("--replay-cache-gains requires a P1024 archive")
                samples = cache_gain_samples(original)
                expected_gains = cache_gain_keys(samples)
                count = len(expected_gains)
                if not count or (args.expected_gain_layers is not None and count != args.expected_gain_layers):
                    raise ValueError(f"archive contains {count} predict_key-only full-answer sample-layers"
                                     f" (expected {args.expected_gain_layers or 'at least one'})")
                target_file = args.cache_gain_timeline or args.relax_cache_swaps or args.relax_generation_ab
                if target_file:
                    samples = select_cache_swap_targets(samples, read_jsonl(target_file),
                                                        args.control_layer, args.expected_hits,
                                                        saved_swaps=bool(args.relax_cache_swaps or args.relax_generation_ab))
                    expected_gains = cache_gain_keys(samples)
                    count = len(expected_gains)
                if args.relax_flush_replay:
                    samples = select_relax_flush_prompts(original, read_jsonl(args.relax_flush_replay),
                                                        args.expected_rescued_spans)
                    expected_pairs = {(s["index"], s["original"]["prompt_hash"]) for s in samples}
                    expected_gains = None
                elif args.relax_generation_ab:
                    attach_generation_spans(samples, args.expected_rescued_spans)
                    expected_pairs = {(s["index"], s["original"]["prompt_hash"]) for s in samples}
                    expected_gains = None
                else:
                    print(f"Replaying cache prefill for {len(samples)} archived prompts, recording {count} sample-layers",
                          flush=True)
            elif args.ab_input:
                samples = archived_ab_samples(original)
                print(f"Verified {len(samples)} archived prompt hashes", flush=True)
            else:
                archived = [row for row in original if "prompt" in row]
                if args.prompts:
                    archived.extend(read_jsonl(args.prompts))
                if args.first_admission_timeline:
                    timeline = read_jsonl(args.first_admission_timeline)
                if archived:
                    samples = match_replay_prompts(original, archived, timeline)
        if dist.is_initialized():
            dist.broadcast_object_list(metadata, src=0)
        args.checkpoint, original_budget, args.task, args.length, args.samples = metadata[0]
        if not args.replay_cache_gains:
            args.admission_ab = True  # Reuse the original A/B selection and prefill path.

    ev, lm = (load_model or build_lm)(args)
    if (oracle_replay or args.replay_d3 or (fresh and archive_path)) and rank == 0:
        if {(r["cluster_k_max"], r["recent_size"]) for r in original} != {
            (lm.log_kv_cluster_k_max, lm.log_kv_recent_size)
        }:
            raise ValueError("K or recent window differs from the input archive")
    if archive_path and lm.log_kv_alpha_exact_tokens != original_budget:
        raise ValueError(f"original budget was P{original_budget}, config loaded P{lm.log_kv_alpha_exact_tokens}")
    if (args.admission_ab or args.replay_cache_gains) and (
        not lm.log_kv_alpha_exact_tokens or lm.log_kv_dense_mode or lm.log_kv_group_budgets_path
        or lm.log_kv_gamma_query_pool_tokens or lm.log_kv_gamma_surprisal
    ):
        raise ValueError("A/B and cache gain replay require the standard Alpha span selector and a single prefill forward")
    if (args.replay_cache_gains or args.replay_d3) and lm.log_kv_alpha_hybrid:
        raise ValueError("cache replay requires native cache selection")
    if (args.admission_score == "oracle" or fresh) and rank == 0:
        print(f"{study if fresh else 'Oracle'} A/B checkpoint={lm.checkpoint_dir} K={lm.log_kv_cluster_k_max} "
              f"P={lm.log_kv_alpha_exact_tokens} recent={lm.log_kv_recent_size} "
              f"task={args.task} length={args.length} samples={args.samples} seed={args.seed}", flush=True)
    from transformers import AutoTokenizer
    hf_dir = None
    if args.hf_tokenizer:
        hf_dir = ev._broadcast_obj(_local_tokenizer_dir(args.hf_tokenizer) if rank == 0 else None)
        if hf_dir is None:
            checked = ", ".join(map(str, _mount_candidates(args.hf_tokenizer)))
            raise FileNotFoundError(f"No tokenizer.json or tokenizer.model at {checked}")
    hf_tokenizer = AutoTokenizer.from_pretrained(hf_dir or lm.tokenizer_dir)
    if rank == 0 and not lm.log_kv_alpha_exact_tokens:
        print("note: Alpha is off in this config; only needle fate is traced")
    if rank == 0:
        if samples is None:
            samples = list(ruler_samples(args, hf_tokenizer))
            if args.replay_ab:
                samples = match_replay_prompts(original, samples, timeline)
        if args.replay_ab:
            print(f"Matched original prompt hashes for samples {[s['index'] for s in samples]}", flush=True)
            count = sum(len(s["lost_layers"]) for s in samples)
            if args.first_admission_timeline:
                print(f"Comparing first admission in {count} sample-layers", flush=True)
            else:
                print(f"Tracing {count} lost full-answer sample-layers", flush=True)
        elif args.admission_ab and len(samples) != args.samples:
            raise RuntimeError(f"expected {args.samples} paired samples, got {len(samples)}")
        if fresh:
            expected_pairs = fresh_prompt_pairs(samples, excluded_hashes)
            print(f"{study}: {len(expected_pairs)} unique prompts, excluded {len(excluded_hashes)} prior hashes. "
                  "Running cache and novelty_tok.", flush=True)
    if world_size > 1:
        shards = [samples[i::world_size] for i in range(world_size)] if rank == 0 else None
        local = [None]
        dist.scatter_object_list(local, shards, src=0)
        samples = local[0]
        print(f"rank {rank}/{world_size} on {args.device}: {len(samples)} samples", flush=True)

    records = trace_records(args, ev, lm, hf_tokenizer, samples)
    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(list(records), gathered, dst=0)
        if rank != 0:
            return
        records = sorted((record for shard in gathered for record in shard),
                         key=lambda record: (record["index"], record.get("layer", -1)))
    elif archive_path or fresh:
        records = list(records)  # Validate every pair before writing the report.

    if expected_gains is not None:
        validate_cache_gain_coverage(expected_gains, records)
    if args.admission_score == "oracle":
        records = list(records)
        if (len(records) != args.samples or len({r["index"] for r in records}) != args.samples
                or len({r["prompt_hash"] for r in records}) != args.samples):
            raise RuntimeError("Oracle A/B requires exactly one pair per distinct sample and prompt hash")
    if expected_pairs is not None:
        keys = {(r["index"], r["prompt_hash"]) for r in records}
        if keys != expected_pairs or len(records) != len(expected_pairs):
            raise RuntimeError("generation A/B must cover each selected prompt exactly once")
    if args.d7_from:
        return records
    if oracle_replay:
        by_hash = {r["prompt_hash"]: r for r in original}
        for record in records:
            source = by_hash[record["prompt_hash"]]
            for key in ("cache", "oracle", "prompt", "target", "task", "tokens", "length", "cluster_k_max",
                        "recent_size", "alpha_exact_tokens", "oracle_scope", "evidence_positions",
                        "answer_suffix_ids", "answer_start"):
                record[key] = source[key]
            if d5:
                result = record["novelty_tok"]
                change = int(result["correct"]) - int(source["cache"]["correct"])
                record["answer_change"] = {-1: "regressed", 0: "unchanged", 1: "rescued"}[change]
                record["answer_nll_delta_vs_oracle"] = result["answer_nll"] - source["oracle"]["answer_nll"]
    saved = []
    with open(args.out, "w") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
            out.flush()
            saved.append(record)
    if args.replay_d3:
        summarize_d4(saved)
    elif args.relax_flush_replay:
        summarize_relax_flush_replay(saved)
    elif args.relax_generation_ab:
        summarize_relax_generation_ab(saved)
    elif args.relax_cache_swaps:
        summarize_relaxed_swaps(saved)
    elif args.cache_gain_timeline:
        summarize_cache_swaps(saved)
    elif args.replay_cache_gains:
        counts = Counter(r["p1024"] for r in saved)
        print(f"P1024 ranking estimate: fits={counts['fits']} exceeds={counts['exceeds']} "
              f"unknown={counts['unknown']} total={len(saved)}")
    elif args.replay_ab:
        totals = Counter()
        for record in saved:
            per_sample = Counter()
            print(f"sample {record['index']}: {len(record['layers'])} lost full-answer layers")
            for layer in record["layers"]:
                losses = layer["losses"]
                reasons = {loss["reason"] for loss in losses}
                status = next(iter(reasons)) if len(reasons) == 1 else "mixed"
                per_sample[status] += 1
                detail = ", ".join(f"token {loss['position']} {loss['reason']} at flush_end={loss['flush_end']}"
                                   for loss in losses)
                print(f"  layer {layer['layer']}: {detail}")
            print(f"  layer counts: {dict(per_sample)}")
            totals.update(per_sample)
        print(f"total lost layers: {dict(totals)}")
        if args.first_admission_timeline:
            rescued = sum(all(span["cache"]["kept"] for flush in layer["first_admission"] for span in flush["spans"])
                          for record in saved for layer in record["layers"])
            print(f"cache on predict_key's candidates would keep every targeted token at its recorded flush "
                  f"in {rescued}/{totals['never_admitted']} layers")
    elif args.admission_ab:
        summarize_admission_ab(saved, original if args.ab_input and not oracle_replay else None)
    else:
        summarize(saved)


def resize_d7_window(lm, length):
    """Keep the weights and recreate only length-dependent state, as in a fresh GPT."""
    overrides = overrides_for(length, length / ORIGINAL, {})
    model = lm.model
    model.clear_kv_cache()
    lm._eval_cache_ready = False
    lm.cache_budget.clear()
    model.config.block_size = overrides["block_size"]
    model.config.rope_adjustments = overrides.get("rope_adjustments")
    # Use GPT's initial CPU RoPE construction, then match the loaded weights' device and dtype.
    del model.cos, model.sin
    model.max_seq_length = model.config.block_size
    weight = next(model.parameters())
    model.cos, model.sin = model.cos.to(weight), model.sin.to(weight)


def d7_max_new(task, max_new):
    return max(max_new, 64) if task == "niah_single_3" else max_new


def completed_d7_groups(args):
    """Accept only a complete prefix of the original per-group JSONL, before opening it for append."""
    rows = read_jsonl(args.out)
    count, partial = divmod(len(rows), args.samples)
    if not count or partial or count > len(D7_GROUPS):
        raise ValueError(f"--resume-d7 expected complete groups of {args.samples} rows, got {len(rows)}")
    source = read_jsonl(args.d7_from)
    checkpoints = {r["checkpoint"] for r in source}
    if len(checkpoints) != 1:
        raise ValueError("D6 must contain exactly one checkpoint")
    allowed = {p.resolve() for p in _mount_candidates(checkpoints.pop())}
    archived_ab_samples(rows, second_arm="novelty_tok")
    if {r["prompt_hash"] for r in rows}.intersection(r["prompt_hash"] for r in source):
        raise ValueError("D7 results overlap the D6 prompts")
    groups = []
    for i, (task, length) in enumerate(D7_GROUPS[:count]):
        group = rows[i * args.samples:(i + 1) * args.samples]
        expected = (task, length, args.seed, d7_max_new(task, args.max_new), 24, 1024, 2048)
        for index, row in enumerate(group):
            settings = tuple(row[k] for k in ("task", "length", "seed", "max_new", "cluster_k_max",
                                              "alpha_exact_tokens", "recent_size"))
            if (settings != expected or row["index"] != index or Path(row["checkpoint"]).resolve() not in allowed
                    or "oracle" in row):
                raise ValueError(f"D7 resume mismatch in {task} {length} sample {index}")
            a, b = row["cache"], row["novelty_tok"]
            change = int(b["correct"]) - int(a["correct"])
            if (row["answer_change"] != {-1: "regressed", 0: "unchanged", 1: "rescued"}[change]
                    or not math.isclose(row["answer_nll_delta"], b["answer_nll"] - a["answer_nll"])):
                raise ValueError(f"inconsistent D7 pair in {task} {length} sample {index}")
        groups.append(group)
    return groups


def run_d7(args, rank, world_size):
    """Load the checkpoint once per rank and append only missing groups."""
    saved = completed_d7_groups(args) if args.resume_d7 and rank == 0 else []
    completed = [len(saved)]
    if args.resume_d7 and world_size > 1:
        dist.broadcast_object_list(completed, src=0)
    loaded = current_length = None

    def load_group(group):
        nonlocal loaded, current_length
        if loaded is None:
            loaded = build_lm(group)
        elif current_length != group.length:
            resize_d7_window(loaded[1], group.length)
        current_length = group.length
        return loaded

    table = []
    for i, (task, length) in enumerate(D7_GROUPS):
        group = argparse.Namespace(**vars(args))
        group.task, group.length = task, length
        group.max_new = d7_max_new(task, args.max_new)
        if i < completed[0]:
            if rank != 0:
                continue
            rows = saved[i]
            print(f"D7 resume: verified {task} {length} ({len(rows)} pairs), skipping generation", flush=True)
        else:
            rows = run_trace(group, rank, world_size, load_model=load_group)
            if rank == 0:
                with open(args.out, "w" if i == 0 else "a", encoding="utf-8") as out:
                    for row in rows:
                        out.write(json.dumps(row) + "\n")
        if rank == 0:
            label = f"{task} {length // 1024}K"
            summarize_admission_ab(rows, study=f"D7 {label}")
            a, b = "cache", "novelty_tok"
            correct = [sum(r[k]["correct"] for r in rows) for k in (a, b)]
            changes = Counter(r["answer_change"] for r in rows)
            nll = [statistics.mean(r[k]["answer_nll"] for r in rows) for k in (a, b)]
            table.append(f"{label:<22} {len(rows):3} {correct[0]:3} {correct[1]:3} "
                         f"{changes['rescued']:3} {changes['regressed']:3} {correct[1] - correct[0]:+4} "
                         f"{nll[0]:.6f} {nll[1]:.6f} {nll[1] - nll[0]:+.6f}")
        _ACTIVE[0] = None
    if rank == 0:
        print("D7 A=cache B=novelty_tok")
        print("task length              N   A   B  0→1 1→0 net  NLL_A    NLL_B    delta(B-A)")
        print("\n".join(table), flush=True)


def d8_prompts(path):
    """Use D7 only for prompt identity, evidence, depth, decode limit and weights."""
    rows = [r for r in read_jsonl(path) if (r["task"], r["length"]) == ("niah_single_2", 131072)]
    if len(rows) != 64 or len({r["index"] for r in rows}) != 64:
        raise ValueError("D8 requires 64 distinct D7 niah_single_2 128K samples")
    samples = archived_ab_samples(rows, second_arm="novelty_tok")
    if len({(r["checkpoint"], r["max_new"]) for r in rows}) != 1 or any(
        (r["cluster_k_max"], r["alpha_exact_tokens"], r["recent_size"]) != (24, 1024, 2048)
        or len(r["target"]) != 1 or not 0 <= r["novelty_tok"]["depth"] <= 1 for r in rows
    ):
        raise ValueError("D8 requires one D7 checkpoint, decode limit and K24/P1024/Recent2K source")
    # Eight depth strata, interleaved before any F results are known. Rotate the
    # starting stratum so a partially selected final round does not always favor shallow needles.
    samples.sort(key=lambda s: (s["original"]["novelty_tok"]["depth"], s["index"]))
    return [samples[((j + i) % 8) * 8 + i] for i in range(8) for j in range(8)]


def d9_inputs(samples, archive, expected):
    """Pair the D8 F mistakes with D7 text. Never use P1024 correctness to pick controls."""
    by_hash = {s["original"]["prompt_hash"]: s for s in samples}
    errors = []
    rows = read_jsonl(archive)
    if len(rows) != expected:
        raise ValueError(f"D9 expected {expected} D8 mistakes, got {len(rows)}")
    archived_ab_samples(rows, second_arm="oracle")  # Verify saved text and reject duplicate hashes.
    for r in rows:
        src = by_hash.get(r["prompt_hash"])
        if src is None:
            raise ValueError(f"D8 sample {r['index']} is absent from D7")
        original = src["original"]
        fields = ("index", "target", "tokens", "task", "length", "cluster_k_max", "recent_size", "max_new",
                  "evidence_positions", "answer_suffix_ids", "answer_start")
        if (any(r[k] != original[k] for k in fields)
                or Path(r["checkpoint"]).resolve() not in {p.resolve() for p in _mount_candidates(original["checkpoint"])}
                or (r["alpha_exact_tokens"], r["span_max_tokens"], r["B_prime"]) != (2048, 32, 356)
                or r["novelty_tok"]["correct"] or not math.isfinite(r["novelty_tok"]["answer_nll"])
                or r["depth"] != original["novelty_tok"]["depth"]
                or len(r["layers"]) != len(r["novelty_tok"]["evidence_per_layer"])):
            raise ValueError(f"D8 sample {r['index']} is not a matched Alpha F 128K mistake")
        screen = {k: r[k] for k in ("index", "prompt_hash", "depth", "novelty_tok", "layers")}
        errors.append(dict(src, screen=screen))

    mistakes = {r["prompt_hash"] for r in rows}
    excluded = mistakes.copy()
    preferred = set()
    screen_path = Path(archive).with_suffix(".screen.jsonl")
    if screen_path.is_file():
        seen = set()
        for r in read_jsonl(screen_path):
            h = r["prompt_hash"]
            if (h not in by_hash or h in seen or by_hash[h]["index"] != r["index"]
                    or r["selected"] != (h in mistakes) or (r["selected"] and r["correct"])):
                raise ValueError(f"Inconsistent D8 screening record for sample {r['index']}")
            seen.add(h)
            if r["correct"]:
                preferred.add(h)
            else:
                excluded.add(h)  # Includes unselected errors in the last D8 batch.
        if not mistakes.issubset(seen):
            raise ValueError("D8 screen does not cover all archived F mistakes")
    candidates = [s for s in samples if s["original"]["prompt_hash"] not in excluded]
    # D8's screen lacks NLL and traces. Regenerate these controls under F before accepting them.
    candidates.sort(key=lambda s: s["original"]["prompt_hash"] not in preferred)
    print(f"D9 reusing {len(errors)} D8 F mistakes, {len(preferred)} known F successes to verify")
    return errors, candidates


def admission_counts(layers):
    events = [t for layer in layers for f in layer["flushes"] for t in f["targets"]]
    first = [t for t in events if not t["incumbent"]]
    kept = sum(t["reason"] == "kept" for t in first)
    later = sum(t["reason"] == "later_eviction" for t in events)
    return dict(first_spans=len(first), first_kept=kept, later_evicted=later,
                first_admission_rate=kept / len(first) if first else None,
                later_eviction_rate=later / kept if kept else None)


def d11_inputs(path, expected, *, guarded=False):
    """Validate D9 pairs for D11, or sample the completed three-arm D11 archive for D12."""
    rows = read_jsonl(path)
    if len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample index in swap archive")
    if len(rows) < expected or (not guarded and len(rows) != expected):
        raise ValueError(f"Expected {'at least ' if guarded else ''}{expected} swap samples, got {len(rows)} rows")
    samples = archived_ab_samples(rows, second_arm="p3_guard" if guarded else "p3")
    if len({(r["checkpoint"], r["max_new"]) for r in rows}) != 1:
        raise ValueError("Expected a single archived checkpoint and decode limit")
    for r in rows:
        if ((r["task"], r["length"], r["cluster_k_max"], r["recent_size"]) != ("niah_single_2", 131072, 24, 2048)
                or (r["alpha_exact_tokens"], r["span_max_tokens"], r["B_prime"]) != (2048, 32, 356)
                or r["cohort"] != ("f_correct" if r["novelty_tok"]["correct"] else "f_wrong")
                or len(r["target"]) != 1 or not 0 <= r["depth"] <= 1):
            raise ValueError(f"Sample {r['index']} is not a valid Alpha F 128K record")
        for arm in (dynamics.POLICIES if guarded else ("novelty_tok", "p3")):
            result = r[arm]
            if (result["depth"] != r["depth"] or not math.isfinite(result["answer_nll"])
                    or result["admission"] != admission_counts(result["layers"])):
                raise ValueError(f"D11 sample {r['index']} has inconsistent {arm} results")
    if guarded:
        # Rank quantiles include both depth extremes. Never select by correctness.
        samples.sort(key=lambda s: (s["original"]["depth"], s["index"]))
        ranks = np.linspace(0, len(samples) - 1, expected).round().astype(int) if expected > 1 else [len(samples) // 2]
        return [samples[i] for i in ranks]
    return samples


@torch.inference_mode()
def replay_d12(lm, tracer, source, ids):
    """Three independent live prefills. The two F-state trials never update a cache."""
    record = {k: source[k] for k in ("index", "prompt_hash", "depth", "task", "length", "tokens", "cluster_k_max",
                                     "recent_size", "span_max_tokens", "B_prime")}
    record["alpha_exact_tokens"] = lm.log_kv_alpha_exact_tokens
    record["checkpoint"] = lm.checkpoint_dir
    x = torch.as_tensor(ids, device=next(lm.model.parameters()).device)
    positions = torch.arange(len(ids), device=x.device)
    blocks = lm.model.transformer.h
    evidence = set(source["evidence_positions"])
    for arm in dynamics.POLICIES:
        tracer.admission_score = arm
        tracer.pool_flushes = [[] for _ in blocks]
        lm._set_eval_cache()
        try:
            tracer.install(lm.model)
            lm.model(x[None], positions, input_pos_maxp1=len(ids), lm_head_start=len(ids) - 1)
            layers = []
            archived = source[arm]
            if len(archived["layers"]) != len(blocks):
                raise ValueError(f"sample {source['index']}: {arm} layer count differs from D11")
            for i, block in enumerate(blocks):
                cache = block.attn.kv_cache
                events = tracer.pool_flushes[i]
                pool = cache._alpha_positions[0]
                exact = set(pool).union(cache._recent_pos_host[0][:cache.recent_count])
                if (not events or len(pool) != events[-1]["pool_tokens"]
                        or evidence_stats(cache, evidence) != archived["evidence_per_layer"][i]
                        or len(exact.intersection(source["answer_positions"])) != archived["value_exact_per_layer"][i]):
                    raise RuntimeError(f"sample {source['index']} {arm} layer {i}: prefill does not reproduce D11")
                layers.append(dict(layer=i, flushes=events))
            record[arm] = dict(layers=layers, summary=dynamics.summary(layers, lm.log_kv_alpha_exact_tokens))
        finally:
            lm._reset_eval_cache()
    return record


def alpha_f_record(lm, tracer, sample, sample_args, suffix, max_new):
    original = sample["original"]
    ids, offsets, prompt = sample_args[2:5]
    _, key, answer, _, depth = locate(prompt, offsets, sample["outputs"])
    if (not key or not answer or sorted(set(key + answer)) != original["evidence_positions"]
            or suffix != (original["answer_suffix_ids"], original["answer_start"])
            or round(depth, 4) != original["novelty_tok"]["depth"]):
        raise ValueError(f"sample {sample['index']}: archived evidence, depth or gold tokens changed")
    if tracer.f_study == "D12":
        if (key, answer) != (original["key_positions"], original["answer_positions"]) or len(ids) > lm.model.max_seq_length:
            raise ValueError(f"sample {sample['index']}: D11 evidence or prefill window mismatch")
        return replay_d12(lm, tracer, original, ids)
    if len(ids) + max(max_new, len(suffix[0])) > lm.model.max_seq_length:
        raise ValueError(f"sample {sample['index']} exceeds the 128K generation window")
    tracer.admission_score = "novelty_tok"
    d11 = tracer.f_study == "D11"
    if not d11 and "screen" not in sample:
        events = tracer.d4 = [[] for _ in lm.model.transformer.h]
        baseline = trace_sample(*sample_args, gold_suffix=suffix)
        return dict(index=sample["index"], prompt_hash=original["prompt_hash"], depth=baseline["depth"],
                    novelty_tok=baseline, layers=[dict(layer=i, flushes=f) for i, f in enumerate(events)])

    row = original if d11 else sample["screen"]
    if row["prompt_hash"] != original["prompt_hash"]:
        raise ValueError("Alpha F screen and prompt hashes differ")
    record = dict(index=row["index"], prompt_hash=row["prompt_hash"], depth=row["depth"],
                  task=original["task"], length=original["length"], tokens=len(ids), prompt=prompt,
                  target=sample["outputs"], checkpoint=lm.checkpoint_dir, max_new=max_new,
                  cluster_k_max=lm.log_kv_cluster_k_max, recent_size=lm.log_kv_recent_size,
                  alpha_exact_tokens=lm.log_kv_alpha_exact_tokens, span_max_tokens=lm.log_kv_alpha_span_max_tokens,
                  B_prime=lm.log_kv_B_prime, key_positions=key, answer_positions=answer,
                  evidence_positions=original["evidence_positions"], answer_suffix_ids=suffix[0], answer_start=suffix[1])
    if d11 or tracer.f_study == "D9":
        if d11:
            if (key, answer) != (row["key_positions"], row["answer_positions"]):
                raise ValueError(f"D11 sample {row['index']}: key or answer positions changed")
            record["p3"] = row["p3"]
            baseline = row["novelty_tok"]
        else:
            baseline = dict(row["novelty_tok"], layers=row["layers"], admission=admission_counts(row["layers"]))
        n_layers = len(lm.model.transformer.h)
        if len(baseline["layers"]) != n_layers or (d11 and len(row["p3"]["layers"]) != n_layers):
            raise ValueError("Model and archived trace layer counts differ")
        arm = tracer.admission_score = "p3_guard" if d11 else "p3"
        events = tracer.d4 = [[] for _ in lm.model.transformer.h]
        result = trace_sample(*sample_args, gold_suffix=suffix)
        result["layers"] = [dict(layer=i, flushes=f) for i, f in enumerate(events)]
        result["admission"] = admission_counts(result["layers"])
        change = int(result["correct"]) - int(baseline["correct"])
        return dict(**record, cohort="f_correct" if baseline["correct"] else "f_wrong",
                    novelty_tok=baseline, second_arm=arm, **{arm: result},
                    answer_change={-1: "regressed", 0: "unchanged", 1: "rescued"}[change],
                    answer_nll_delta=result["answer_nll"] - baseline["answer_nll"])
    if row["novelty_tok"]["correct"]:
        raise ValueError("D8 Oracle requires a hash-matched Alpha F mistake")
    # The greedy F answer is already recorded. Replay only the gold continuation
    # with a clean F cache, then reuse the same model for continuous protection.
    lm._set_eval_cache()
    tracer.install(lm.model)
    prompt_ids = torch.as_tensor(ids, device=next(lm.model.parameters()).device)
    row["novelty_tok"].update(answer_nll(lm.model, prompt_ids, suffix, [], [], lm._reset_eval_cache))
    tracer.admission_score = "oracle"
    oracle = trace_sample(*sample_args, gold_suffix=suffix)
    return dict(**record, novelty_tok=row["novelty_tok"], layers=row["layers"],
                oracle_scope="key_value_spans", second_arm="oracle", oracle=oracle,
                answer_change="rescued" if oracle["correct"] else "unchanged",
                answer_nll_delta=oracle["answer_nll"] - row["novelty_tok"]["answer_nll"])


def summarize_d8(rows):
    if not rows:
        print("D8: no F mistakes in the archive, no Oracle pairs")
        return
    rescued = [r["index"] for r in rows if r["oracle"]["correct"]]
    print(f"D8 F errors only: rescued={len(rescued)}/{len(rows)} {rescued} "
          f"still wrong={[r['index'] for r in rows if not r['oracle']['correct']]}")
    for arm in ("novelty_tok", "oracle"):
        print(f"{arm}: mean Answer NLL={statistics.mean(r[arm]['answer_nll'] for r in rows):.6f}")
    summarize_nll(rows, "novelty_tok", "oracle")
    events = [t for r in rows for layer in r["layers"] for f in layer["flushes"] for t in f["targets"]]
    first = Counter(t["reason"] for t in events if not t["incumbent"])
    later = sum(t["reason"] == "later_eviction" for t in events)
    print(f"F prefill key/value spans: first kept={first['kept']}/{sum(first.values())} "
          f"later evicted={later}/{first['kept']} first outcomes={dict(first)}")
    losses = Counter(t["reason"] for t in events if t["reason"] != "kept")
    total = sum(losses.values())
    for reason in ("score_insufficient", "whole_span_threshold", "same_flush_eviction", "capacity", "later_eviction"):
        pct = f"{losses[reason]/total:.2%}" if total else "n/a"
        print(f"{reason}: {losses[reason]}/{total} ({pct})")


def summarize_f_swaps(rows):
    def ratio(n, d):
        return f"{n}/{d} ({n/d:.2%})" if d else "0/0 (n/a)"

    arm = rows[0]["second_arm"]
    controls = ("novelty_tok", "p3") if arm == "p3_guard" else ("novelty_tok",)
    wrong = [r for r in rows if not r["novelty_tok"]["correct"]]
    correct = [r for r in rows if r["novelty_tok"]["correct"]]
    for before in controls:
        rescued = sorted(r["index"] for r in rows if not r[before]["correct"] and r[arm]["correct"])
        regressed = sorted(r["index"] for r in rows if r[before]["correct"] and not r[arm]["correct"])
        n_ok = sum(r[before]["correct"] for r in rows)
        print(f"{before} -> {arm}: rescued={ratio(len(rescued), len(rows)-n_ok)} {rescued} "
              f"regressed={ratio(len(regressed), n_ok)} {regressed} net={len(rescued)-len(regressed):+d}")
    for label, group in (("all", rows), ("F wrong", wrong), ("F correct", correct)):
        if not group:
            continue
        print(f"[{label}] n={len(group)}")
        for name in (*controls, arm):
            counts = [r[name]["admission"] for r in group]
            first = sum(c["first_spans"] for c in counts)
            kept = sum(c["first_kept"] for c in counts)
            later = sum(c["later_evicted"] for c in counts)
            reasons = Counter(t["reason"] for r in group for layer in r[name]["layers"]
                              for f in layer["flushes"] for t in f["targets"])
            print(f"{name}: correct={sum(r[name]['correct'] for r in group)}/{len(group)} "
                  f"mean NLL={statistics.mean(r[name]['answer_nll'] for r in group):.6f} "
                  f"first kept={ratio(kept, first)} same-flush evicted={reasons['same_flush_eviction']} "
                  f"later evicted={ratio(later, kept)} final={ratio(kept-later, first)} "
                  f"guard rejected={reasons['density_guard']}")
        for before in controls:
            summarize_nll(group, before, arm)


def screen_f_samples(args, samples, total, batch, rank, world_size, ev):
    d9 = args.f_study == "D9"
    target = "successes" if d9 else "mistakes"
    selected = []
    screen_path = Path(args.out).with_suffix(".screen.jsonl")
    if rank == 0:
        print(f"screen={screen_path} target={args.samples} F {target}", flush=True)
        screen_path.write_text("", encoding="utf-8")
    for start in range(0, total, world_size):
        items = samples[start:start + world_size] if rank == 0 else None
        screened = batch(items)
        if rank == 0:
            with screen_path.open("a", encoding="utf-8") as out:
                for sample, row in zip(items, screened, strict=True):
                    if (row["index"], row["prompt_hash"]) != (sample["index"], sample["original"]["prompt_hash"]):
                        raise RuntimeError("Alpha F screening order or hash mismatch")
                    take = row["novelty_tok"]["correct"] == d9 and len(selected) < args.samples
                    if take:
                        selected.append(dict(sample, screen=row))
                    out.write(json.dumps(dict(index=row["index"], prompt_hash=row["prompt_hash"], depth=row["depth"],
                                              selected=take, correct=row["novelty_tok"]["correct"],
                                              generated=row["novelty_tok"]["generated"])) + "\n")
            print(f"{args.f_study} screened={start + len(items)}/{total} "
                  f"F {target} selected={len(selected)}/{args.samples}", flush=True)
        if ev._broadcast_obj(len(selected) >= args.samples):
            break

    if rank == 0 and len(selected) < args.samples:
        print(f"{args.f_study}: archive exhausted, only {len(selected)} F {target} available", flush=True)
    return selected


def run_f_study(args, rank, world_size):
    from transformers import AutoTokenizer
    d9, d11, d12 = bool(args.d9_from), bool(args.d11_from), bool(args.d12_from)
    args.f_study = "D12" if d12 else "D11" if d11 else "D9" if d9 else "D8"
    errors = []
    samples = None
    meta = [None]
    if rank == 0:
        if d12:
            samples = d11_inputs(args.d12_from, args.samples, guarded=True)
            print("D12 depth sample (index, depth):", [(s["index"], s["original"]["depth"]) for s in samples], flush=True)
        elif d11:
            samples = d11_inputs(args.d11_from, args.samples)
            print(f"D11 verified {len(samples)} D9 pairs. Reusing F and P3, running p3_guard only.", flush=True)
        else:
            samples = d8_prompts(args.d7_prompts if d9 else args.d8_from)
        source = samples[0]["original"]
        if d9:
            errors, samples = d9_inputs(samples, args.d9_from, args.samples)
        meta[0] = source["checkpoint"], source["max_new"], len(samples)
    if world_size > 1:
        dist.broadcast_object_list(meta, src=0)
    args.checkpoint, args.max_new, total = meta[0]
    args.task, args.length, args.admission_ab = "niah_single_2", 131072, True
    ev, lm = build_lm(args)
    tokenizer = AutoTokenizer.from_pretrained(args.hf_tokenizer or lm.tokenizer_dir)

    def batch(items):
        if world_size == 1:
            return list(trace_records(args, ev, lm, tokenizer, items))
        shards = [items[i::world_size] for i in range(world_size)] if rank == 0 else None
        local = [None]
        dist.scatter_object_list(local, shards, src=0)
        result = list(trace_records(args, ev, lm, tokenizer, local[0]))
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(result, gathered, dst=0)
        if rank == 0:
            return [row for shard in gathered for row in shard]

    if rank == 0:
        print(f"{args.f_study} Alpha F 128K K24 P2048 span32 B'=356 checkpoint={lm.checkpoint_dir}", flush=True)
    if d11 or d12:
        selected = samples
    else:
        selected = errors + screen_f_samples(args, samples, total, batch, rank, world_size, ev)
    pairs = batch(selected)
    if rank == 0:
        by_hash = {r["prompt_hash"]: r for r in pairs}
        if len(pairs) != len(selected) or len(by_hash) != len(selected):
            raise RuntimeError("Missing or duplicate Alpha F pairs")
        ordered = [by_hash[s["original"]["prompt_hash"]] for s in selected]
        with open(args.out, "w", encoding="utf-8") as out:
            for row in ordered:
                if d12:
                    print(f"sample {row['index']} depth={row['depth']:.4f} F/P3/D11 prefill verified")
                    out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    continue
                arm = row["second_arm"]
                if d11:
                    print(f"sample {row['index']}: F/P3/p3_guard "
                          + " ".join(f"{int(row[a]['correct'])}/{row[a]['answer_nll']:.6f}"
                                     for a in ("novelty_tok", "p3", arm)) + " (correct/NLL)")
                else:
                    print(f"sample {row['index']}: F -> {arm} {int(row['novelty_tok']['correct'])}->{int(row[arm]['correct'])} "
                          f"delta NLL={row['answer_nll_delta']:+.6f}")
                out.write(json.dumps(row) + "\n")
        if d12:
            dynamics.summarize(ordered)
        elif d9 or d11:
            summarize_f_swaps(ordered)
        else:
            summarize_d8(ordered)


def run_d15(args, rank, world_size):
    from unused import niah_d15

    niah_d15.run(args, rank, world_size, Tracer("none", admission_ab=True), build_lm)


def run_d19(args, rank, world_size):
    from unused import niah_d19

    if args.d23_from and rank == 0:
        candidates = _mount_candidates(args.d23_from[1])
        args.d23_from[1] = next((p for p in candidates if p.exists()), candidates[0])
    niah_d19.run(args, rank, world_size, build_lm, ruler_samples, render_prompt)


def run_multitarget_archive(args, rank, world_size):
    from unused import niah_d21

    niah_d21.run(args, rank, world_size, build_lm)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="experiment YAML, as for eval.sh")
    p.add_argument("--checkpoint", default=None, help="defaults to the YAML save_path (latest step_*, either ModelArts mount)")
    p.add_argument("--hf-tokenizer", help="HF tokenizer dir for sample generation (defaults to the model's tokenizer)")
    p.add_argument("--task", choices=("niah_single_2", "niah_single_3"), default="niah_single_2")
    p.add_argument("--length", type=int, default=None)
    p.add_argument("--samples", type=int, help="default 8 including D12, D8/D9 16 per cohort, D11 expects 32 pairs")
    p.add_argument("--seed", type=int, help="seed Python and NumPy before drawing RULER prompts on rank 0")
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--oracle", default="none", help="none | all | from:<layer> | layers:<a,b,...>")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--d28b-from", metavar="D26.jsonl",
                      help="trace Greedy interventions and original Beam paths on 18 archived P3 prompts")
    mode.add_argument("--d26-from", metavar="D23.jsonl",
                      help="all 64 D23 prompts, P3 only, standard beam 2 vs greedy-anchored beam 2")
    mode.add_argument("--d23-from", nargs=2, metavar=("D19.jsonl", "P3_REPORT_OR_DIRECTORY"),
                      help="D22-B on 32 new prompts per task, excluding D19 and the D13 128K P3 RULER report(s)")
    mode.add_argument("--d22b-from", metavar="D19.jsonl",
                      help="all 64 D19 prompts, P3 and D18 x greedy and beam search (width 2, length penalty 1)")
    mode.add_argument("--d21-from", metavar="D19.jsonl",
                      help="paired 128K retention, attention and four-way fixed-prefix NLL on D19 cohorts")
    mode.add_argument("--d19-from", metavar="P3_REPORT_OR_DIRECTORY",
                      help="128K P3 RULER report or long128k folder. Generate fresh paired four-target retrieval prompts")
    mode.add_argument("--d15-from", nargs=2, metavar=("F.json", "P3.json"),
                      help="prefill 8 paired prompts per 128K task from the two official RULER reports")
    mode.add_argument("--d12-from", metavar="D11.jsonl", help="prefill only, sample by depth and compare pool dynamics")
    mode.add_argument("--d11-from", metavar="D9.jsonl", help="run guarded P3 only, paired with archived F and P3")
    mode.add_argument("--d9-from", metavar="D8.jsonl", help="F vs live P3 on D8 mistakes and F-correct D7 controls")
    p.add_argument("--d7-prompts", metavar="D7.jsonl", help="original D7 prompt archive for D9")
    mode.add_argument("--d8-from", metavar="D7.jsonl", help="screen D7 128K with F, pair --samples mistakes with Oracle")
    mode.add_argument("--d7-from", metavar="D6.jsonl", help="four fresh paired groups using the D6 checkpoint")
    p.add_argument("--resume-d7", action="store_true", help="verify complete D7 groups in --out and append remaining groups")
    mode.add_argument("--admission-ab", action="store_true", help="compare cache with the selected second arm")
    mode.add_argument("--replay-d3", help="D4 native prefill and same-state selection diagnostics from D3 JSONL")
    mode.add_argument("--replay-ab", help="match original A/B prompts by hash and trace layers where only cache kept the full answer")
    mode.add_argument("--replay-cache-gains", help="record cache-only prefill ranks where predict_key alone kept the full answer")
    p.add_argument("--expected-gain-layers", type=int, help="require this many sample-layers with --replay-cache-gains")
    timeline_mode = p.add_mutually_exclusive_group()
    timeline_mode.add_argument("--cache-gain-timeline", help="with --replay-cache-gains, trace swaps for saved P1024 crossovers")
    timeline_mode.add_argument("--relax-cache-swaps", metavar="SWAPS.jsonl",
                               help="replay a local 10%% threshold relaxation at these saved native swaps")
    timeline_mode.add_argument("--relax-generation-ab", metavar="RELAXED.jsonl",
                               help="run paired generation on the prompts in a saved 10%% relaxation replay")
    timeline_mode.add_argument("--relax-flush-replay", metavar="GENERATION.jsonl",
                               help="replay prefill and trace the target flushes in saved generation A/B results")
    p.add_argument("--expected-rescued-spans", type=int, help="require this many tracked spans in generation or flush replay")
    p.add_argument("--control-layer", nargs=2, type=int, metavar=("SAMPLE", "LAYER"), action="append", default=[],
                   help="also trace this both-fit sample-layer from the swap timeline")
    p.add_argument("--expected-hits", type=int, help="require this many P1024 crossovers in the swap timeline")
    p.add_argument("--ab-input", help="predict_key archive for Hybrid, cache/Oracle archive for admission_only or novelty_tok")
    p.add_argument("--held-out-from", help="D6: use the D5 checkpoint and exclude D5 prompt hashes from fresh samples")
    p.add_argument("--prompts", help="with --replay-ab, JSONL containing the original prompt text or RULER input rows")
    p.add_argument("--first-admission-timeline", help="with --replay-ab, use a saved timeline to compare first-admission swap decisions")
    p.add_argument("--admission-score", choices=("cache", "predict_key", "hybrid", "oracle", "admission_only", "novelty_tok"),
                   default="cache",
                   help="score that drives exact-pool selection (hybrid: predict_key orders attempts, cache values "
                        "each swap; oracle: persistent key/value protection; admission_only: first closed flush only)")
    p.add_argument("--device", default="cuda", help="torchrun assigns CUDA devices using LOCAL_RANK")
    p.add_argument("--out", default="niah_needle_trace.jsonl")
    args = p.parse_args()
    replay_multi = args.d21_from or args.d22b_from or args.d26_from or args.d28b_from
    fresh_multi = args.d19_from or args.d23_from
    if args.length is None:
        args.length = 131072 if fresh_multi or replay_multi else 32768
    if replay_multi and (args.length != 131072 or args.samples is not None or args.max_new is not None
                         or args.ab_input or args.oracle != "none" or args.admission_score != "cache"
                         or args.task != "niah_single_2" or args.seed is not None):
        p.error("Multi-target replay fixes prompts, length, generation budget and policies from the archive")
    if args.max_new is None:
        args.max_new = 128 if fresh_multi or replay_multi else 32
    if fresh_multi:
        if (args.length != 131072 or args.max_new != 128 or args.ab_input or args.oracle != "none"
                or args.admission_score != "cache" or args.task != "niah_single_2"):
            p.error("D19/D23 control both tasks and policies and use the 128K RULER generation settings")
        if args.samples is None:
            args.samples = 32
        if args.d23_from:
            if args.samples != 32:
                p.error("D23 requires exactly 32 prompts per task")
            if args.seed is None:
                args.seed = 2301
        if args.samples < 1 or args.seed is None:
            p.error("D19/D23 require --seed and positive --samples per task")
    if args.d15_from:
        if args.samples not in (None, 8) or args.ab_input or args.oracle != "none" or args.admission_score != "cache":
            p.error("D15 selects 8 per task and controls both policies from the F and P3 reports")
        if Path(args.out).resolve() == Path(args.d15_from[1]).resolve():
            p.error("D15 output must differ from the P3 report")
    if args.samples is None:
        args.samples = 32 if args.d11_from else 16 if args.d8_from or args.d9_from else 8
    if bool(args.d7_prompts) != bool(args.d9_from):
        p.error("--d9-from D8.jsonl and --d7-prompts D7.jsonl must be supplied together")
    f_archive = args.d8_from or args.d9_from or args.d11_from or args.d12_from
    if f_archive:
        if args.ab_input or args.oracle != "none" or args.admission_score != "cache" or args.task != "niah_single_2":
            p.error("Alpha F diagnostics control the policies and require niah_single_2")
        if not 1 <= args.samples <= 64:
            p.error("Alpha F diagnostics require --samples between 1 and 64")
        if not (args.d11_from or args.d12_from):
            inputs = [Path(f_archive)]
            if args.d9_from:
                inputs.extend([Path(args.d7_prompts), Path(args.d9_from).with_suffix(".screen.jsonl")])
            outputs = {Path(args.out).resolve(), Path(args.out).with_suffix(".screen.jsonl").resolve()}
            if outputs & {p.resolve() for p in inputs}:
                p.error("D8/D9 outputs must differ from the input archives and screen")
    if args.resume_d7 and not args.d7_from:
        p.error("--resume-d7 requires --d7-from")
    if args.d7_from:
        if args.ab_input or args.held_out_from or args.admission_score not in ("cache", "novelty_tok"):
            p.error("--d7-from uses only the D6 archive and compares cache with novelty_tok")
        args.admission_ab = True
        args.admission_score = "novelty_tok"
    if args.replay_d3 and (args.oracle != "none" or args.admission_score != "cache"):
        p.error("--replay-d3 requires native cache scoring without Oracle protection")
    if args.admission_score == "oracle" and (not args.admission_ab or args.samples < 1 or args.max_new < 1):
        p.error("oracle requires --admission-ab, positive --samples and positive --max-new")
    if (args.admission_ab or args.replay_ab or args.replay_cache_gains) and args.oracle != "none":
        p.error("A/B and archived replay require --oracle none")
    if args.replay_cache_gains and args.admission_score != "cache":
        p.error("--replay-cache-gains requires --admission-score cache")
    if args.expected_gain_layers is not None and (not args.replay_cache_gains or args.expected_gain_layers < 1):
        p.error("--expected-gain-layers must be positive and requires --replay-cache-gains")
    swap_input = args.cache_gain_timeline or args.relax_cache_swaps or args.relax_generation_ab
    if (swap_input or args.relax_flush_replay) and not args.replay_cache_gains:
        p.error("a swap timeline or flush replay requires --replay-cache-gains")
    if (args.control_layer or args.expected_hits is not None) and not swap_input:
        p.error("--control-layer and --expected-hits require a swap timeline")
    if args.expected_rescued_spans is not None and (
        not (args.relax_generation_ab or args.relax_flush_replay) or args.expected_rescued_spans < 1
    ):
        p.error("--expected-rescued-spans must be positive and requires --relax-generation-ab or --relax-flush-replay")
    if args.relax_generation_ab and args.max_new < 1:
        p.error("--relax-generation-ab requires --max-new of at least one")
    if args.admission_score == "admission_only" and (not args.ab_input or args.max_new < 1):
        p.error(f"{args.admission_score} requires --ab-input with the Oracle archive and positive --max-new")
    if args.admission_score == "novelty_tok":
        if not args.admission_ab or args.samples < 1 or args.max_new < 1:
            p.error("novelty_tok requires --admission-ab, positive --samples and positive --max-new")
        if not args.ab_input and args.seed is None:
            p.error("D6 and D7 require --seed for fresh prompts")
    if args.held_out_from and (args.ab_input or args.admission_score != "novelty_tok"):
        p.error("--held-out-from requires novelty_tok without --ab-input")
    if args.ab_input and not (args.admission_ab and args.admission_score in ("hybrid", "admission_only", "novelty_tok")):
        p.error("--ab-input requires --admission-ab --admission-score hybrid, admission_only or novelty_tok")
    if args.prompts and not args.replay_ab:
        p.error("--prompts requires --replay-ab")
    if args.first_admission_timeline and not args.replay_ab:
        p.error("--first-admission-timeline requires --replay-ab")
    if admission_archive(args) and args.checkpoint:
        p.error("archived A/B runs read the exact checkpoint from the input JSONL")
    if Path(args.out).resolve() in {
        Path(src).resolve() for src in (admission_archive(args), swap_input,
                                        args.relax_flush_replay, args.prompts, args.first_admission_timeline) if src
    }:
        p.error("--out must differ from the A/B, prompt and timeline inputs")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    run = run_d15 if args.d15_from else run_f_study if f_archive else run_d7 if args.d7_from else run_trace
    if fresh_multi:
        run = run_d19
    if replay_multi:
        run = run_multitarget_archive
    if world_size == 1:
        # Direct launches can inherit a parent job's rank without its process group.
        os.environ["RANK"] = "0"
        run(args, rank=0, world_size=1)
        return
    if torch.device(args.device).type == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"])
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        visible = torch.cuda.device_count()
        if local_world_size > visible:
            p.error(f"torchrun launched {local_world_size} local ranks but only {visible} CUDA devices are visible")
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
    dist.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        run(args, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
