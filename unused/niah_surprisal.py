"""Would LM surprisal keep the NIAH needle? (GPU diagnostic, no training, does not change any run)

Each token's surprisal, s[t] = -log2 p(ids[t] | ids[:t]) in bits, is the model's own code length for
it: what it cannot predict from context, the definition of an incompressible token. This script
builds the model and cache eval.py builds from an experiment YAML, prefills lm-eval's own NIAH
prompts (RULER's template and the eval_tasks/niah_cue variants), and computes every token's
surprisal from the final hidden states in chunks (logits are never held for the whole prompt).

It then cuts the prompt into Alpha's candidate spans (natural boundaries, span cap) and, for
several span scores built from token surprisal, asks where the needle's span ranks among the spans
that leave the recent window:

    max     the span's largest token surprisal
    top4    the mean of its four largest
    mean    its mean token surprisal
    uni_max the largest running in-document unigram code length (no LM; a rarity reference)

"tokens_needed" is the exact-pool budget a pure score order needs to hold the needle span: the
tokens of every span that outranks it plus its own. It is an offline estimate of the final pool
(the streaming pool also gives kept spans a 1.1x bonus); a needle inside the last recent-window
tokens is kept whatever the scores. The record also lists the spans that outrank the needle the
most, to show what competes with it.

Launch it in the training environment with diag.sh (majob.sh's environment, one process):

    bash diag.sh unused/niah_surprisal.py --config exp/qwen1.7b-32k/arc_gamma_k12_b128_p1024_2k.yaml \\
        --tasks niah_single_2,niah_single_2_words,niah_single_2_words_qend --samples 32 --out surprisal.jsonl

Every run writes its per-task summary to ``<out stem>.summary.txt`` beside ``--out``;
``--report <out>.jsonl`` rebuilds that summary from a finished run without the model.

``--save-surprisal <file>.npz`` also keeps every prompt's ids and token surprisal (with the needle's
positions and the cache settings) for the CPU replay of exact-pool policies, unused/pool_policy_sim.py.

With a LogKV cache, every record also says, per asked value, the share of layers whose real cache
holds all of its tokens exact (exact pool or recent window) right after the prefill ("exact_layers";
the summary's "real cache" line). With a surprisal-admission YAML the surprisal is the cache's own.

--trace-first-merge compares dense and v2 greedy outputs on the same checkpoint. It reports
failures with exact key/value provenance through the first lossy merge, legal Beta cuts that
could retain the singleton, and an equal-persistent-byte H₂O capacity estimate. It ranks first
losses from Beta and the shared tier together and simulates three copy-pool policies at 256 and
1024 slots per layer and KV group. Trace timings include diagnostic GPU synchronization.
Use `--devices 0,1,2,3,4,5,6,7` to split the sample set among independent GPU workers. The
parent selects up to `--failures` distinct misses per task after screening and writes one JSONL file.
With `--compare-copy-gain`, rank the same committed first losses by residual and by marginal
readout gain at P=1024. Each failure includes its prompt for future replay.
Use `--generate-copy-gain` for paired generation with the actual P=1024 pool, or `--qa2-dense`
to record QA2 responses before Dense screening. `--qa2-answer-cue` appends `Answer:` on a new line.
Add `--multikey-retention` to the paired mode to replay the eight Multikey cases from the saved results.
Use `--multikey-span --samples 32` to run joint retention on all saved Multikey prompts.
Use `--multikey-span-paired --samples 64` to run both policies on disjoint Multikey prompts.
Use `--multikey-span-mean --samples 64` to replay those prompts with mean span priorities.

    LOGKV_EVAL_PREFILL_CHUNK=0 bash diag.sh unused/niah_surprisal.py \\
        --config exp/qwen8b-32k/eval_ulysses_k12_reference.yaml \\
        --trace-first-merge --tasks niah_single_2,niah_single_3 --out niah_first_merge.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# RULER's word list includes phrases, so a key or word value can contain spaces.
NEEDLE_RE = re.compile(r"One of the special magic (?:numbers|uuids|words) for ([^.\r\n]+?) is: ([^.\r\n]+)\.")
SCORES = ("max", "top4", "mean", "sum", "uni_max")
BUDGETS = (256, 1024, 2048)
COPY_BUDGETS = (256, 1024)
COPY_SEED = 0
GAIN_BUDGET = 1024
COPY_ALPHA_SWEEP = {"alpha_1": 1.0, "alpha_0.5": 0.5, "alpha_0.25": 0.25}
SPAN_PAIRED_SAMPLE_SEED = 1
SPAN_REFERENCE_COUNT = 32
MERGE_SITES = ("beta", "shared_tier")
# Task name -> RULER generator settings; a suffix _qend / _preamble / _paraphrase picks the niah_cue template.
# The multi-needle tasks are lm-eval's (niah_utils): four keys, four values for one key, or four queried keys.
BASES = {"niah_single_1": dict(type_haystack="repeat", type_needle_v="numbers"),
         "niah_single_2": dict(type_haystack="essay", type_needle_v="numbers"),
         "niah_single_3": dict(type_haystack="essay", type_needle_v="uuids"),
         "niah_single_2_words": dict(type_haystack="essay", type_needle_v="words"),
         "niah_multikey_1": dict(type_haystack="essay", type_needle_v="numbers", num_needle_k=4),
         "niah_multikey_2": dict(type_haystack="needle", type_needle_v="numbers"),
         "niah_multivalue": dict(type_haystack="essay", type_needle_v="numbers", num_needle_v=4),
         "niah_multiquery": dict(type_haystack="essay", type_needle_v="numbers", num_needle_q=4)}
VARIANTS = ("qend", "preamble", "paraphrase")


def token_surprisal(model, ids, prepare=None, chunk: int = 1024) -> np.ndarray:
    """Bits per token, s[t] = -log2 p(ids[t] | ids[:t]) (s[0] = nan), from one prefill of ``ids``.

    ``prepare`` (e.g. eval's cache setup) runs first and the prefill then uses the cache; without it
    the model runs uncached. Only the last position's logits leave the forward; the final hidden
    states are captured and projected ``chunk`` positions at a time. With surprisal admission on
    (the model then prefills in chunks and keeps every token's surprisal), the values are the ones
    the cache itself used.
    """
    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=device)[None]
    captured = {}
    hook = model.transformer.h[-1].register_forward_hook(lambda module, inputs, out: captured.update(h=out))
    try:
        with torch.no_grad():
            if prepare is not None:
                prepare()
                model(x, input_pos=torch.arange(x.size(1), device=device), lm_head_start=x.size(1) - 1)
            else:
                model(x, lm_head_start=x.size(1) - 1)
    finally:
        hook.remove()
    stream = getattr(model, "log_kv_surprisal_stream", None)
    if prepare is not None and stream is not None:
        out = np.array(stream._rows[0][:x.size(1)], dtype=np.float64)
        out[0] = np.nan
        return out
    h, targets = captured["h"][0], x[0, 1:]
    softcap = model.config.final_logit_softcapping
    out = np.full(x.size(1), np.nan)
    with torch.no_grad():
        for start in range(0, x.size(1) - 1, chunk):
            stop = min(start + chunk, x.size(1) - 1)
            logits = model.lm_head(model.transformer.ln_f(h[start:stop])).float()
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            logp = logits.log_softmax(-1).gather(-1, targets[start:stop, None])[:, 0]
            out[start + 1:stop + 1] = (-logp / math.log(2)).cpu().numpy()
    return out


def exact_layers(model, asked) -> list[float]:
    """Per asked value [lo, hi): the share of layers whose cache holds every one of its tokens exact
    (Alpha's exact pool or the recent window) right after the prefill, read from the real cache."""
    caches = [block.attn.kv_cache for block in model.transformer.h]
    out = []
    for lo, hi in asked:
        held = 0
        for cache in caches:
            exact = set(getattr(cache, "_alpha_positions", [[]])[0])
            if getattr(cache, "recent_count", 0):
                first = int(cache._recent_pos_host[0][0])
                exact.update(range(first, first + int(cache.recent_count)))
            held += all(t in exact for t in range(lo, hi))
        out.append(held / len(caches))
    return out


def unigram_code_length(ids, vocab: int) -> np.ndarray:
    """Running in-document unigram code length in bits (Krichevsky-Trofimov over a ``vocab``-token alphabet)."""
    ids = np.asarray(ids, dtype=np.int64)
    counts: dict[int, int] = {}
    out = np.empty(len(ids))
    for t, token in enumerate(ids.tolist()):
        out[t] = -math.log2((counts.get(token, 0) + 0.5) / (t + 0.5 * vocab))
        counts[token] = counts.get(token, 0) + 1
    return out


def cut(ids, boundary, max_span: int) -> tuple[np.ndarray, np.ndarray]:
    from litgpt.alpha_log_kv import _new_runs

    """Alpha's candidate spans [start, stop) over the whole prompt: natural boundaries and the span cap."""
    ids = np.asarray(ids, dtype=np.int64)
    ends = boundary[ids]
    _, starts, stops, _ = _new_runs(np.arange(len(ids)), ends, 0, 0, max_span)
    return starts, stops


def span_scores(values, starts, stops) -> dict[str, np.ndarray]:
    """Per-span scores from per-token surprisal; nan tokens (the first one) are ignored."""
    out = {name: np.full(len(starts), -np.inf) for name in ("max", "top4", "mean", "sum")}
    for i, (a, b) in enumerate(zip(starts, stops)):
        part = values[a:b]
        part = part[np.isfinite(part)]
        if len(part):
            out["max"][i] = part.max()
            out["top4"][i] = np.sort(part)[-4:].mean()
            out["mean"][i] = part.mean()
            out["sum"][i] = part.sum()  # the span's code length, -log2 p(span)
    return out


def needle_rank(scores, starts, stops, target: int, archived) -> dict:
    """Rank and tokens_needed of span ``target`` among the ``archived`` spans (bool mask)."""
    lengths = stops - starts
    better = archived & (scores > scores[target])
    better[target] = False
    return dict(rank=int(better.sum()) + 1, tokens_needed=int(lengths[better].sum() + lengths[target]),
                percentile=round(float((scores[archived] <= scores[target]).mean()), 4),
                score=round(float(scores[target]), 3))


def locate(prompt, offsets, asked=(), *, asked_only=False):
    """Every needle in prompt order: its sentence's and its value's token indices, the value, and whether
    the question asks for it (``asked``: the sample's answers); plus the first needle's relative depth."""
    needles = []
    for match in NEEDLE_RE.finditer(prompt):
        if asked_only and match.group(2) not in asked:
            continue
        s, e = match.span()
        ks, ke = match.span(1)
        vs, ve = match.span(2)
        needles.append(dict(needle=[i for i, (a, b) in enumerate(offsets) if a < e and b > s],
                            key=[i for i, (a, b) in enumerate(offsets) if a < ke and b > ks],
                            value=[i for i, (a, b) in enumerate(offsets) if a < ve and b > vs],
                            text=match.group(2), asked=match.group(2) in asked))
    if not needles:
        raise RuntimeError("needle sentence not found in prompt")
    return needles, NEEDLE_RE.search(prompt).start() / max(len(prompt), 1)


def analyse(ids, surprisal, boundary, max_span, recent, needles, decode, competitors=5) -> dict:
    """Each needle's rank under every score and its token surprisal; the top-level fields describe the first
    asked needle (else the first), with the spans that outrank it most."""
    starts, stops = cut(ids, boundary, max_span)
    scores = span_scores(surprisal, starts, stops)
    scores["uni_max"] = span_scores(unigram_code_length(ids, len(boundary)), starts, stops)["max"]
    archived = stops <= len(ids) - recent
    per = []
    for order, n in enumerate(needles):
        target = int(np.searchsorted(stops, n["value"][0], side="right"))  # the span holding the first value token
        entry = dict(order=order, value=n["text"], asked=n["asked"], target=target,
                     needle_span=[int(starts[target]), int(stops[target])], in_recent=bool(not archived[target]),
                     value_surprisal=[round(float(surprisal[i]), 2) for i in n["value"]],
                     needle_surprisal_mean=round(float(np.nanmean(surprisal[n["needle"]])), 3))
        if not entry["in_recent"]:
            entry["ranks"] = {name: needle_rank(scores[name], starts, stops, target, archived) for name in SCORES}
        per.append(entry)
    main = next((e for e in per if e["asked"]), per[0])
    record = dict(tokens=len(ids), spans=len(starts), document_surprisal_median=round(float(np.nanmedian(surprisal)), 3),
                  **{k: v for k, v in main.items() if k not in ("order", "target", "value", "asked")})
    if len(per) > 1:
        record["needles"] = [{k: v for k, v in e.items() if k != "target"} for e in per]
    if not main["in_recent"]:
        order = [i for i in np.argsort(-scores["max"]) if archived[i] and i != main["target"]][:competitors]
        record["top_competitors"] = [dict(score=round(float(scores["max"][i]), 2), position=int(starts[i]),
                                          text=decode(ids[starts[i]:stops[i]])[:120]) for i in order]
    return record


def summarize(task, records, budgets=BUDGETS) -> str:
    """One block of lines per task: how many needles each score would keep at each pool budget."""
    ranked = [r for r in records if "ranks" in r]
    lines = [f"{task}: samples={len(records)} needle in the recent window={len(records) - len(ranked)}"]
    real = [share for r in records for share in r.get("exact_layers", [])]
    if real:  # the real cache after the prefill, every asked value
        lines.append(f"  real cache: asked values exact in every layer {np.mean([s == 1 for s in real]):.2f}, "
                     f"in no layer {np.mean([s == 0 for s in real]):.2f}, mean share of layers {np.mean(real):.2f}")
    if ranked:
        value = np.concatenate([r["value_surprisal"] for r in records])
        lines.append(f"  value-token surprisal: median {np.median(value):.2f} bits; "
                     f"document median {np.median([r['document_surprisal_median'] for r in records]):.2f} bits")
        for name in SCORES:
            needed = [r["ranks"][name]["tokens_needed"] for r in ranked]
            fits = " ".join(f"P{b}:{np.mean([t <= b for t in needed]):.2f}" for b in budgets)
            pct = np.median([r["ranks"][name]["percentile"] for r in ranked])
            lines.append(f"  {name:8s} tokens_needed median={int(np.median(needed)):6d}  percentile median={pct:.4f}  "
                         f"fraction that fits {fits}")
    many = [r["needles"] for r in records if "needles" in r]
    for k in range(max((len(n) for n in many), default=0)):  # multi-needle tasks: by order in the prompt
        at = [n[k] for n in many if len(n) > k]
        ranked = [e for e in at if "ranks" in e]
        fits = " ".join(f"{name} {np.mean([e['ranks'][name]['tokens_needed'] <= 1024 for e in ranked]):.2f}"
                        for name in ("mean", "top4", "max", "sum")) if ranked else "-"
        lines.append(f"  needle {k + 1}: n={len(at)} sentence {np.median([e['needle_surprisal_mean'] for e in at]):.2f} "
                     f"bits, value {np.median(np.concatenate([e['value_surprisal'] for e in at])):.2f} bits; "
                     f"fits P1024 {fits}")
    return "\n".join(lines)


def summary_path(out) -> Path:
    """Where a run's readable summary goes: beside its output, ``<stem>.summary.txt``."""
    out = Path(out).expanduser()
    return out.with_name(out.stem + ".summary.txt")


def write_summary(out, text: str) -> None:
    path = summary_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    print(text, flush=True)
    print(f"summary written to {path}", flush=True)


def report(jsonl) -> str:
    """The per-task summary of a finished run, from its .jsonl (no model)."""
    by_task: dict[str, list] = {}
    for line in open(jsonl):
        if line.strip():
            record = json.loads(line)
            by_task.setdefault(record["task"], []).append(record)
    return "\n".join(summarize(task, records) for task, records in by_task.items())


class SurprisalStore:
    """Token ids and surprisal of every prompt or block, saved with the cache settings a replay needs.

    ``add`` takes one sequence and its fields (scalars or strings); ``save`` writes one .npz with the
    concatenated ``ids`` / ``surprisal``, ``offsets`` (sequence i is ``offsets[i]:offsets[i + 1]``), one
    array per field, and ``meta`` (JSON: recent window, flush granularity, span cap, exact pool,
    span-boundary token ids, config). ``load`` reads it back as (meta, list of per-sequence dicts).
    """

    def __init__(self, path, **meta) -> None:
        self.path, self.meta, self.rows = path, meta, []

    def add(self, ids, surprisal, **fields) -> None:
        self.rows.append((np.asarray(ids, dtype=np.int32), np.asarray(surprisal, dtype=np.float32), fields))

    def save(self) -> None:
        if self.path is None or not self.rows:
            return
        Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        lengths = [len(ids) for ids, _, _ in self.rows]
        fields = {name: np.asarray([f[name] for _, _, f in self.rows]) for name in self.rows[0][2]}
        np.savez_compressed(self.path, ids=np.concatenate([r[0] for r in self.rows]),
                            surprisal=np.concatenate([r[1] for r in self.rows]),
                            offsets=np.concatenate(([0], np.cumsum(lengths))), meta=json.dumps(self.meta), **fields)

    @staticmethod
    def load(path):
        data = np.load(path, allow_pickle=False)
        meta, offsets = json.loads(str(data["meta"])), data["offsets"]
        names = [k for k in data.files if k not in ("ids", "surprisal", "offsets", "meta")]
        rows = []
        for i in range(len(offsets) - 1):
            a, b = int(offsets[i]), int(offsets[i + 1])
            row = {name: data[name][i].item() for name in names}
            row.update(ids=data["ids"][a:b].astype(np.int64), surprisal=data["surprisal"][a:b].astype(np.float64))
            rows.append(row)
        return meta, rows


def cache_settings(lm, config: str) -> dict:
    """The LogKV settings an offline replay of the exact pool needs (``SurprisalStore`` meta)."""
    return dict(config=config, dense=bool(lm.log_kv_dense_mode), recent=int(lm.log_kv_recent_size),
                flush=int(lm.log_kv_semantic_flush_granularity), max_span=int(lm.log_kv_alpha_span_max_tokens),
                pool=int(lm.log_kv_alpha_exact_tokens or 0),
                boundary_ids=sorted(int(i) for i in lm.tokenizer.alpha_span_boundary_ids))


def niah_samples(task, hf_tokenizer, length, count):
    """lm-eval's samples for ``task`` (RULER generator; the niah_cue templates for the variants)."""
    sys.path.insert(0, str(ROOT / "eval_tasks" / "niah_cue"))
    from lm_eval.tasks.ruler.prepare_niah import generate_samples, get_haystack
    from niah_cue_utils import TEMPLATES
    variant = next((v for v in VARIANTS if task.endswith("_" + v)), "ruler")
    base = task[:-len(variant) - 1] if variant != "ruler" else task
    if base not in BASES:
        raise SystemExit(f"unknown task {task}: use {', '.join(BASES)} with an optional _qend/_preamble/_paraphrase")
    settings = BASES[base]
    return generate_samples(get_haystack(type_haystack=settings["type_haystack"]), max_seq_length=length,
                            template=TEMPLATES[variant], type_needle_k="words", num_samples=count,
                            TOKENIZER=hf_tokenizer, **settings)


def sample_prompt(sample):
    prefix = sample.get("gen_prefix") or ""
    return sample["input"] + (" " + prefix if prefix else "")


def prompt_ids(sample, tokenizer, hf_tokenizer):
    """The eval tokenizer's ids of lm-eval's plain-text context and HF character offsets for them."""
    prompt = sample_prompt(sample)
    ids = tokenizer.encode(prompt).tolist()
    if len(ids) != sample.get("expected_prompt_tokens", len(ids)):
        raise ValueError(f"token count changed for Multikey sample {sample['index']}")
    encoded = hf_tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    shift = len(ids) - len(encoded["input_ids"])
    if shift < 0 or ids[shift:] != list(encoded["input_ids"]):
        raise RuntimeError("the eval tokenizer and the HF tokenizer disagree on this prompt")
    return prompt, ids, [(0, 0)] * shift + [tuple(o) for o in encoded["offset_mapping"]]


class FirstMergeTrace:
    """Observe the committed cuts and tier steps without substituting them."""

    def __init__(self, positions, prompt_length, *, compare_gain=False):
        self.positions = set(positions)
        self.prompt_length = prompt_length
        self.layers = {}
        self.events = {}
        self.candidates = {}
        self.gains = {} if compare_gain else None
        self.tier_merges = {}
        self.append = None

    def install(self, model, stack):
        from litgpt import log_kv_shared as shared
        from litgpt.log_kv_cache import LogStructuredKVCache, _triton_updates

        stack.enter_context(patch.object(LogStructuredKVCache, "_semantic_append_entries_batched",
                                        self.wrap_append(LogStructuredKVCache._semantic_append_entries_batched)))
        stack.enter_context(patch.object(shared, "merge_blocks", self.wrap_beta(shared.merge_blocks, fused=False)))
        stack.enter_context(patch.object(shared, "_tier", self.wrap_cpu_tier(shared._tier)))
        if (fused := _triton_updates()) is not None:
            stack.enter_context(patch.object(fused, "shared_beta", self.wrap_beta(fused.shared_beta, fused=True)))
            stack.enter_context(patch.object(fused, "shared_tier_batch", self.wrap_gpu_tier(fused.shared_tier_batch)))
        self.layers = {block.attn.kv_cache: layer for layer, block in enumerate(model.transformer.h)}

    def wrap_append(self, run):
        def append(cache, lanes, counts, block, **kwargs):
            if cache not in self.layers:
                return run(cache, lanes, counts, block, **kwargs)
            # Mirror only the integer schedule in append_shared. Actual K/V and cuts
            # are read at the native merge call, including after Gamma reinsertion.
            active = np.flatnonzero(counts)
            lengths = np.asarray(counts)[active]
            plan = {}
            for level in range(cache.L_alloc - 2):
                filled = np.array([cache._semantic_level_count(*lanes[i], level) for i in active])
                overflow = np.maximum(0, filled + lengths - cache.B)
                active = active[overflow > 0]
                lengths = (overflow[overflow > 0] + 1) // 2
                if not len(active):
                    break
                plan[2 ** (level + 2)] = (level, [lanes[i] for i in active], (lengths * 2).tolist())
            self.append = cache, plan
            try:
                return run(cache, lanes, counts, block, **kwargs)
            finally:
                self.append = None
        return append

    @staticmethod
    def rows(block):
        return torch.stack((block[2].long(), block[8], block[9]), dim=-1).tolist()

    def record(self, cache, group, cluster, level, children, distortion, alternatives=None):
        mass = sum(w for w, _, _ in children)
        singletons = [(i, lo) for i, (w, lo, _) in enumerate(children) if w == 1]
        if mass <= 1 or not singletons:
            return
        layer = self.layers[cache]
        cell = (layer, group)
        if cell not in self.candidates:
            self.candidates[cell] = (np.zeros(self.prompt_length, dtype=np.uint8),
                                     np.zeros(self.prompt_length, dtype=np.float32),
                                     np.full(self.prompt_length, -1, dtype=np.int32))
            if self.gains is not None:
                self.gains[cell] = np.full(self.prompt_length, np.nan)
        sites, scores, partners = self.candidates[cell]
        for i, lo in singletons:
            if not 0 <= lo < self.prompt_length:
                raise RuntimeError(f"first merge position {lo} is outside the prefill")
            if sites[lo]:
                continue
            key_score, value_score = distortion[i][:2]
            if self.gains is not None:
                gain = distortion[i][2]
                if not math.isfinite(gain):
                    raise RuntimeError(f"missing gain at layer {layer}, group {group}, position {lo}")
                self.gains[cell][lo] = gain
            if not math.isfinite(key_score + value_score):
                raise RuntimeError(f"missing distortion for layer {layer}, group {group}, position {lo}")
            sites[lo] = 1 if alternatives is not None else 2
            scores[lo] = key_score + value_score
            if len(singletons) == 2 and mass == 2:
                partners[lo] = next(pos for _, pos in singletons if pos != lo)
            if lo in self.positions:
                event = dict(cluster=cluster, level=level, parent_w=mass, children=children,
                             committed_tokens=cache.token_count, legal_beta_cuts=None,
                             site=MERGE_SITES[sites[lo] - 1], k_distortion=key_score, v_distortion=value_score,
                             score=float(scores[lo]), pair_partner=int(partners[lo]) if partners[lo] >= 0 else None)
                if alternatives is not None:
                    chosen, legal = alternatives
                    event.update(chosen_beta_cut=chosen, legal_beta_cuts=legal[lo])
                if self.gains is not None:
                    event["gi"] = gain
                self.events[layer, group, lo] = event

    def observe_beta(self, cache, level, lanes, lengths, rows, cuts, scores, mass_limit):
        cursor = cut_index = 0
        for (_, group, cluster), length in zip(lanes, lengths):
            for start in range(cursor, cursor + length, 4):
                entries = rows[start:min(start + 4, cursor + length)]
                chosen = cuts[cut_index]
                distortion = scores[cut_index]
                cut_index += 1
                if len(entries) == 2:
                    self.record(cache, group, cluster, level, entries, distortion,
                                (chosen, {row[1]: [] for row in entries}))
                    continue
                weights = [row[0] for row in entries]
                legal = {row[1]: [] for row in entries if row[0] == 1 and row[1] in self.positions}
                for split in (1, 2, 3):
                    left, right = sum(weights[:split]), sum(weights[split:])
                    if max(left, right) <= mass_limit:
                        for i, row in enumerate(entries):
                            if row[1] in legal and (left if i < split else right) == 1:
                                legal[row[1]].append(split)
                self.record(cache, group, cluster, level, entries[:chosen], distortion[:chosen], (chosen, legal))
                self.record(cache, group, cluster, level, entries[chosen:], distortion[chosen:], (chosen, legal))
            cursor += length
        if cursor != len(rows) or cut_index != len(cuts):
            raise RuntimeError("diagnostic lane layout disagrees with v2 Beta cuts")

    def wrap_beta(self, run, *, fused):
        def merge(*args, **kwargs):
            out, cuts = run(*args, **kwargs)
            if self.append is not None:
                from litgpt.beta_log_kv import make_layout

                block = args[0]
                cache, plan = self.append
                limit = kwargs["mass_limit"] if "mass_limit" in kwargs else args[2 if fused else 3]
                level, lanes, lengths = plan[limit]
                if fused:
                    actual_lengths = kwargs.get("lengths", args[4] if len(args) > 4 else None)
                else:
                    actual_lengths = args[1]
                if actual_lengths is not None and lengths != list(actual_lengths):
                    raise RuntimeError("diagnostic carry lengths disagree with v2")
                layout = kwargs.get("layout")
                if layout is None:
                    layout = make_layout(actual_lengths if actual_lengths is not None else [len(block[0])],
                                         block[0].device)
                if not torch.equal(layout.cpu(), make_layout(lengths, "cpu")):
                    raise RuntimeError("diagnostic groups disagree with the native Beta layout")
                from litgpt.log_kv_copy_pool import beta_copy_scores

                _, _, _, scores = beta_copy_scores(block, out, layout, cuts)
                if self.gains is not None:
                    from unused.niah_copy_gain import beta_copy_gains

                    gains = beta_copy_gains(block, out, layout)
                    scores = torch.cat((scores, gains.unsqueeze(-1)), dim=-1)
                self.observe_beta(cache, level, lanes, lengths, self.rows(block), cuts.tolist(), scores.tolist(), limit)
            return out, cuts
        return merge

    @staticmethod
    def tier_state(cache):
        return torch.stack((cache.level_w[:, :, :, -1].long(), cache.level_p_lo[:, :, :, -1],
                            cache.level_p_hi[:, :, :, -1], cache.tier_cluster.reshape_as(cache.level_w[:, :, :, -1])),
                           dim=-1).flatten(2, 3).tolist()

    def observe_tier(self, cache, state, lanes, lengths, rows, steps, distortion):
        cursor = 0
        for (batch, group, cluster), count in zip(lanes, lengths):
            slots = state[batch][group]
            for i in range(cursor, cursor + count):
                left, slot = steps[i]
                if left >= 0:
                    a, b = slots[left], slots[slot]
                    if a[3] != b[3]:
                        raise RuntimeError("shared tier merged entries from different clusters")
                    self.record_tier(cache, group, a[3], [a[:3], b[:3]], distortion[i])
                    live = [child for child in (a, b) if child[0] > 0] or [b]
                    slots[left] = [a[0] + b[0], min(child[1] for child in live),
                                   max(child[2] for child in live), a[3]]
                slots[slot] = [*rows[i], cluster]
            cursor += count

    def record_tier(self, cache, group, cluster, children, distortion):
        cell = (self.layers[cache], group)
        self.tier_merges[cell] = self.tier_merges.get(cell, 0) + 1
        if self.gains is not None and any(row[0] == 1 for row in children) and sum(row[0] for row in children) > 1:
            from unused.niah_copy_gain import tier_copy_gains

            key_mse = distortion[0][2]
            distortion = [r[:2] for r in distortion]
            gains = tier_copy_gains(children, distortion, key_mse)
            distortion = [[*r, gain] for r, gain in zip(distortion, gains)]
        self.record(cache, group, cluster, cache.L_alloc - 1, children, distortion)

    def wrap_gpu_tier(self, run):
        def tier(cache, jobs):
            if cache not in self.layers:
                return run(cache, jobs)
            state = self.tier_state(cache)
            scores = run(cache, jobs, trace_distortion=True, trace_gain=self.gains is not None)
            for (lanes, lengths, block, steps, _), distortion in zip(jobs, scores):
                self.observe_tier(cache, state, lanes, lengths, self.rows(block), steps.tolist(), distortion.tolist())
        return tier

    def wrap_cpu_tier(self, run):
        def tier(cache, lane, rows, plans, replay):
            if cache not in self.layers:
                return run(cache, lane, rows, plans, replay)

            def observe(cluster, pair):
                children = self.rows(pair)
                from litgpt.log_kv_copy_pool import tier_distortion

                scores = tier_distortion(pair).tolist() if any(w == 1 for w, _, _ in children) else None
                if self.gains is not None and scores is not None:
                    scores[0].append((pair[0][0].float() - pair[0][1].float()).square().mean().item())
                self.record_tier(cache, lane[1], cluster, children, scores)

            return run(cache, lane, rows, plans, replay, observe_merge=observe)
        return tier

    def snapshot(self, model):
        records = []
        for layer, block in enumerate(model.transformer.h):
            cache = block.attn.kv_cache
            recent = set(cache._recent_pos_host[0][:cache.recent_count])
            pending = block.attn._log_kv_pending
            if pending is not None:
                recent.update(pending[3].reshape(-1).tolist())
            singleton = (cache.level_w[0] == 1).nonzero()
            positions = cache.level_p_lo[0][tuple(singleton.T)].tolist()
            tags = cache.tier_cluster[0].tolist()
            exact = {}
            for (group, cluster, level, slot), pos in zip(singleton.tolist(), positions):
                if pos in self.positions:
                    if level == cache.L_alloc - 1:
                        cluster = tags[group][cluster * cache.B + slot]
                    exact[group, pos] = dict(cluster=cluster, level=level)
            pool_positions = getattr(cache, "_alpha_positions", None)
            for group in range(cache.n_groups):
                pool = set(pool_positions[group if cache.group_budgets else 0]) if pool_positions is not None else set()
                for pos in sorted(self.positions):
                    first = self.events.get((layer, group, pos))
                    ladder = exact.get((group, pos))
                    if sum((first is not None, ladder is not None, pos in recent, pos in pool)) != 1:
                        raise RuntimeError(f"inconsistent token provenance at layer {layer}, group {group}, position {pos}")
                    location = "merged" if first is not None else "ladder" if ladder else "recent" if pos in recent else "alpha"
                    records.append(dict(layer=layer, group=group, position=pos, location=location,
                                        singleton_ladder=ladder, first_merge=first))
        return records


def count_by_site(sites, positions):
    counts = np.bincount(sites[positions], minlength=3)
    return {site: int(counts[i]) for i, site in enumerate(MERGE_SITES, 1)}


def simulate_copy_pools(tracer, trace, needles, seed=COPY_SEED):
    """Rank all first losses at prefill end. Fixed priorities make this the streaming top-P result."""
    from litgpt.log_kv_copy_pool import copy_token_priority

    value_positions = np.array(sorted({pos for needle in needles for pos in needle["value"]}), dtype=np.int32)
    key_positions = np.array(sorted({pos for needle in needles for pos in needle["key"]}), dtype=np.int32)
    value_occurrences = [set(needle["value"]) for needle in needles]
    cells = sorted({(row["layer"], row["group"]) for row in trace})
    reports = []
    for row in trace:
        event = row["first_merge"]
        if event is not None and event["pair_partner"] is not None:
            pos, partner = row["position"], event["pair_partner"]
            event.update(pair_distance=abs(pos - partner),
                         pair_same_value=any(pos in value and partner in value for value in value_occurrences))
    for layer, group in cells:
        cell = (layer, group)
        if cell in tracer.candidates:
            sites, scores, partners = tracer.candidates[cell]
        else:
            sites = np.zeros(tracer.prompt_length, dtype=np.uint8)
            scores = partners = None
        candidates = np.flatnonzero(sites)
        lost_values = value_positions[sites[value_positions] > 0]
        lost_keys = key_positions[sites[key_positions] > 0]
        shuffled = candidates[np.argsort(-copy_token_priority(candidates, seed), kind="stable")]
        ranked = shuffled[np.argsort(-scores[shuffled], kind="stable")] if len(shuffled) else shuffled
        if tracer.gains is not None:
            gain_ranked = (shuffled[np.argsort(-tracer.gains[cell][shuffled], kind="stable")]
                           if len(shuffled) else shuffled)
            old, new = (set(lost_values[np.isin(lost_values, order[:GAIN_BUDGET])].tolist())
                        for order in (ranked, gain_ranked))
            merged = set(lost_values.tolist())
            reports.append(dict(layer=layer, group=group, candidates=len(candidates),
                                candidates_by_site=count_by_site(sites, candidates),
                                merged_value_positions=sorted(merged), per_token_kept=sorted(old),
                                gi_kept=sorted(new), gi_only=sorted(new - old), per_token_only=sorted(old - new),
                                per_token_whole_values=[(value & merged) <= old for value in value_occurrences],
                                gi_whole_values=[(value & merged) <= new for value in value_occurrences]))
            continue
        if len(candidates):
            left = candidates[partners[candidates] > candidates]
            right = partners[left].astype(np.int64)
            coin_seed = seed ^ 0x9e3779b9
            excluded = np.where(copy_token_priority(left, coin_seed) > copy_token_priority(right, coin_seed), right, left)
            pair_ranked = ranked[~np.isin(ranked, excluded)]
            orders = dict(per_token=ranked, one_per_pair=pair_ranked, random=shuffled)
        else:
            orders = dict.fromkeys(("per_token", "one_per_pair", "random"), candidates)
        results = []
        for budget in COPY_BUDGETS:
            # Every singleton whose first loss is observed is eligible in the random arm.
            random_coverage = min(1.0, budget / len(candidates)) if len(lost_values) else None
            for policy, order in orders.items():
                selected = order[:budget]
                kept_values = lost_values[np.isin(lost_values, selected)]
                kept_keys = lost_keys[np.isin(lost_keys, selected)]
                coverage = len(kept_values) / len(lost_values) if len(lost_values) else None
                cutoff = float(scores[selected[-1]]) if policy != "random" and len(selected) == budget else None
                tied = order[scores[order] == cutoff] if cutoff is not None else candidates[:0]
                readable = set(selected.tolist())
                whole_values = [all(not sites[pos] or pos in readable for pos in needle["value"]) for needle in needles]
                results.append(dict(budget=budget, policy=policy, occupied=len(selected), cutoff_score=cutoff,
                                    tied_value_tokens=int(np.isin(lost_values, tied).sum()),
                                    kept_tied_value_tokens=int(np.isin(kept_values, tied).sum()),
                                    tied_key_tokens=int(np.isin(lost_keys, tied).sum()),
                                    kept_tied_key_tokens=int(np.isin(kept_keys, tied).sum()),
                                    kept_value_positions=kept_values.tolist(), kept_key_positions=kept_keys.tolist(),
                                    kept_values_by_site=count_by_site(sites, kept_values),
                                    merged_value_coverage=coverage, expected_random_coverage=random_coverage,
                                    lift_over_random=coverage / random_coverage if random_coverage else None,
                                    whole_values=whole_values))
        reports.append(dict(layer=layer, group=group, shared_tier_merges=tracer.tier_merges.get(cell, 0),
                            candidates=len(candidates), candidates_by_site=count_by_site(sites, candidates),
                            merged_value_positions=lost_values.tolist(), merged_key_positions=lost_keys.tolist(),
                            merged_values_by_site=count_by_site(sites, lost_values), pools=results))
    return reports


def matched_capacity(dense, logkv):
    """An upper bound for exact H2O K/V using the dense dtype and GQA layout."""
    per_token, remainder = divmod(dense["persistent_cache_bytes"], dense["positions"])
    if remainder or not per_token:
        raise RuntimeError("dense cache is not a uniform per-token K/V buffer")
    raw_capacity = logkv["persistent_cache_bytes"] // per_token
    total = min(dense["positions"], raw_capacity)
    return dict(dense_kv_bytes_per_token=per_token, h2o_exact_tokens_upper_bound=total,
                h2o_exact_tokens_before_context_cap=raw_capacity,
                h2o_exact_tokens_outside_recent=max(0, total - logkv["recent"]),
                excludes_h2o_score_and_index_metadata=True, dense=dense, logkv=logkv)


def replay_missed_prompt(lm, request, length, needles, expected_output, seed=COPY_SEED, *, compare_gain=False):
    positions = {pos for needle in needles for field in ("key", "value") for pos in needle[field]}
    tracer = FirstMergeTrace(positions, length, compare_gain=compare_gain)
    seen, trace = 0, None
    with ExitStack() as stack:
        tracer.install(lm.model, stack)

        def end_prefill(model, inputs, kwargs, _):
            nonlocal seen, trace
            seen += (inputs[0] if inputs else kwargs["idx"]).size(-1)
            if seen == length:
                trace = tracer.snapshot(model)
                tracer.layers.clear()

        hook = lm.model.register_forward_hook(end_prefill, with_kwargs=True)
        stack.callback(hook.remove)
        replay_output, = lm.generate_until([request])
    if trace is None:
        raise RuntimeError("diagnostic did not observe completion of prefill")
    if replay_output != expected_output:
        raise RuntimeError("merge tracing changed the generated output")
    return trace, simulate_copy_pools(tracer, trace, needles, seed)


def first_merge_budget(lm, args):
    if (lm.log_kv_dense_mode or lm.swa_window_size is not None or not lm.log_kv_shared_tier
            or getattr(lm, "log_kv_copy_pool_tokens", 0)):
        raise ValueError("--trace-first-merge requires a v2 shared-tier LogKV configuration with copy admission disabled")
    oracle = getattr(args, "oracle_evidence", False)
    if oracle:
        if lm._prefill_chunk() != 0:
            raise ValueError("evidence oracle requires layer-major prefill")
        lm.log_kv_copy_pool_tokens = GAIN_BUDGET
        lm.log_kv_copy_pool_policy = "per_token"
        lm.log_kv_copy_pool_seed = args.copy_seed
    lm._set_eval_cache()
    first = lm.model.transformer.h[0].attn.kv_cache
    quotas = first.group_budgets or [first.alpha_exact_tokens] * first.n_groups
    logkv = dict(lm.cache_budget, group_budgets=quotas, recent=first.recent_size,
                 gamma_surprisal=lm.log_kv_gamma_surprisal, L_alloc=first.L_alloc,
                 B_prime=first.B_prime, max_seq_length=first.max_seq_length)
    del first
    compare_gain = getattr(args, "compare_copy_gain", False)
    if compare_gain and lm._prefill_chunk() != 0:
        raise ValueError("copy-gain comparison requires layer-major prefill")
    set_trace_cache_mode(lm, dense=True)
    dense = dict(lm.cache_budget, positions=lm.model.max_seq_length)
    return dict(kind="budget", config=args.config, checkpoint=str(lm.checkpoint_dir),
                copy_budgets=(GAIN_BUDGET,) if compare_gain or oracle else COPY_BUDGETS,
                copy_seed=args.copy_seed, **matched_capacity(dense, logkv))


def set_trace_cache_mode(lm, *, dense, pool_tokens=0):
    lm.model.clear_kv_cache()
    lm._eval_cache_ready = False
    lm.log_kv_dense_mode = dense
    lm.log_kv_copy_pool_tokens = pool_tokens
    lm.cache_budget.clear()
    lm._set_eval_cache()


def trace_stats(tasks):
    return {task: dict(screened=0, dense_correct=0, logkv_tested=0, traced_failures=0) for task in tasks}


def missing_answers(task, answers, output):
    if task == "babilong_qa2_32k":
        from eval_tasks.babilong_long.babilong_long_utils import process_results

        return [answer for answer in answers if not process_results({"target": answer}, [output])["acc"]]
    return [answer for answer in answers if answer.lower() not in output.lower()]


def screen_first_merges(lm, hf_tokenizer, args, sample_sets, stats):
    oracle = getattr(args, "oracle_evidence", False)
    eligible = []
    for task, samples in sample_sets.items():
        for ordinal, sample in samples:
            prompt, ids, offsets = prompt_ids(sample, lm.tokenizer, hf_tokenizer)
            generation = sample.get("generation", dict(max_gen_toks=args.max_new, do_sample=False))
            if len(ids) + generation["max_gen_toks"] > lm.model.max_seq_length:
                raise ValueError("diagnostic prompt would be truncated; lower --length")
            request = SimpleNamespace(args=(prompt, generation),
                                      task_name=task, doc_id=sample["index"], prompt_ids=ids)
            answers = sample["outputs"]
            dense_output, = lm.generate_until([request])
            stats[task]["screened"] += 1
            if not missing_answers(task, answers, dense_output):
                stats[task]["dense_correct"] += 1
                if "evidence" in sample:
                    needles = []
                    request.evidence = [dict(fact, positions=[
                        i for i, (start, end) in enumerate(offsets) if start < fact["end"] and end > fact["start"]
                    ]) for fact in sample["evidence"]]
                else:
                    needles, _ = locate(prompt, offsets, answers, asked_only=True)
                    if oracle:
                        request.evidence = []
                        if len(needles) == 1:
                            for field in ("key", "value"):
                                positions = needles[0][field]
                                lo, hi = offsets[positions[0]][0], offsets[positions[-1]][1]
                                request.evidence.append(dict(kind=field, text=prompt[lo:hi],
                                                             start=lo, end=hi, positions=positions))
                eligible.append((ordinal, request, answers, len(ids), needles, dense_output))
    set_trace_cache_mode(lm, dense=False, pool_tokens=GAIN_BUDGET if oracle else 0)
    for ordinal, request, answers, length, needles, dense_output in eligible:
        task_stats = stats[request.task_name]
        if task_stats["traced_failures"] >= args.failures:
            continue
        logkv_output, = lm.generate_until([request])
        task_stats["logkv_tested"] += 1
        missing = missing_answers(request.task_name, answers, logkv_output)
        if missing:
            fingerprint = hashlib.sha256(request.args[0].encode()).hexdigest()
            yield (request.task_name, ordinal), fingerprint, (request, length, needles, dense_output, logkv_output, missing)


def trace_failure(lm, args, case):
    request, length, needles, dense_output, logkv_output, missing = case
    if getattr(args, "oracle_evidence", False):
        return replay_evidence_oracle(lm, request, length, dense_output, logkv_output, missing)
    missing_needles = [needle for needle in needles if needle["text"] in missing]
    if {needle["text"] for needle in missing_needles} != set(missing):
        raise RuntimeError("could not locate all missed values in the prompt")
    trace, cells = replay_missed_prompt(lm, request, length, missing_needles, logkv_output, args.copy_seed,
                                       compare_gain=bool(getattr(args, "compare_copy_gain", None)))
    merges = [row["first_merge"] for row in trace if row["first_merge"] is not None]
    summary = dict(target_copies=len(trace), first_merges=len(merges),
                   beta_first_merges=sum(event["legal_beta_cuts"] is not None for event in merges),
                   legal_singleton_cuts=sum(bool(event["legal_beta_cuts"]) for event in merges),
                   any_value_merged=any(cell["merged_value_positions"] for cell in cells))
    result = dict(kind="failure", task=request.task_name, index=request.doc_id, prompt_tokens=length,
                  dense_output=dense_output, logkv_output=logkv_output, missing=missing,
                  needles=missing_needles, trace_summary=summary, trace=trace, copy_pools=cells)
    prompt = request.args[0]
    result.update(prompt=prompt, prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                  value_tokens={pos: request.prompt_ids[pos] for needle in missing_needles for pos in needle["value"]})
    return result


def replay_evidence_oracle(lm, request, length, dense_output, logkv_output, answers):
    from litgpt import log_kv_copy_pool
    from unused.niah_evidence import boost_copy_candidates

    prompt = request.args[0]
    result = dict(kind="failure", task=request.task_name, index=request.doc_id,
                  prompt=prompt, prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                  prompt_tokens=length, generation_kwargs=request.args[1], answers=answers,
                  evidence=request.evidence, dense_output=dense_output, logkv_output=logkv_output,
                  oracle_output=None, rescued=None)
    if len(request.evidence) != 2 or any(not span["positions"] for span in request.evidence):
        result["evidence_status"] = "unmatched_or_ambiguous"
        return result
    positions = torch.tensor(sorted({i for span in request.evidence for i in span["positions"]}), device=lm._device)
    if positions.numel() > GAIN_BUDGET:
        raise ValueError("evidence positions exceed the per-group copy quota")
    commit = log_kv_copy_pool.commit_candidates

    def prioritize(cache):
        boost_copy_candidates(cache, positions)
        commit(cache)

    with patch.object(log_kv_copy_pool, "commit_candidates", prioritize):
        output, = lm.generate_until([request])
    result.update(oracle_output=output, rescued=not missing_answers(request.task_name, answers, output),
                  evidence_status="matched")
    return result


def write_trace_summary(out, stats, failures, *, compare_gain=False, oracle_evidence=False):
    if oracle_evidence:
        for task, counts in stats.items():
            outcomes = [row["rescued"] for row in failures if row["task"] == task]
            counts.update(oracle_replayed=sum(x is not None for x in outcomes),
                          rescued=sum(x is True for x in outcomes),
                          unmatched_evidence=sum(x is None for x in outcomes))
        result = dict(kind="summary", pool_tokens_per_group=GAIN_BUDGET, tasks=stats)
        write_trace_record(out, result)
        print(json.dumps(result), flush=True)
        return
    if compare_gain:
        cases = []
        for failure in failures:
            cells = failure["copy_pools"]
            counts = {field: sum(len(cell[field]) for cell in cells)
                      for field in ("merged_value_positions", "per_token_kept", "gi_kept", "gi_only", "per_token_only")}
            whole = {policy: sum(all(cell[f"{policy}_whole_values"]) for cell in cells)
                     for policy in ("per_token", "gi")}
            cases.append(dict(task=failure["task"], index=failure["index"],
                              answer_token_copies=counts, cells_with_whole_answer=whole))
        result = dict(kind="summary", budget=GAIN_BUDGET, tasks=stats, cases=cases,
                      insufficient_misses=any(counts["traced_failures"] < 2 for counts in stats.values()))
        write_trace_record(out, result)
        print(json.dumps(result), flush=True)
        return
    qualifying = {}
    for failure in failures:
        for cell in failure["copy_pools"]:
            for pool in cell["pools"]:
                coverage = pool["merged_value_coverage"]
                if (pool["policy"] != "random" and coverage is not None and coverage >= 1 / 3
                        and pool["lift_over_random"] >= 3):
                    key = (pool["policy"], pool["budget"], cell["layer"], cell["group"])
                    qualifying.setdefault(key, []).append(dict(task=failure["task"], index=failure["index"],
                                                              kept=len(pool["kept_value_positions"]),
                                                              merged=len(cell["merged_value_positions"])))
    recurring = [dict(policy=policy, budget=budget, layer=layer, group=group, misses=misses)
                 for (policy, budget, layer, group), misses in sorted(qualifying.items()) if len(misses) >= 2]
    status = "inconclusive" if len(failures) < 2 else "met" if recurring else "not_met"
    result = dict(kind="summary", tasks=stats, independent_misses=len(failures),
                  coverage_bar=status, recurring_cells=recurring)
    write_trace_record(out, result)
    print(json.dumps(result), flush=True)


def write_trace_record(out, record):
    out.write(json.dumps(record) + "\n")
    out.flush()


def span_probe(args):
    return (getattr(args, "multikey_span", False) or getattr(args, "multikey_span_paired", False)
            or getattr(args, "multikey_span_mean", False))


def generation_probe(args):
    return (getattr(args, "generate_copy_gain", False) or getattr(args, "qa2_dense", False)
            or original_multikey_probe(args) or span_probe(args))


def original_multikey_probe(args):
    return getattr(args, "multikey_alpha_sweep", False) or getattr(args, "multikey_recenter", False)


@contextmanager
def use_gain_priorities(lm):
    from litgpt import log_kv_copy_pool

    tracer = FirstMergeTrace((), lm.model.max_seq_length, compare_gain=True)
    commit = log_kv_copy_pool.commit_candidates

    def commit_with_gain(cache):
        layer = tracer.layers[cache]
        for (_, group), chunks in cache._copy_candidates.items():
            positions = torch.cat([chunk[0] for chunk in chunks]).cpu().numpy()
            valid = positions >= 0
            if not valid.any():
                continue
            gains = tracer.gains[layer, group][positions[valid]]
            if not np.isfinite(gains).all():
                raise RuntimeError(f"missing Gi for a copy candidate at layer {layer}, group {group}")
            scores = np.zeros(len(positions), dtype=np.float32)
            scores[valid] = gains
            priorities = torch.as_tensor(scores, device=chunks[0][2].device)
            for chunk, values in zip(chunks, priorities.split([chunk[0].numel() for chunk in chunks])):
                chunk[2].copy_(values)
        commit(cache)

    # shortcut: reuse the synchronized merge observer for correctness, measure throughput after a fused implementation.
    with ExitStack() as stack:
        tracer.install(lm.model, stack)
        stack.enter_context(patch.object(log_kv_copy_pool, "commit_candidates", commit_with_gain))
        yield


def multikey_evidence(prompt, ids, offsets, sample):
    answers = sample["outputs"]
    try:
        needles, _ = locate(prompt, offsets, answers, asked_only=True)
        if len(needles) != 1 or any(not needles[0][role] for role in ("key", "value")):
            raise RuntimeError("expected one unambiguous asked Multikey binding")
    except RuntimeError as exc:
        raise RuntimeError(f"Multikey sample {sample['index']} with gold {answers!r}: {exc}") from exc
    evidence = {}
    for role in ("key", "value"):
        positions = needles[0][role]
        evidence[role] = dict(positions=positions, token_ids=[ids[pos] for pos in positions],
                              text=prompt[offsets[positions[0]][0]:offsets[positions[-1]][1]])
    return evidence


def generate_probe_samples(lm, args, samples, hf_tokenizer=None):
    retention = getattr(args, "multikey_retention", False)
    span_paired = getattr(args, "multikey_span_paired", False)
    span_mean = getattr(args, "multikey_span_mean", False)
    span_mode = span_probe(args)
    alpha_sweep = getattr(args, "multikey_alpha_sweep", False)
    recenter = getattr(args, "multikey_recenter", False)
    pool_replay = getattr(args, "copy_pool_replay", None)
    save_pool_trace = getattr(args, "save_pool_trace", False)
    observe_pool = pool_replay or save_pool_trace
    span_policy = "span_mean" if span_mean else "span"
    if retention:
        from unused.niah_retention import record_retention
    if span_paired:
        from unused.niah_retention import observe_prefill, snapshot_evidence
    if span_mode:
        from unused.niah_span import SPAN_WIDTH, generate_with_spans

    if not args.qa2_dense:
        if not lm.log_kv_shared_tier or lm.swa_window_size is not None:
            raise ValueError("copy-pool generation requires shared-tier LogKV")
        lm.eval_prefill_chunk = 0
        lm.log_kv_copy_pool_policy = "per_token"
        lm.log_kv_copy_pool_seed = args.copy_seed
    set_trace_cache_mode(lm, dense=args.qa2_dense, pool_tokens=0 if args.qa2_dense else GAIN_BUDGET)
    budget = dict(kind="budget", checkpoint=str(lm.checkpoint_dir),
                  prefill_chunk=lm._prefill_chunk(), **lm.cache_budget)
    if alpha_sweep or recenter:
        caches = [block.attn.kv_cache for block in lm.model.transformer.h]
        if budget["prefill_chunk"] != 0 or any(
            cache.K_max != 12 or not cache.real_int8 or cache.copy_pool_tokens != GAIN_BUDGET for cache in caches
        ):
            raise RuntimeError("paired copy diagnostic requires layer-wise prefill and K12 direct_int8 with P=1024")
        budget.update(copy_alphas=[1.0] if recenter else list(COPY_ALPHA_SWEEP.values()), length=args.length,
                      reference_jsonl=str(multikey_result_path(args, "paired")))
        if recenter:
            from unused.niah_recenter import recenter_probe

            budget.update(pack_backend="torch", fused_decode=False, reuse_decode_prefix=False)
        if observe_pool:
            from unused.niah_pool_replay import pool_replay_probe, trace_directory

            if any(cache.copy_pool_logit_bias != 0.0 for cache in caches):
                raise RuntimeError("pool replay requires alpha=1")
    if span_mode:
        if budget["prefill_chunk"] != 0 or budget["copy_pool_tokens_per_group"] != GAIN_BUDGET:
            raise RuntimeError("span requires layer-wise prefill and the fixed 1024-slot quota")
        budget["span_width"] = SPAN_WIDTH
        if span_paired:
            budget.pop("copy_pool_policy", None)
            budget["copy_pool_policies"] = ["per_token", "span"]
        else:
            budget["copy_pool_policy"] = span_policy
    rows = []
    for task, shard in samples.items():
        for ordinal, sample in shard:
            prompt = sample_prompt(sample)
            generation = sample.get("generation", dict(max_gen_toks=args.max_new, do_sample=False))
            answers = sample["outputs"]
            request = SimpleNamespace(args=(prompt, generation), task_name=task, doc_id=sample["index"])
            row = dict(kind="sample", task=task, index=sample["index"], ordinal=ordinal, target=answers,
                       prompt_hash=hashlib.sha256(prompt.encode()).hexdigest())
            if retention or span_mode or observe_pool:
                _, ids, offsets = prompt_ids(sample, lm.tokenizer, hf_tokenizer)
                row["evidence"] = multikey_evidence(prompt, ids, offsets, sample)
            if span_paired or span_mean:
                if row["prompt_hash"] != sample["prompt_hash"]:
                    raise RuntimeError(f"Multikey sample {sample['index']} changed after prompt selection")
                if len(ids) + generation.get("max_gen_toks", args.max_new) > lm.model.max_seq_length:
                    raise RuntimeError(f"Multikey sample {sample['index']} would be truncated")
            elif retention or span_mode:
                previous = sample["paired_record"]
                if row["prompt_hash"] != previous["prompt_hash"]:
                    raise RuntimeError(f"Multikey sample {sample['index']} changed before replay")
                row.update(replay_reason=sample["replay_reason"], oracle_output=sample["oracle_output"])
            policies = ("gi", "per_token") if ordinal % 2 else ("per_token", "gi")
            if args.qa2_dense:
                policies = ("dense",)
            elif alpha_sweep:
                policies = tuple(COPY_ALPHA_SWEEP)
            elif pool_replay == "smoke":
                policies = ("per_token",)
            elif recenter:
                policies = ("recenter", "per_token") if ordinal % 2 else ("per_token", "recenter")
            elif span_paired:
                policies = ("span", "per_token") if ordinal % 2 else ("per_token", "span")
            elif span_mean:
                policies = (span_policy,)
                row.update(sample["reference_policies"])
            elif span_mode:
                policies = ("span",)
                row.update(per_token=previous["per_token"], gi=previous["gi"])
                if len(ids) != previous["prompt_tokens"]:
                    raise RuntimeError(f"Multikey sample {sample['index']} token count changed")
            for policy in policies:
                with ExitStack() as stack:
                    if alpha_sweep:
                        bias = math.log(COPY_ALPHA_SWEEP[policy])
                        for cache in caches:
                            stack.enter_context(patch.object(cache, "copy_pool_logit_bias", bias))
                    if recenter:
                        recenter_stats = stack.enter_context(recenter_probe(
                            lm.model, caches, sample["expected_prompt_tokens"], enabled=policy == "recenter"))
                    if observe_pool and policy == "per_token":
                        trace_path = None
                        if save_pool_trace:
                            trace_path = trace_directory(args.out) / f"{row['prompt_hash']}.npz"
                            row["pool_trace"] = str(trace_path.relative_to(Path(args.out).parent))
                        replay_report = stack.enter_context(pool_replay_probe(
                            lm.model, ids, row["evidence"], row["prompt_hash"],
                            trace_path=trace_path, run_replay=bool(pool_replay)))
                        if pool_replay:
                            row["pool_replay"] = replay_report
                    if policy == "gi":
                        stack.enter_context(use_gain_priorities(lm))
                    if retention:
                        cells = stack.enter_context(record_retention(lm.model, len(ids), row["evidence"]))
                    if span_paired and policy == "per_token":
                        cells = []
                        stack.enter_context(observe_prefill(
                            lm.model, len(ids), lambda: cells.extend(snapshot_evidence(lm.model, row["evidence"]))))
                    if policy == span_policy:
                        output, prefill = generate_with_spans(lm, request, len(ids), row["evidence"],
                                                              mean_distortion=span_mean)
                    else:
                        output, = lm.generate_until([request])
                metrics = lm.gen_metrics.pop()
                if metrics["truncated_prompt_tokens"]:
                    raise RuntimeError(f"{task} sample {sample['index']} was truncated")
                if (alpha_sweep or recenter) and metrics["prompt_len"] != sample["expected_prompt_tokens"]:
                    raise RuntimeError(f"{task} sample {sample['index']} token count changed")
                row[policy] = dict(output=output, correct=not missing_answers(task, answers, output),
                                   prefill_time_s=metrics["prefill_time_s"],
                                   generated_tokens=metrics["generated_tokens"])
                if recenter:
                    row[policy]["decode_time_s"] = metrics["decode_time_s"]
                    row[policy]["peak_memory_allocated_bytes"] = metrics.get("peak_memory_allocated_bytes")
                    if policy == "recenter":
                        row[policy]["cache_events"] = dict(recenter_stats)
                if retention:
                    row[policy].update(retention=cells, previous_output=previous[policy]["output"],
                                       matches_previous=output == previous[policy]["output"])
                if span_paired and policy == "per_token":
                    row[policy]["prefill"] = dict(cells=cells)
                if policy == span_policy:
                    row[policy]["prefill"] = prefill
                    if "baseline_cells" in sample:
                        row["prefill_delta"] = compare_prefill_evidence(sample["baseline_cells"], prefill["cells"])
                row["prompt_tokens"] = metrics["prompt_len"]
            if span_paired:
                row["prefill_delta"] = compare_prefill_evidence(row["per_token"]["prefill"]["cells"],
                                                               row["span"]["prefill"]["cells"])
            if args.qa2_dense:
                row.update(prompt_tail=prompt[-450:], max_gen_toks=generation["max_gen_toks"],
                           evidence=[span["text"] for span in sample["evidence"]])
            rows.append(row)
    return budget, rows


def paired_generation_changes(rows, baseline, policy):
    rescued = [row["index"] for row in rows if not row[baseline]["correct"] and row[policy]["correct"]]
    lost = [row["index"] for row in rows if row[baseline]["correct"] and not row[policy]["correct"]]
    return dict(rescued=len(rescued), lost=len(lost), net=len(rescued) - len(lost),
                rescued_indices=rescued, lost_indices=lost)


def summarize_span_mean(rows, args):
    kept, recovered, new_regressions = [], [], []
    original_rescues = original_regressions = 0
    for row in rows:
        per_token, span, mean = (row[policy]["correct"] for policy in ("per_token", "span", "span_mean"))
        if not per_token and span:
            original_rescues += 1
            if mean:
                kept.append(row["index"])
        elif per_token and not span:
            original_regressions += 1
            if mean:
                recovered.append(row["index"])
        elif per_token and not mean:
            new_regressions.append(row["index"])
    return dict(
        reference_jsonl=str(multikey_result_path(args, "span_paired")),
        span_correct=sum(row["span"]["correct"] for row in rows),
        vs_span=paired_generation_changes(rows, "span", "span_mean"),
        original_rescues_retained=dict(count=len(kept), total=original_rescues, indices=kept),
        original_regressions_recovered=dict(count=len(recovered), total=original_regressions, indices=recovered),
        new_regressions=dict(count=len(new_regressions), indices=new_regressions),
    )


def write_generation_probe(args, reports):
    if not reports:
        raise RuntimeError("diagnostic has no samples to generate")
    budget = reports[0][0]
    if any(other != budget for other, _ in reports):
        raise RuntimeError("generation workers disagree on checkpoint or cache budget")
    rows = sorted((row for _, samples in reports for row in samples), key=lambda row: (row["task"], row["ordinal"]))
    span_mode = span_probe(args)
    span_mean = getattr(args, "multikey_span_mean", False)
    if args.qa2_dense:
        summary = dict(samples=len(rows), dense_correct=sum(row["dense"]["correct"] for row in rows),
                       cases=[{key: row[key] for key in ("index", "target", "prompt_tokens", "max_gen_toks", "dense",
                                                        "prompt_tail", "evidence")} for row in rows])
    elif getattr(args, "multikey_alpha_sweep", False):
        if len(rows) != args.samples or len({row["prompt_hash"] for row in rows}) != args.samples:
            raise RuntimeError("alpha sweep did not return one result per Multikey prompt")
        summary = dict(
            samples=len(rows), pool_tokens_per_group=GAIN_BUDGET, reference_jsonl=budget["reference_jsonl"],
            correct_by_alpha={f"{alpha:g}": sum(row[name]["correct"] for row in rows)
                              for name, alpha in COPY_ALPHA_SWEEP.items()},
            paired=[dict(baseline_alpha=COPY_ALPHA_SWEEP[baseline], alpha=COPY_ALPHA_SWEEP[policy],
                         **paired_generation_changes(rows, baseline, policy))
                    for baseline, policy in (("alpha_1", "alpha_0.5"), ("alpha_1", "alpha_0.25"),
                                             ("alpha_0.5", "alpha_0.25"))],
        )
    elif getattr(args, "multikey_recenter", False):
        from collections import Counter

        pool_replay = getattr(args, "copy_pool_replay", None)
        expected = 1 if pool_replay == "smoke" else args.samples
        if len(rows) != expected or len({row["prompt_hash"] for row in rows}) != expected:
            raise RuntimeError("re-center did not return one result per Multikey prompt")
        summary = dict(samples=len(rows), pool_tokens_per_group=GAIN_BUDGET, alpha=1,
                       reference_jsonl=budget["reference_jsonl"])
        if pool_replay:
            from unused.niah_pool_replay import summarize as summarize_pool_replay

            summary["pool_replay"] = summarize_pool_replay(rows)
        if pool_replay == "smoke":
            summary["prompt_hash"] = rows[0]["prompt_hash"]
        else:
            events = Counter()
            for row in rows:
                events.update(row["recenter"]["cache_events"])
            summary["cache_events"] = {name: events[name] for name in (
                "prefill_reads", "prefill_corrected_rows", "decode_reads", "decode_corrected_rows",
                "migrated_copies", "evicted_copies")}
            summary["correct"] = {name: sum(row[name]["correct"] for row in rows) for name in ("per_token", "recenter")}
            summary.update(paired_generation_changes(rows, "per_token", "recenter"))
    else:
        policy = "span_mean" if span_mean else "span" if span_mode else "gi"
        per_token = sum(row["per_token"]["correct"] for row in rows)
        correct = sum(row[policy]["correct"] for row in rows)
        summary = dict(samples=len(rows), pool_tokens_per_group=GAIN_BUDGET, per_token_correct=per_token,
                       **paired_generation_changes(rows, "per_token", policy),
                       prefill_seconds={name: sum(row[name]["prefill_time_s"] for row in rows)
                                        for name in ("per_token", policy)})
        summary[f"{policy}_correct"] = correct
    if span_mode:
        if len(rows) != args.samples or len({row["prompt_hash"] for row in rows}) != args.samples:
            raise RuntimeError("span generation did not return one result per Multikey prompt")
        summary["span_width"] = budget["span_width"]
        if span_mean:
            summary.update(summarize_span_mean(rows, args))
        elif getattr(args, "multikey_span_paired", False):
            summary.update(sample_seed=SPAN_PAIRED_SAMPLE_SEED, reference_samples=SPAN_REFERENCE_COUNT,
                           reference_jsonl=str(multikey_result_path(args, "paired")), prompt_hash_overlap=0)
        else:
            summary.update(summarize_span_results(rows))
    summary.update(kind="summary", task=args.tasks, persistent_cache_bytes=budget["persistent_cache_bytes"],
                   prefill_chunk=budget["prefill_chunk"])
    if getattr(args, "multikey_retention", False):
        from unused.niah_retention import summarize_retention

        summary["cases"] = [dict(index=row["index"], prompt_hash=row["prompt_hash"], reason=row["replay_reason"],
                                 **{policy: summarize_retention(row, policy) for policy in ("per_token", "gi")})
                            for row in rows]
    with open(args.out, "x") as out:
        write_trace_record(out, budget)
        for row in rows:
            write_trace_record(out, row)
        write_trace_record(out, summary)
    print(json.dumps(summary), flush=True)


def compare_prefill_evidence(previous, current):
    old_cells = {(cell["layer"], cell["group"]): cell for cell in previous}
    if old_cells.keys() != {(cell["layer"], cell["group"]) for cell in current}:
        raise ValueError("span and per_token prefill layer/group layouts differ")
    changes = []
    for cell in current:
        lane = cell["layer"], cell["group"]
        row = dict(layer=lane[0], group=lane[1])
        for role in ("key", "value"):
            old, new = set(old_cells[lane][role]["exact"]), set(cell[role]["exact"])
            if new != old:
                row[role] = dict(gained=sorted(new - old), lost=sorted(old - new))
        if len(row) > 2:
            changes.append(row)
    return changes


def summarize_span_results(rows):
    from collections import Counter

    histograms = {key: Counter() for key in ("formed_by_size", "admitted_by_size", "resident_by_size")}
    cases = []
    for row in rows:
        prefill = row["span"]["prefill"]
        for key, counts in histograms.items():
            counts.update(prefill[key])
        if row["replay_reason"] != "oracle_rescued_gi_wrong":
            continue
        case = {name: row[name] for name in ("index", "prompt_hash", "target", "oracle_output")}
        case.update({name: {key: row[name][key] for key in ("output", "correct")}
                     for name in ("per_token", "gi", "span")})
        for role in ("key", "value"):
            state = [cell[role] for cell in prefill["cells"]]
            case[role] = {
                stage: {kind: sum(len(cell[stage][kind]) for cell in state) for kind in ("anchor", "neighbor")}
                for stage in ("multi_member_formed", "multi_member_admitted", "multi_member_resident")
            }
            if "prefill_delta" in row:
                for side in ("gained", "lost"):
                    case[role][f"exact_{side}"] = sum(len(cell[role][side])
                                                      for cell in row["prefill_delta"] if role in cell)
        cases.append(case)
    if len(cases) != 5:
        raise RuntimeError(f"expected five oracle rescues missed by Gi, got {len(cases)}")
    mechanism = {}
    for key, histogram in histograms.items():
        mechanism[key] = dict(sorted(histogram.items()))
    for stage in ("admitted", "resident"):
        histogram = histograms[f"{stage}_by_size"]
        mechanism[f"multi_member_{stage}_spans"] = sum(n for size, n in histogram.items() if size > 1)
        mechanism[f"multi_member_{stage}_slots"] = sum(size * n for size, n in histogram.items() if size > 1)
    return dict(span_prefill=mechanism, oracle_rescued_gi_wrong=cases,
                oracle_cases_span_correct=sum(case["span"]["correct"] for case in cases))


def multikey_result_path(args, run):
    return Path(args.out).with_name(f"first_merge_32k_multikey_1_{run}.jsonl")


def read_multikey_results(args, run, kind, *, layer_wise=False):
    checkpoint_paths = {Path(args.checkpoint).expanduser().resolve()}
    if alias := getattr(args, "checkpoint_alias", None):
        checkpoint_paths.add(Path(alias).expanduser().resolve())
    path = multikey_result_path(args, run)
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows or rows[-1]["kind"] != "summary" or rows[-1].get("pool_tokens_per_group") != GAIN_BUDGET:
        raise ValueError(f"expected a completed P={GAIN_BUDGET} diagnostic in {path}")
    recorded_checkpoint = rows[0]["checkpoint"]
    if Path(recorded_checkpoint).expanduser().resolve() not in checkpoint_paths:
        raise ValueError(f"checkpoint differs from the diagnostic in {path}: "
                         f"recorded {recorded_checkpoint!r}, using {args.checkpoint!r}. "
                         "For the same checkpoint under another mount, pass the recorded path as --checkpoint-alias.")
    if layer_wise and (rows[-1].get("prefill_chunk") != 0 or rows[0].get("copy_pool_seed") != args.copy_seed):
        raise ValueError(f"expected layer-wise prefill and the same copy seed in {path}")
    if run == "span_paired":
        from unused.niah_span import SPAN_WIDTH

        if (rows[-1].get("sample_seed") != SPAN_PAIRED_SAMPLE_SEED or rows[0].get("span_width") != SPAN_WIDTH
                or rows[0].get("copy_pool_policies") != ["per_token", "span"]):
            raise ValueError(f"expected the original span-paired settings in {path}")
    records = [row for row in rows if row["kind"] == kind]
    keyed = {row["prompt_hash"]: row for row in records}
    if len(keyed) != len(records):
        raise ValueError(f"duplicate prompt_hash in {path}")
    return keyed


def select_multikey_replays(samples, args):
    span_mode = getattr(args, "multikey_span", False)
    oracle = {h: row for h, row in read_multikey_results(args, "oracle", "failure").items() if row["rescued"] is True}
    paired = read_multikey_results(args, "paired", "sample", layer_wise=span_mode)
    if len(paired) != args.samples or not oracle.keys() <= paired.keys():
        raise ValueError("saved Multikey results disagree on sample count or oracle prompt hashes")
    still_wrong = {h for h in oracle if not paired[h]["gi"]["correct"]}
    lost = {h for h, row in paired.items() if row["per_token"]["correct"] and not row["gi"]["correct"]}
    if len(still_wrong) != 5 or len(lost) != 3 or still_wrong & lost:
        raise ValueError(f"expected 5 distinct oracle rescues missed by Gi and 3 Gi regressions, "
                         f"got {len(still_wrong)} and {len(lost)} with {len(still_wrong & lost)} overlaps")

    historical = {}
    if span_mode and multikey_result_path(args, "retention").exists():
        historical = read_multikey_results(args, "retention", "sample", layer_wise=True)
    selected = []
    remaining = set(paired) if span_mode else still_wrong | lost
    for ordinal, sample in enumerate(samples):
        fingerprint = hashlib.sha256(sample_prompt(sample).encode()).hexdigest()
        if fingerprint in remaining:
            previous = paired[fingerprint]
            if sample["outputs"] != previous["target"]:
                raise ValueError(f"gold answer changed for Multikey prompt {fingerprint}")
            reason = None
            if fingerprint in still_wrong:
                reason = "oracle_rescued_gi_wrong"
            elif fingerprint in lost:
                reason = "gi_lost"
            replay = dict(sample, paired_record=previous, replay_reason=reason,
                          oracle_output=oracle.get(fingerprint, {}).get("oracle_output"))
            if fingerprint in historical:
                baseline = historical[fingerprint]["per_token"]
                if baseline["output"] != previous["per_token"]["output"]:
                    raise ValueError(f"per_token retention replay changed output for {fingerprint}")
                replay["baseline_cells"] = baseline["retention"]
            selected.append((ordinal, replay))
            remaining.remove(fingerprint)
    if remaining:
        raise ValueError(f"could not reproduce Multikey prompts by hash: {sorted(remaining)}")
    return selected


def independent_multikey_samples(hf_tokenizer, args):
    original = read_multikey_results(args, "paired", "sample", layer_wise=True)
    if len(original) != SPAN_REFERENCE_COUNT:
        raise ValueError(f"expected {SPAN_REFERENCE_COUNT} original prompt hashes in {multikey_result_path(args, 'paired')}")
    seen = set(original)
    selected = []
    candidates = niah_samples(args.tasks, hf_tokenizer, args.length, args.samples + len(original))
    for sample in candidates:
        fingerprint = hashlib.sha256(sample_prompt(sample).encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        selected.append(dict(sample, prompt_hash=fingerprint))
        if len(selected) == args.samples:
            break
    if len(selected) != args.samples:
        raise ValueError(f"found only {len(selected)} unique Multikey prompts outside the original {len(original)}")
    print(f"Multikey span pair: {len(selected)} unique prompts, overlap=0 with the original {len(original)} "
          f"(sample seed {SPAN_PAIRED_SAMPLE_SEED})", flush=True)
    return enumerate(selected)


def replay_multikey_span_pairs(hf_tokenizer, args):
    reference = read_multikey_results(args, "span_paired", "sample", layer_wise=True)
    if len(reference) != args.samples:
        raise ValueError(f"expected {args.samples} original span-paired prompts, found {len(reference)}")
    remaining = set(reference)
    selected = []
    candidates = niah_samples(args.tasks, hf_tokenizer, args.length, args.samples + SPAN_REFERENCE_COUNT)
    for sample in candidates:
        fingerprint = hashlib.sha256(sample_prompt(sample).encode()).hexdigest()
        if fingerprint not in remaining:
            continue
        previous = reference[fingerprint]
        if sample["outputs"] != previous["target"]:
            raise ValueError(f"gold answer changed for Multikey prompt {fingerprint}")
        policies = {name: {key: previous[name][key] for key in ("output", "correct", "prefill_time_s")}
                    for name in ("per_token", "span")}
        selected.append((previous["ordinal"], dict(sample, index=previous["index"], prompt_hash=fingerprint,
                                                  expected_prompt_tokens=previous["prompt_tokens"],
                                                  reference_policies=policies)))
        remaining.remove(fingerprint)
    if remaining:
        raise ValueError(f"could not reproduce {len(remaining)} span-paired prompts by hash "
                         f"(first unmatched: {min(remaining)})")
    print(f"Multikey span mean: matched {len(selected)} prompts by hash in "
          f"{multikey_result_path(args, 'span_paired')}", flush=True)
    return sorted(selected, key=lambda item: item[0])


def replay_original_multikey(samples, args):
    reference = read_multikey_results(args, "paired", "sample", layer_wise=True)
    if len(reference) != args.samples:
        raise ValueError(f"expected {args.samples} original Multikey prompts, found {len(reference)}")
    remaining = set(reference)
    selected = []
    for sample in samples:
        fingerprint = hashlib.sha256(sample_prompt(sample).encode()).hexdigest()
        if fingerprint not in remaining:
            continue
        previous = reference[fingerprint]
        if sample["outputs"] != previous["target"]:
            raise ValueError(f"gold answer changed for Multikey prompt {fingerprint}")
        selected.append((previous["ordinal"], dict(sample, index=previous["index"],
                                                   expected_prompt_tokens=previous["prompt_tokens"])))
        remaining.remove(fingerprint)
    if remaining:
        raise ValueError(f"could not reproduce {len(remaining)} original Multikey prompts by hash "
                         f"(first unmatched: {min(remaining)})")
    return sorted(selected, key=lambda item: item[0])


def trace_sample_sets(hf_tokenizer, args):
    if args.tasks == "babilong_qa2_32k" and (getattr(args, "oracle_evidence", False) or getattr(args, "qa2_dense", False)):
        from unused.niah_evidence import qa2_samples

        samples = qa2_samples(args.samples)
        if getattr(args, "qa2_answer_cue", False):
            samples = [dict(sample, input=sample["input"] + "\nAnswer:") for sample in samples]
        return {args.tasks: enumerate(samples)}
    # Pin the upstream RULER RNG for the paired diagnostics.
    if not (getattr(args, "compare_copy_gain", False) or getattr(args, "oracle_evidence", False) or generation_probe(args)):
        return {task: enumerate(niah_samples(task, hf_tokenizer, args.length, args.samples)) for task in args.tasks.split(",")}
    state = random.getstate()
    try:
        if getattr(args, "multikey_span_mean", False):
            random.seed(SPAN_PAIRED_SAMPLE_SEED)
            return {args.tasks: replay_multikey_span_pairs(hf_tokenizer, args)}
        if getattr(args, "multikey_span_paired", False):
            random.seed(SPAN_PAIRED_SAMPLE_SEED)
            return {args.tasks: independent_multikey_samples(hf_tokenizer, args)}
        random.seed(COPY_SEED)
        if original_multikey_probe(args):
            samples = niah_samples(args.tasks, hf_tokenizer, args.length, args.samples)
            original = replay_original_multikey(samples, args)
            if getattr(args, "copy_pool_replay", None) == "smoke":
                original = original[:1]
            return {args.tasks: original}
        if getattr(args, "multikey_retention", False) or getattr(args, "multikey_span", False):
            samples = niah_samples(args.tasks, hf_tokenizer, args.length, args.samples)
            return {args.tasks: select_multikey_replays(samples, args)}
        return {task: enumerate(niah_samples(task, hf_tokenizer, args.length, args.samples)) for task in args.tasks.split(",")}
    finally:
        random.setstate(state)


def trace_first_merges(lm, hf_tokenizer, args):
    samples = trace_sample_sets(hf_tokenizer, args)
    stats = trace_stats(samples)
    budget = first_merge_budget(lm, args)
    seen = set()
    failures = []
    with open(args.out, "x") as out:
        write_trace_record(out, budget)
        for (task, _), fingerprint, case in screen_first_merges(lm, hf_tokenizer, args, samples, stats):
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            failure = trace_failure(lm, args, case)
            write_trace_record(out, failure)
            failures.append(failure)
            stats[task]["traced_failures"] += 1
        write_trace_summary(out, stats, failures, compare_gain=getattr(args, "compare_copy_gain", False),
                            oracle_evidence=getattr(args, "oracle_evidence", False))


def first_merge_worker(device, args, cfg, hf_dir, samples, conn):
    import train_retention as tr
    from transformers import AutoTokenizer

    with conn, patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": str(device)}):
        torch.cuda.set_device(device)
        lm = tr.build_lm(cfg, args.checkpoint, f"cuda:{device}")
        if generation_probe(args):
            needs_offsets = (getattr(args, "multikey_retention", False) or span_probe(args)
                             or args.copy_pool_replay or args.save_pool_trace)
            tokenizer = AutoTokenizer.from_pretrained(hf_dir) if needs_offsets else None
            conn.send(generate_probe_samples(lm, args, samples, tokenizer))
            return
        tokenizer = AutoTokenizer.from_pretrained(hf_dir)
        stats = trace_stats(samples)
        budget = first_merge_budget(lm, args)
        cases = {}
        fingerprints = {}
        for key, fingerprint, case in screen_first_merges(lm, tokenizer, args, samples, stats):
            fingerprints[key] = fingerprint
            cases[key] = case
        conn.send((budget, stats, fingerprints))
        conn.send([(key, trace_failure(lm, args, cases[key])) for key in conn.recv()])


def scatter_trace_work(work):
    if not dist.is_initialized():
        return work[0]
    result = [None]
    dist.scatter_object_list(result, work, src=0)
    return result[0]


def gather_trace_reports(report, rank, num_nodes):
    if not dist.is_initialized():
        return [report]
    reports = [None] * num_nodes if rank == 0 else None
    dist.gather_object(report, reports, dst=0)
    return reports


def select_trace_misses(reports, args):
    stats = trace_stats(args.tasks.split(","))
    task_order = {task: i for i, task in enumerate(stats)}
    budgets, misses = [], []
    selected = [{} for _ in reports]
    for node, reports_on_node in enumerate(reports):
        for device, budget, local_stats, fingerprints in reports_on_node:
            budgets.append(budget)
            selected[node][device] = []
            misses.extend((key, fingerprint, node, device) for key, fingerprint in fingerprints.items())
            for task, counts in local_stats.items():
                for field, count in counts.items():
                    stats[task][field] += count
    if not budgets:
        raise RuntimeError("diagnostic has no samples to screen")
    if any(budget != budgets[0] for budget in budgets[1:]):
        raise RuntimeError("diagnostic workers disagree on checkpoint or cache budget")

    order = {}
    seen = set()
    # Apply the global miss limit in dataset order before any worker replays a prompt.
    for key, fingerprint, node, device in sorted(misses, key=lambda item: (task_order[item[0][0]], item[0][1])):
        task, _ = key
        if stats[task]["traced_failures"] >= args.failures or fingerprint in seen:
            continue
        seen.add(fingerprint)
        order[key] = len(order)
        selected[node][device].append(key)
        stats[task]["traced_failures"] += 1
    return budgets[0], stats, order, selected


def trace_first_merges_parallel(args, cfg, hf_dir, tokenizer, devices):
    rank, topology = 0, [devices]
    if dist.is_initialized():
        rank = dist.get_rank()
        topology = [None] * dist.get_world_size()
        dist.all_gather_object(topology, devices)
    total_gpus = sum(map(len, topology))
    if args.samples is None:
        args.samples = max(8, total_gpus)
    work = None
    if rank == 0:
        samples = {task: list(rows) for task, rows in trace_sample_sets(tokenizer, args).items()}
        print(f"NIAH diagnostics: {len(topology)} node(s), {total_gpus} GPUs "
              f"({[len(node) for node in topology]} per node), "
              f"{[len(rows) for rows in samples.values()]} samples by task", flush=True)
        work, gpu_rank = [], 0
        for node_devices in topology:
            shards = {}
            for device in node_devices:
                shards[device] = {task: rows[gpu_rank::total_gpus] for task, rows in samples.items()}
                gpu_rank += 1
            work.append(shards)
    local_work = scatter_trace_work(work)
    context = mp.get_context("spawn")
    workers = []
    complete = False
    try:
        for device, shard in local_work.items():
            if not any(shard.values()):
                continue
            parent, child = context.Pipe()
            worker = context.Process(target=first_merge_worker, args=(device, args, cfg, hf_dir, shard, child))
            with child:
                worker.start()
            workers.append((device, worker, parent))
        if generation_probe(args):
            local_reports = [read_trace_worker(conn, device) for device, _, conn in workers]
            for device, worker, _ in workers:
                worker.join()
                if worker.exitcode:
                    raise RuntimeError(f"diagnostic worker on cuda:{device} exited with status {worker.exitcode}")
            reports = gather_trace_reports(local_reports, rank, len(topology))
            if rank == 0:
                write_generation_probe(args, [report for node in reports for report in node])
            complete = True
            return
        local_reports = [(device, *read_trace_worker(conn, device)) for device, _, conn in workers]
        reports = gather_trace_reports(local_reports, rank, len(topology))
        selected = None
        if rank == 0:
            budget, stats, order, selected = select_trace_misses(reports, args)
        local_selected = scatter_trace_work(selected)
        for device, _, conn in workers:
            conn.send(local_selected[device])

        failures = []
        for device, worker, conn in workers:
            failures.extend(read_trace_worker(conn, device))
            worker.join()
            if worker.exitcode:
                raise RuntimeError(f"diagnostic worker on cuda:{device} exited with status {worker.exitcode}")
        all_failures = gather_trace_reports(failures, rank, len(topology))
        if rank == 0:
            failures = sorted((item for node in all_failures for item in node), key=lambda item: order[item[0]])
            used_devices = [list(node) for node in selected]
            budget.update(devices_by_node=used_devices)
            if len(topology) == 1:
                budget.update(devices=used_devices[0])
            with open(args.out, "x") as out:
                write_trace_record(out, budget)
                for _, row in failures:
                    write_trace_record(out, row)
                write_trace_summary(out, stats, [row for _, row in failures],
                                    compare_gain=getattr(args, "compare_copy_gain", False),
                                    oracle_evidence=getattr(args, "oracle_evidence", False))
        complete = True
    finally:
        for _, worker, conn in workers:
            conn.close()
            if not complete and worker.is_alive():
                worker.terminate()
            worker.join()


def read_trace_worker(conn, device):
    try:
        return conn.recv()
    except EOFError as exc:
        raise RuntimeError(f"diagnostic worker on cuda:{device} exited before returning results") from exc


def visible_trace_devices():
    visible = torch.cuda.device_count()
    if not visible:
        raise ValueError("no CUDA GPUs are visible; check CUDA_VISIBLE_DEVICES and the CUDA runtime")
    try:
        allocated = int(os.environ.get("MA_NUM_GPUS") or visible)
        available = min(visible, allocated)
        selected = int(os.environ.get("GPUS_PER_NODE") or available)
    except ValueError as exc:
        raise ValueError("GPUS_PER_NODE and MA_NUM_GPUS must be positive integers") from exc
    if not 1 <= selected <= available:
        raise ValueError(f"GPUS_PER_NODE={selected} must be within 1..{available} "
                         f"(visible={visible}, MA_NUM_GPUS={allocated})")
    print(f"GPU detection: visible={visible}, MA_NUM_GPUS={allocated}, using={selected}", flush=True)
    return list(range(selected))


def check_trace_startup(args, devices):
    rank = dist.get_rank() if dist.is_initialized() else 0
    error = None
    try:
        if args.devices == "auto":
            devices = visible_trace_devices()
        if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this environment")
        if rank == 0:
            output = Path(args.out)
            if output.exists() or output.is_symlink():
                raise ValueError(f"output already exists: {output}; set NIAH_OUTPUT_TAG for a new run")
            output.parent.mkdir(parents=True, exist_ok=True)
            if getattr(args, "save_pool_trace", False):
                from unused.niah_pool_replay import trace_directory

                trace_directory(output).mkdir()
    except (ValueError, OSError) as exc:
        error = f"node rank {rank}: {exc}"
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        error = "\n".join(item for item in errors if item)
    if error:
        raise SystemExit(error)
    return devices


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="experiment YAML, as for eval.sh")
    p.add_argument("--checkpoint", default=None, help="defaults to the YAML save_path (latest step_*)")
    p.add_argument("--checkpoint-alias",
                   help="path of the same checkpoint recorded in historical Multikey JSONL on another mount")
    p.add_argument("--hf-tokenizer", default=None,
                   help="HF tokenizer dir (default: the one eval.sh would use, else the checkpoint's own)")
    p.add_argument("--tasks", default=None)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--samples", type=int, default=None,
                   help="samples screened per task (auto: max of 8 and total GPUs, other trace: 8, surprisal: 32)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--devices", help="auto or a comma-separated list of CUDA indices for first-merge screening")
    p.add_argument("--out", default=None)
    p.add_argument("--save-surprisal", default=None,
                   help=".npz of every prompt's ids and token surprisal, for unused/pool_policy_sim.py")
    p.add_argument("--report", default=None, help="a finished run's .jsonl: write its summary, load no model")
    p.add_argument("--trace-first-merge", action="store_true",
                   help="trace v2 merge provenance on paired dense-correct and LogKV-miss samples")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compare-copy-gain", action="store_true",
                      help="compare per_token and Gi on screened misses at P=1024")
    mode.add_argument("--oracle-evidence", action="store_true",
                      help="replay Dense-correct P=1024 misses with annotated evidence given copy priority")
    mode.add_argument("--generate-copy-gain", action="store_true",
                      help="run paired generation with per_token and Gi at P=1024")
    mode.add_argument("--multikey-span", action="store_true",
                      help="run span generation at P=1024 against the saved 32 Multikey results")
    mode.add_argument("--multikey-span-paired", action="store_true",
                      help="pair per_token and span at P=1024 on 64 new Multikey prompts")
    mode.add_argument("--multikey-span-mean", action="store_true",
                      help="run mean-priority spans against the saved 64 Multikey span pairs")
    mode.add_argument("--multikey-alpha-sweep", action="store_true",
                      help="compare copy weights 1, 0.5 and 0.25 on the original 32 Multikey prompts")
    mode.add_argument("--multikey-recenter", action="store_true",
                      help="compare re-center and per_token at alpha=1 on the original 32 Multikey prompts")
    p.add_argument("--copy-pool-replay", choices=("smoke", "full"),
                   help="observe the re-center baseline and replay first prompt or all 32 on CPU")
    p.add_argument("--save-pool-trace", action="store_true",
                   help="save native per_token prefill candidates beside the output JSONL for CPU replay")
    mode.add_argument("--qa2-dense", action="store_true", help="record unfiltered Dense generations on QA2")
    p.add_argument("--qa2-answer-cue", action="store_true", help="append an Answer: cue to each QA2 Dense prompt")
    p.add_argument("--multikey-retention", action="store_true", help="replay the eight Multikey cases and trace their copies")
    p.add_argument("--check-only", action="store_true",
                   help="load the diagnostic samples and tokenizer without loading weights or writing results")
    p.add_argument("--failures", type=int, default=2, help="maximum traced failures per task")
    p.add_argument("--copy-seed", type=int, default=COPY_SEED, help="seed for the simulated copy-pool priorities")
    p.add_argument("--max-new", type=int, default=128, help="generation budget for paired tracing")
    args = p.parse_args()
    if args.report:
        write_summary(args.report, report(args.report))
        return
    if not args.config:
        p.error("--config is required (or --report <run>.jsonl)")
    if args.compare_copy_gain and not args.trace_first_merge:
        p.error("--compare-copy-gain requires --trace-first-merge")
    if args.oracle_evidence and (not args.trace_first_merge or args.length != 32768
                                 or args.tasks not in ("niah_multikey_1", "babilong_qa2_32k")):
        p.error("--oracle-evidence requires --trace-first-merge at 32K on niah_multikey_1 or babilong_qa2_32k")
    if args.generate_copy_gain and (not args.trace_first_merge or args.length != 32768
                                  or args.tasks not in ("niah_single_2", "niah_single_3", "niah_multikey_1")):
        p.error("--generate-copy-gain requires --trace-first-merge at 32K on numbers, UUID or multikey")
    if args.qa2_dense and (not args.trace_first_merge or args.length != 32768 or args.tasks != "babilong_qa2_32k"):
        p.error("--qa2-dense requires --trace-first-merge at 32K on babilong_qa2_32k")
    if args.qa2_answer_cue and not args.qa2_dense:
        p.error("--qa2-answer-cue requires --qa2-dense")
    if args.multikey_retention and (not args.generate_copy_gain or args.tasks != "niah_multikey_1"):
        p.error("--multikey-retention requires --generate-copy-gain on niah_multikey_1")
    if span_probe(args):
        if args.multikey_span_mean:
            mode_name, count = "--multikey-span-mean", 64
        elif args.multikey_span_paired:
            mode_name, count = "--multikey-span-paired", 64
        else:
            mode_name, count = "--multikey-span", 32
        if (not args.trace_first_merge or args.tasks != "niah_multikey_1" or args.length != 32768
                or args.samples != count or args.copy_seed != COPY_SEED):
            p.error(f"{mode_name} requires --trace-first-merge on niah_multikey_1 at 32K with {count} samples and copy seed 0")
    if original_multikey_probe(args) and (
        not args.trace_first_merge or args.tasks != "niah_multikey_1" or args.length != 32768
        or args.samples != SPAN_REFERENCE_COUNT or args.copy_seed != COPY_SEED or args.max_new != 128
    ):
        p.error("alpha-sweep and re-center require the original 32 Multikey prompts at 32K, copy seed 0 and max-new 128")
    if (args.copy_pool_replay or args.save_pool_trace) and not args.multikey_recenter:
        p.error("--copy-pool-replay and --save-pool-trace require --multikey-recenter")
    if args.check_only and (not args.trace_first_merge or args.devices is not None):
        p.error("--check-only requires --trace-first-merge and a single process without --devices")
    devices = None
    if args.devices is not None:
        if not args.trace_first_merge or args.device != "cuda":
            p.error("--devices requires --trace-first-merge and the default --device cuda")
        if args.devices != "auto":
            try:
                devices = [int(part) for part in args.devices.split(",")]
            except ValueError:
                p.error("--devices must be auto or comma-separated CUDA indices")
            visible = torch.cuda.device_count()
            if len(set(devices)) != len(devices) or any(not 0 <= d < visible for d in devices):
                p.error("--devices must list distinct, visible CUDA indices")
    if args.trace_first_merge:
        args.tasks = args.tasks or "niah_multikey_1,niah_multivalue,niah_multiquery,niah_multikey_2"
        if args.samples is None and args.devices != "auto":
            args.samples = 8
        args.out = args.out or "niah_first_merge.jsonl"
        if (args.samples is not None and args.samples < 1) or args.failures < 1 or args.max_new < 1:
            p.error("--samples, --failures and --max-new must be positive")
    else:
        args.tasks = args.tasks or "niah_single_2,niah_single_2_words,niah_single_2_words_qend"
        args.samples = 32 if args.samples is None else args.samples
        args.out = args.out or "niah_surprisal.jsonl"

    world_size = int(os.environ.get("WORLD_SIZE", "1")) if args.devices is not None else 1
    if "NIAH_EXPECTED_NODES" in os.environ:
        rank = int(os.environ.get("RANK", "0"))
        expected_nodes = int(os.environ["NIAH_EXPECTED_NODES"])
        expected_rank = int(os.environ["NIAH_EXPECTED_NODE_RANK"])
        if (rank, world_size) != (expected_rank, expected_nodes):
            p.error(f"torchrun joined as rank {rank}/{world_size}, expected {expected_rank}/{expected_nodes}")
    distributed = world_size > 1
    if distributed:
        # Use the evaluation timeout so slower nodes can finish long prompts before gathering.
        dist.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        if args.trace_first_merge and not args.check_only:
            devices = check_trace_startup(args, devices)
        run_diagnostic(args, devices)
    finally:
        if distributed:
            dist.destroy_process_group()


def check_trace_inputs(args, cfg, hf_dir, hf_tokenizer):
    from litgpt import Tokenizer

    if args.compare_copy_gain or args.generate_copy_gain:
        from unused import niah_copy_gain  # noqa: F401
    if args.oracle_evidence:
        from unused import niah_evidence  # noqa: F401
    if span_probe(args):
        from unused import niah_span  # noqa: F401
    if getattr(args, "multikey_recenter", False):
        from unused import niah_recenter  # noqa: F401
    observe_pool = args.copy_pool_replay or args.save_pool_trace
    if observe_pool:
        from unused.niah_pool_replay import trace_directory
    output = Path(args.out)
    if output.exists() or output.is_symlink():
        raise SystemExit(f"output already exists: {output}; set NIAH_OUTPUT_TAG for a new run")
    if args.save_pool_trace and (trace_directory(output).exists() or trace_directory(output).is_symlink()):
        raise SystemExit(f"trace directory already exists: {trace_directory(output)}; set NIAH_OUTPUT_TAG for a new run")
    tokenizer = Tokenizer(Path(hf_dir))
    capacity = (cfg.get("config_overrides") or {}).get("block_size")
    for task, rows in trace_sample_sets(hf_tokenizer, args).items():
        qa2 = task == "babilong_qa2_32k"
        lengths, labeled = [], 0
        for _, sample in rows:
            prompt, ids, offsets = prompt_ids(sample, tokenizer, hf_tokenizer)
            lengths.append(len(ids))
            max_new = sample.get("generation", {}).get("max_gen_toks", args.max_new)
            if capacity is not None and len(ids) + max_new > capacity:
                raise SystemExit(f"{task} sample {sample['index']} would truncate at {capacity} tokens")
            if qa2:
                labeled += len(sample["evidence"]) == 2
            elif getattr(args, "multikey_retention", False) or span_probe(args) or observe_pool:
                multikey_evidence(prompt, ids, offsets, sample)
            elif not original_multikey_probe(args):
                locate(prompt, offsets, sample["outputs"], asked_only=True)
        if not lengths or (qa2 and not labeled and not args.qa2_dense):
            raise SystemExit(f"{task}: no usable diagnostic samples")
        print(f"{task}: {len(lengths)} prompts, {min(lengths)}–{max(lengths)} tokens"
              + (f", {labeled}/{len(lengths)} with two supporting facts" if qa2 else ""), flush=True)
    print(f"Preflight OK: checkpoint={args.checkpoint}, available output={output}", flush=True)


def run_diagnostic(args, devices):
    import train_retention as tr
    cfg = tr.load_config(args.config)
    from transformers import AutoTokenizer
    resolved = importlib.import_module("eval")._resolve_checkpoint_dir(args.checkpoint or cfg["save_path"])
    args.checkpoint = tr.checkpoint_dir(resolved, args.checkpoint)
    hf_dir = args.hf_tokenizer or tr.tokenizer_dir(cfg) or tr.tokenizer_dir({"tokenizer_dir": args.checkpoint})
    if hf_dir is None:
        raise SystemExit("no HF tokenizer found: pass --hf-tokenizer <dir with tokenizer.json>")
    hf_tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    if args.check_only:
        check_trace_inputs(args, cfg, hf_dir, hf_tokenizer)
        return
    if devices is not None:
        trace_first_merges_parallel(args, cfg, hf_dir, hf_tokenizer, devices)
        return
    lm = tr.build_lm(cfg, args.checkpoint, args.device)
    if generation_probe(args):
        samples = trace_sample_sets(hf_tokenizer, args)
        write_generation_probe(args, [generate_probe_samples(lm, args, samples, hf_tokenizer)])
        return
    if args.trace_first_merge:
        trace_first_merges(lm, hf_tokenizer, args)
        return
    boundary = np.zeros(max(lm.tokenizer.vocab_size, lm.config.padded_vocab_size), dtype=bool)
    boundary[list(lm.tokenizer.alpha_span_boundary_ids)] = True
    max_span, recent = int(lm.log_kv_alpha_span_max_tokens), int(lm.log_kv_recent_size)
    print(f"spans capped at {max_span} tokens; recent window {recent}; "
          f"{'dense' if lm.log_kv_dense_mode else 'LogKV'} cache from {args.config}", flush=True)
    store = SurprisalStore(args.save_surprisal, **cache_settings(lm, args.config))
    Path(args.out).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    with open(args.out, "w") as out:
        for task in args.tasks.split(","):
            records = []
            for sample in niah_samples(task, hf_tokenizer, args.length, args.samples):
                start = time.time()
                prompt, ids, offsets = prompt_ids(sample, lm.tokenizer, hf_tokenizer)
                needles, depth = locate(prompt, offsets, sample["outputs"])
                main = next((n for n in needles if n["asked"]), needles[0])
                needle, value, text = main["needle"], main["value"], main["text"]
                asked = [[n["value"][0], n["value"][-1] + 1] for n in needles if n["asked"]] or [[value[0], value[-1] + 1]]
                surprisal = token_surprisal(lm.model, ids, prepare=lm._set_eval_cache)
                held = exact_layers(lm.model, asked) if not lm.log_kv_dense_mode else []
                lm._reset_eval_cache()
                record = analyse(np.asarray(ids), surprisal, boundary, max_span, recent, needles,
                                 lambda t: lm.tokenizer.decode(torch.as_tensor(t)))
                record.update(task=task, index=sample["index"], depth=round(depth, 4), value=text, exact_layers=held)
                store.add(ids, surprisal, task=task, index=int(sample["index"]), depth=float(depth),
                          needle_start=int(needle[0]), needle_stop=int(needle[-1]) + 1,
                          value_start=int(value[0]), value_stop=int(value[-1]) + 1, asked_values=json.dumps(asked))
                out.write(json.dumps(record) + "\n")
                out.flush()
                records.append(record)
                ranks = record.get("ranks", {}).get("max", {})
                print(f"{task} sample {sample['index']}: depth={depth:.2f} value={text} "
                      f"exact_layers={[round(h, 2) for h in held]} "
                      f"rank(max)={ranks.get('rank', 'recent')} tokens_needed={ranks.get('tokens_needed', '-')} "
                      f"seconds={time.time() - start:.1f}",
                      flush=True)
            summaries.append(summarize(task, records))
            write_summary(args.out, "\n".join(summaries))
            store.save()  # after every task, so an interrupted run keeps what it computed


if __name__ == "__main__":
    main()
