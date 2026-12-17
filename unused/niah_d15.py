"""D15. Replay only the prefill of paired 128K RULER reports.

The per-prompt gzip stream contains one JSON object per (policy, layer, flush).
Positions and target ids are zero based, in prompt order. Span ranges are
[start, start+length). pool_kv counts retained clue and answer tokens per
target. K/V cosines measure representation similarity, not answer relevance.
Repeated tokens count whole, token-identical spans after their first occurrence.
Each swap's refill contains free admissions until the next eviction in that flush.
Only the production selector determines the live pool.
"""
import gzip
import hashlib
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import takewhile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from litgpt import alpha_log_kv as al
from unused.summarize_k24_alpha_ab import sample_rows

TASKS = ("niah_multivalue", "niah_multiquery")
ARMS = {"F": "full", "P3": "p3"}
NEEDLE = re.compile(r"One of the special magic numbers for ([^\r\n]+?) is:\s*(\d{7})\.")


def report_header(path, arm):
    # Read only the top-level metadata before the potentially multi-GB results.
    with open(path, encoding="utf-8") as f:
        header = json.loads("".join(takewhile(lambda line: not line.startswith('  "results":'), f)) + '"end":0}')
    settings = {k: v for k, v in header.items() if k.startswith("log_kv_") or k == "eval_prefill_chunk"}
    if settings.pop("log_kv_alpha_swap_policy", "full") != ARMS[arm]:
        raise ValueError(f"{path}: expected {arm} swap policy")
    expected = dict(log_kv_alpha_score="novelty_tok", log_kv_cluster_k_max=24, log_kv_B_prime=356,
                    log_kv_alpha_exact_tokens=2048, log_kv_alpha_span_max_tokens=32, log_kv_recent_size=2048,
                    log_kv_semantic_flush_granularity=2048, log_kv_sink_tokens=0, eval_prefill_chunk=32768)
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value}, got {settings.get(key)}")
    if header.get("swa_window_size") is not None or settings.get("log_kv_dense_mode"):
        raise ValueError(f"{path}: expected Alpha evaluation")
    metrics = header.get("inference_metrics", {}).get("generate_until", [])
    lengths = {r["sample_id"].split("|task=")[-1]: r["prompt_len"] for r in metrics
               if "|task=" in str(r.get("sample_id"))}
    return (header["checkpoint_dir"], settings, (header.get("metadata") or {}).get("pretrained")), lengths


def paired_inputs(paths):
    rows = {t: {} for t in TASKS}
    for arm, path in zip(ARMS, paths, strict=True):
        info, lengths = report_header(path, arm)
        if arm == "F":
            config = info
        else:
            ckpt, settings, _ = config
            different = [k for k in settings.keys() & info[1].keys() if settings[k] != info[1][k]]
            if ckpt.split("/ckpt-logKV/")[-1] != info[0].split("/ckpt-logKV/")[-1] or different:
                raise ValueError(f"F/P3 checkpoint or configuration mismatch: {different}")
        for task, sample in sample_rows(Path(path), counts_only=False):
            if task not in rows:
                continue
            prompt = sample["arguments"][0][0]
            h = sample["prompt_hash"]
            refs = sorted(map(str, sample["doc"]["outputs"]))
            if hashlib.sha256(prompt.encode()).hexdigest() != h or len(set(refs)) != 4 or len(refs) != 4:
                raise ValueError(f"{task}: invalid prompt_hash or reference values {h}")
            index = sample["doc_id"]
            n = lengths.get(f"{task}|doc={index}")
            if arm == "F" and h not in rows[task]:
                rows[task][h] = dict(task=task, index=index, prompt_hash=h, prompt=prompt, target=refs,
                                     prompt_len=n, archived={})
            row = rows[task].get(h)
            if row is None or arm in row["archived"] or row["target"] != refs:
                raise ValueError(f"{arm} {task}: unmatched, duplicate or conflicting prompt_hash {h}")
            if n is not None and row["prompt_len"] not in (None, n):
                raise ValueError(f"F/P3 token lengths differ for {h}")
            if n is not None:
                row["prompt_len"] = n
            output = sample["filtered_resps"][0]
            hits = [v for v in refs if v in output]
            score = float(sample["131072"])
            if len(hits) / 4 != score:
                raise ValueError(f"{arm} {task}: RULER score mismatch {h}")
            row["archived"][arm] = dict(index=index, generated=output, hits=hits, score=score)

    selected = []
    for task, records in rows.items():
        if len(records) != 100 or any(len(r["archived"]) != 2 for r in records.values()):
            raise ValueError(f"{task}: expected 100 paired D13 prompts")
        groups = {name: [] for name in ("improved", "regressed", "same_hits", "changed_hits")}
        for h in sorted(records):
            row = records[h]
            a, b = (row["archived"][arm]["hits"] for arm in ARMS)
            change = len(b) - len(a)
            cohort = "improved" if change > 0 else "regressed" if change < 0 else "unchanged"
            row.update(cohort=cohort, rescued=sorted(set(b) - set(a)), lost=sorted(set(a) - set(b)))
            group = cohort if change else "same_hits" if a == b else "changed_hits"
            groups[group].append(row)
        for key, count in zip(groups, (3, 3, 1, 1), strict=True):
            if len(groups[key]) < count:
                raise ValueError(f"{task}: insufficient {key} examples for D15")
            selected.extend(groups[key][:count])
    return config, selected


def encode_targets(tokenizer, row):
    prompt = row["prompt"]
    enc = tokenizer.processor.encode(prompt)
    ids = tokenizer.encode(prompt)
    if ids.tolist() != enc.ids or len(ids) > 131072 or row["prompt_len"] not in (None, len(ids)):
        raise ValueError(f"Prompt length, truncation or tokenizer mismatch {row['prompt_hash']}")

    targets = []
    for m in NEEDLE.finditer(prompt):
        if m[2] not in row["target"]:
            continue
        def positions(group):
            start, end = m.span(group)
            return list(range(enc.char_to_token(start), enc.char_to_token(end - 1) + 1))

        key, value = positions(1), positions(2)
        targets.append(dict(key=m[1], value=m[2], key_positions=key, value_positions=value,
                            depth=value[0] / len(ids), first_batch=value[0] < 2048))
    if sorted(t["value"] for t in targets) != row["target"]:
        raise ValueError(f"Cannot locate all four distinct evidence sentences {row['prompt_hash']}")
    return ids, targets


def nearest_spans(k, v, selected):
    """Nearest other span under the mean of per-KV-head cosines, separately for raw K and V."""
    sizes = [n for n, _ in selected.spans[0]]
    if len(sizes) < 2:
        return [(None, None, None, None)] * len(sizes)
    index = torch.as_tensor(selected.keep[0], device=k.device)
    lengths = torch.as_tensor(sizes, device=k.device)
    nearest = []
    for tensor in (k, v):
        tokens = tensor[0].index_select(1, index).transpose(0, 1).float()
        means = torch.segment_reduce(tokens, "mean", lengths=lengths, unsafe=True)
        unit = torch.nn.functional.normalize(means, dim=-1).flatten(1)
        similarity = (unit @ unit.T) / means.size(1)
        similarity.fill_diagonal_(-torch.inf)
        cosine, other = similarity.max(dim=1)
        nearest.extend((cosine, other.float()))
    return torch.stack(nearest, dim=1).cpu().tolist()


def mean(values):
    values = [v for v in values if v is not None]
    return math.fsum(values) / len(values) if values else None


class PoolTrace:
    def __init__(self, arm, targets, stream, prompt_hash, first_size):
        self.arm, self.stream, self.prompt_hash = arm, stream, prompt_hash
        self.first_size = first_size
        self.targets = [(set(t["key_positions"]), set(t["value_positions"])) for t in targets]
        self.layers = {}
        self.final = {}

    def select(self, layer, cut, k, v, host, budget, sink_tokens, new_positions, *, cold):
        diagnostics = []
        selected = al.choose_spans(cut, host, budget, sink_tokens, diagnostics=diagnostics,
                                   swap_policy=ARMS[self.arm])
        diag = diagnostics[0]
        positions = cut.positions[0][cut.token_rows[0]]
        sizes = cut.length_rows[0]
        offsets = np.cumsum(sizes) - sizes
        starts = positions[offsets].tolist()
        if not np.array_equal(positions[offsets + sizes - 1] - positions[offsets] + 1, sizes):
            raise RuntimeError("D15 needs contiguous positions within each span")
        lengths, old = sizes.tolist(), cut.old_rows[0].tolist()
        end = int(max(new_positions))
        kept = set(selected.positions[0])
        if layer not in self.layers:
            counts = Counter(swaps=0, discount_only=0, first_swaps=0, first_evicted_tokens=0,
                             discount_only_first_tokens=0, same_flush_victims=0, old_victim_tokens=0)
            self.layers[layer] = dict(layer=layer, first_tokens=[], timeline=[], counts=counts)
        state = self.layers[layer]
        counts = state["counts"]
        counts["cold_flushes"] += int(cold)
        state["first_tokens"].append(sum(p < self.first_size for p in kept))
        coverage = [[len(key & kept), len(value & kept)] for key, value in self.targets]
        evidence = defaultdict(set)
        for target_id, (key, value) in enumerate(self.targets):
            for pos in key | value:
                i = bisect_right(starts, pos) - 1
                if i >= 0 and pos < starts[i] + lengths[i]:
                    evidence[i].add(target_id)

        def span(i):
            start, length = starts[i], lengths[i]
            item = dict(start=start, length=length, old=old[i], closed=bool(cut.closed_rows[0][i]),
                        score=host[i], density=diag["densities"][i],
                        first_tokens=max(0, min(length, self.first_size - start)), kept=start in kept)
            if i in evidence:
                item["target_ids"] = sorted(evidence[i])
            return item

        # Old spans retried as candidates were removed before ranking to fit the mandatory tail.
        attempts = diag["attempts"]
        forced = [span(i) for i in reversed(attempts) if old[i]]
        counts["forced_spans"] += len(forced)
        counts["forced_first_tokens"] += sum(s["first_tokens"] for s in forced)
        swaps, initial_fills = [], []
        evicted_by = {}
        for i, a in attempts.items():
            if not a["accepted"]:
                continue
            if not a["victims"]:
                fills = swaps[-1]["refill"] if swaps else initial_fills
                fills.append(span(i))
                continue
            incoming = span(i)
            victims = [span(j) for j in a["victims"]]
            evicted_by.update((j, starts[i]) for j in a["victims"])
            value = incoming["density"] * lengths[i]
            first = sum(s["first_tokens"] for s in victims)
            discounted = value <= a["cost"]
            counts["swaps"] += 1
            counts["discount_only"] += int(discounted)
            counts["first_swaps"] += int(first > 0)
            counts["first_evicted_tokens"] += first
            counts["discount_only_first_tokens"] += first * discounted
            counts["same_flush_victims"] += sum(j in attempts for j in a["victims"])
            counts["old_victim_tokens"] += sum(s["length"] for s in victims if s["old"])
            swaps.append(dict(incoming=incoming, victims=victims, room=a["room"], available=a["available"],
                              cost=a["cost"], threshold=a["threshold"], full_margin=value-a["cost"],
                              margin=value-a["threshold"], discount_only=discounted, refill=[]))

        # A rejected candidate and a successful one evicted later in this very
        # flush can have identical end-of-flush coverage. Preserve both decisions.
        events = []
        for i in sorted(evidence):
            if old[i] and i not in attempts and i not in evicted_by:
                continue
            item = span(i)
            if i in attempts:
                a = attempts[i]
                item.update(accepted=a["accepted"], margin=item["density"] * lengths[i] - a["threshold"])
            if i in evicted_by:
                item["reason"] = "same_flush_eviction" if i in attempts else "later_eviction"
                item["evicted_by_start"] = evicted_by[i]
            elif old[i]:
                item["reason"] = "forced_readmit" if item["kept"] else "forced_eviction"
            elif not item["closed"]:
                item["reason"] = "pending"
            elif item["kept"]:
                item["reason"] = "admitted"
            else:
                item["reason"] = "capacity" if attempts[i]["available"] < lengths[i] else "score_threshold"
            events.append(item)
        if events or not state["timeline"] or coverage != state["timeline"][-1]["pool_kv"]:
            state["timeline"].append(dict(flush_end=end, pool_kv=coverage, events=events))

        pool_ids = [i for i, start in enumerate(starts) if start in kept]
        pool = [span(i) for i in pool_ids]
        for s, (kc, ki, vc, vi) in zip(pool, nearest_spans(k, v, selected), strict=True):
            s.update(k_cos=kc, k_peer=None if ki is None else starts[pool_ids[int(ki)]],
                     v_cos=vc, v_peer=None if vi is None else starts[pool_ids[int(vi)]])
        self.final[layer] = (kept, pool)
        event = dict(prompt_hash=self.prompt_hash, arm=self.arm, layer=layer, flush_end=end, cold=cold,
                     first_tokens=state["first_tokens"][-1], forced=forced, initial_fills=initial_fills,
                     swaps=swaps, pool=pool)
        self.stream.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
        return selected

    def finish(self, blocks, token_ids):
        layers, final_spans = [], []
        for i, block in enumerate(blocks):
            cache = block.attn.kv_cache
            if i not in self.final or self.final[i][0] != set(cache._alpha_positions[0]):
                raise RuntimeError(f"{self.arm} layer {i}: prefill pool differs from recorded decisions")
            kept, pool = self.final[i]
            recent = set(cache._recent_pos_host[0][:cache.recent_count])
            exact = kept | recent
            layer = self.layers[i]
            final_spans.extend(pool)
            seen = set()
            repeated = 0
            for s in pool:
                sequence = tuple(token_ids[s["start"]:s["start"] + s["length"]])
                if sequence in seen:
                    repeated += len(sequence)
                seen.add(sequence)
            layer.update(pool_tokens=len(kept), recent_tokens=len(recent), pool_spans=len(pool), repeated_tokens=repeated,
                         k_cos=mean(s["k_cos"] for s in pool), v_cos=mean(s["v_cos"] for s in pool))
            layer["targets"] = [
                dict(pool_key=len(key & kept), pool_value=len(value & kept),
                     recent_key=len(key & recent), recent_value=len(value & recent),
                     full_pool=value <= kept, full_value=value <= exact, full_binding=(key | value) <= exact)
                for key, value in self.targets]
            layers.append(layer)
        counts = Counter()
        for layer in layers:
            counts.update(layer["counts"])
        stats = dict(first_kept=sum(r["first_tokens"][-1] for r in layers),
                     first_total=len(layers) * self.first_size, counts=counts,
                     pool_tokens=sum(r["pool_tokens"] for r in layers),
                     repeated_tokens=sum(r["repeated_tokens"] for r in layers))
        for name in ("full_pool", "full_value", "full_binding"):
            per_layer = [sum(t[name] for t in r["targets"]) for r in layers]
            stats[name] = dict(layers_per_target=[sum(r["targets"][i][name] for r in layers)
                                                  for i in range(len(self.targets))],
                               layers_by_count=[per_layer.count(n) for n in range(len(self.targets)+1)])
        for name, spans in (("all", final_spans), ("first", [s for s in final_spans if s["first_tokens"]]),
                            ("other", [s for s in final_spans if not s["first_tokens"]])):
            stats[name] = dict(spans=len(spans), **{key: mean(s[key] for s in spans)
                                                   for key in ("score", "k_cos", "v_cos")})
        return dict(swap_policy=ARMS[self.arm], summary=stats, layers=layers)


@torch.inference_mode()
def replay(lm, tracer, source, directory):
    ids, targets = encode_targets(lm.tokenizer, source)
    token_ids = ids.tolist()
    ids = ids.to(lm._device)
    h = source["prompt_hash"]
    path = directory / f"{source['task']}-{h}.jsonl.gz"
    row = {k: v for k, v in source.items() if k != "prompt"}
    row.update(target=[t["value"] for t in targets], targets=targets, tokens=len(ids),
               checkpoint=str(lm.checkpoint_dir), length=131072,
               cluster_k_max=lm.log_kv_cluster_k_max, B_prime=lm.log_kv_B_prime,
               recent_size=lm.log_kv_recent_size, alpha_exact_tokens=lm.log_kv_alpha_exact_tokens,
               span_max_tokens=lm.log_kv_alpha_span_max_tokens, alpha_score="novelty_tok",
               prefill_chunk=lm._prefill_chunk(), flush_size=lm.log_kv_semantic_flush_granularity,
               swaps_file=str(path))
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as stream:
        for arm in ARMS:
            tracer.d15 = PoolTrace(arm, targets, stream, h, lm.log_kv_semantic_flush_granularity)
            lm._set_eval_cache()
            try:
                tracer.install(lm.model)
                lm._forward(ids, 0, len(ids) - 1)
                row[arm] = tracer.d15.finish(lm.model.transformer.h, token_ids)
            finally:
                lm._reset_eval_cache()
                tracer.d15 = None
    tmp.replace(path)
    return row


def summarize(rows):
    print("D15 outcome-stratified prompts. Counts of fully retained values include the recent window.")
    for task in TASKS:
        for cohort in ("improved", "regressed", "unchanged"):
            group = [r for r in rows if r["task"] == task and r["cohort"] == cohort]
            for arm in ARMS:
                stats = [r[arm]["summary"] for r in group]
                first = sum(s["first_kept"] for s in stats) / sum(s["first_total"] for s in stats)
                repeated = sum(s["repeated_tokens"] for s in stats) / sum(s["pool_tokens"] for s in stats)
                hist = [sum(ns) for ns in zip(*(s["full_value"]["layers_by_count"] for s in stats))]
                counts = sum((Counter(s["counts"]) for s in stats), Counter())
                cos = [mean(s["all"][k] for s in stats) for k in ("k_cos", "v_cos")]
                print(f"{task} {cohort} n={len(group)} {arm} first={first:.2%} repeat={repeated:.2%} "
                      f"mean K/V nearest cosine={cos} swaps={counts['swaps']} "
                      f"discount_only={counts['discount_only']} first_swaps={counts['first_swaps']} "
                      f"layers with 0..4 values={hist}")


def run(args, rank, world_size, tracer, build_lm):
    """Read the large reports once. Only small summaries and trajectories return to rank zero."""
    out = Path(args.out)
    directory = out.with_suffix(".swaps")
    config, selected = None, None
    if rank == 0:
        config, selected = paired_inputs(args.d15_from)
        directory.mkdir(parents=True, exist_ok=True)
        print("D15 selection:", [(s["task"], s["index"], s["cohort"]) for s in selected], flush=True)
    if world_size > 1:
        shards = [(config, selected[i::world_size]) for i in range(world_size)] if rank == 0 else None
        local = [None]
        dist.scatter_object_list(local, shards, src=0)
        config, samples = local[0]
    else:
        samples = selected
    args.checkpoint, args.d15_settings, args.d15_tokenizer = config
    args.length, tracer.f_study = 131072, "D15"
    _, lm = build_lm(args)
    results = []
    for sample in samples:
        print(f"D15 rank {rank} {sample['task']} #{sample['index']} {sample['cohort']} F/P3 prefill", flush=True)
        results.append(replay(lm, tracer, sample, directory))
    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(results, gathered, dst=0)
        if rank:
            return
        results = [r for shard in gathered for r in shard]
    by_key = {(r["task"], r["prompt_hash"]): r for r in results}
    keys = [(s["task"], s["prompt_hash"]) for s in selected]
    if len(results) != len(keys) or set(by_key) != set(keys):
        raise RuntimeError("Missing or duplicate D15 output")
    ordered = [by_key[key] for key in keys]
    tmp = out.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(out)
    summarize(ordered)
    print(f"D15 saved {len(ordered)} paired prompts to {out}, compressed flush details in {directory}/")
