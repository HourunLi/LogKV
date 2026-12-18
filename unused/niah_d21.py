"""D21. Replay live D19 policies, then read four possible answers at each shared prefix.

All target axes follow D19's reference order, independent of where the evidence occurs.
Only the transient observer is instrumented. Neither its probabilities nor the gold
answers are used to select, protect, evict or modify any cache entries.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

import litgpt.model as model_module
from litgpt.log_kv_pack import pack_mid_kv
from unused.niah_d15 import TASKS, encode_targets
from unused.niah_d19 import POLICIES, fingerprint, select_arm

COHORTS = ("full_loss", "zero_gain", "three_loss")
SETTINGS = dict(
    length=131072,
    cluster_k_max=24,
    B_prime=356,
    alpha_exact_tokens=2048,
    alpha_score="novelty_tok",
    span_max_tokens=32,
    recent_size=2048,
    flush_size=2048,
    prefill_chunk=32768,
    max_new=128,
)


def _load_archive(path, label):
    """Validate the entire paired archive before distributing any prompts."""
    keys, hashes, checkpoints, rows = set(), set(), set(), []
    with open(path, encoding="utf8") as src:
        for line in src:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["task"], r["index"])
            h = fingerprint(r["prompt"])
            if key in keys or h in hashes or h != r["prompt_hash"]:
                raise ValueError(f"{label} duplicate or prompt_hash mismatch: {key}")
            keys.add(key)
            hashes.add(h)
            checkpoints.add(r["checkpoint"])
            for k, v in SETTINGS.items():
                if r[k] != v:
                    raise ValueError(f"{key}: expected {k}={v}, got {r[k]}")
            if len(r["target"]) != 4 or len(set(r["target"])) != 4:
                raise ValueError(f"{key}: expected four distinct targets")
            rows.append(r)
    if keys != {(t, i) for t in TASKS for i in range(32)} or len(checkpoints) != 1 or not all(checkpoints):
        raise ValueError(f"Expected both complete 32-prompt tasks and a single {label} checkpoint")
    return rows


def load_d19(path):
    rows = _load_archive(path, "D19")
    for r in rows:
        for arm, policy in POLICIES.items():
            hits = [v for v in r["target"] if v in r[arm]["generated"]]
            if r[arm]["swap_policy"] != policy or hits != r[arm]["hits"]:
                raise ValueError(f"{r['task']} #{r['index']}: D19 {arm} policy/hits mismatch")
    return rows


def load_d23(path):
    """Check P3 references for reproducibility. D26 never selects prompts by their scores."""
    return load_p3_archive(path, "D23", ("beam2", "greedy"))


def load_p3_archive(path, label, methods):
    rows = _load_archive(path, label)
    for r in rows:
        key = (r["task"], r["index"])
        if r["P3"]["swap_policy"] != POLICIES["P3"] or r.get("beam_width") != 2 or r.get("length_penalty") != 1.0:
            raise ValueError(f"{key}: expected {label} P3, width 2 and length penalty 1")
        if r.get("seed") is None or not 0.9 * r["length"] <= r["tokens"] <= r["length"]:
            raise ValueError(f"{key}: expected a {label} seed and a full-length prompt")
        if not all(v and v in r["prompt"] for v in r["target"]):
            raise ValueError(f"{key}: missing {label} target in prompt")
        for name in methods:
            out = r["P3"][name]
            if (not 1 <= len(out["token_ids"]) == out["generated_tokens"] <= r["max_new"]
                    or out["hits"] != [v for v in r["target"] if v in out["generated"]]):
                raise ValueError(f"{key}: {label} P3 {name} length/hits mismatch")
    return rows


def select_prompts(path):
    """Screen by archived generated answers only, never by the new probes."""
    selected = []
    for r in load_d19(path):
        a, b = (len(r[arm]["hits"]) for arm in POLICIES)
        if a == 4 and b < 4:
            cohort = "full_loss"
        elif a == 0 and b > 0:
            cohort = "zero_gain"
        elif a == 3 and b < 3:
            cohort = "three_loss"
        else:
            continue
        selected.append(dict(r, cohort=cohort))
    if {r["cohort"] for r in selected} != set(COHORTS):
        raise ValueError("D19 archive does not contain all three D21 cohorts")
    return sorted(selected, key=lambda r: (COHORTS.index(r["cohort"]), r["task"], r["index"]))


def fixed_prefixes(tokenizer, prompt, values):
    """Tokenize the separator with the answer. Only tokens touching the answer get scored."""
    prefix = "" if prompt[-1].isspace() else " "
    previous = []
    steps = []
    for value in values:
        candidates = []
        for trial in values:
            enc = tokenizer.processor.encode(prefix + trial, add_special_tokens=False)
            start = next(i for i, (_, end) in enumerate(enc.offsets) if end > len(prefix))
            if not candidates:
                ids = enc.ids[:start]
            if ids != enc.ids[:start] or not enc.ids[start:]:
                raise ValueError("All candidates must share exactly the same prefix tokens")
            candidates.append(enc.ids[start:])
        if ids[: len(previous)] != previous or len(set(map(tuple, candidates))) != 4:
            raise ValueError("Unstable answer tokenization or indistinguishable candidates")
        previous = ids + candidates[len(steps)]
        steps.append(dict(prefix=prefix, prefix_ids=ids, answer_ids=candidates))
        prefix += value + ", "
    return steps


def retention(blocks, targets, length):
    layers = []
    for i, block in enumerate(blocks):
        attn = block.attn
        cache = attn.kv_cache
        pool = set(cache._alpha_positions[0])
        recent = set(cache._recent_pos_host[0][: cache.recent_count])
        if attn._log_kv_pending is not None:
            recent.add(cache.token_count)
        if cache.token_count + int(attn._log_kv_pending is not None) != length or pool & recent:
            raise RuntimeError(f"Bad prefill position accounting at layer {i}")
        exact = pool | recent
        rows = []
        for target in targets:
            key, value = set(target["key_positions"]), set(target["value_positions"])
            rows.append(
                dict(
                    pool_key=len(key & pool),
                    pool_value=len(value & pool),
                    recent_key=len(key & recent),
                    recent_value=len(value & recent),
                    full_key=key <= exact,
                    full_value=value <= exact,
                    full_binding=(key | value) <= exact,
                )
            )
        layers.append(dict(layer=i, targets=rows, bindings=sum(t["full_binding"] for t in rows)))
    return layers


def read_mass(cache, q, k, v, scale, output, groups):
    """Last query only, before commit. Both causal blocks and pending-pair decode see the entire K tail here."""
    plan = cache._semantic_attention_plan()
    ladder = plan[0].size(-1)
    dim = ((max(q.size(-1) + 1, v.size(-1)) + 7) // 8) * 8
    # Native dequantization, RoPE, invalid-slot masks and the same rounded log-mass bias as packed attention.
    keys, vals = pack_mid_kv(cache, plan, k, v, dim)
    query = F.pad(q[0, :, -1], (0, dim - q.size(-1)))
    query[:, q.size(-1)] = 1.0 / scale
    query = query.reshape(cache.n_groups, -1, dim)
    scores = torch.bmm(query.float(), keys[0].float().transpose(1, 2)) * scale
    weights = scores.softmax(dim=-1)
    # Compare the reconstructed value read to the actual fused output, without feeding it to the model.
    predicted = torch.bmm(weights.to(v.dtype), vals[0, :, :, : v.size(-1)]).flatten(0, 1).float()
    actual = output[0, :, -1].float()
    error = (predicted - actual).norm() / actual.norm().clamp_min(1e-8)
    w = weights.mean((0, 1))
    # Compressed summaries participate in normalization but have no unique evidence position.
    positions = cache._alpha_positions[0] + cache._recent_pos_host[0][: cache.recent_count]
    positions += list(range(cache.token_count, cache.token_count + k.size(2)))
    if ladder + len(positions) != w.numel():
        raise RuntimeError("D21 requires one shared Alpha pool with no per-group padding")
    slots = {p: i + ladder for i, p in enumerate(positions)}
    width = max(map(len, groups))
    indices = [[slots.get(p, len(w)) for p in part] + [len(w)] * (width - len(part)) for part in groups]
    idx = torch.as_tensor(indices, device=w.device)
    masses = F.pad(w, (0, 1))[idx].sum(1)
    visible = (idx < len(w)).sum(1)
    ladder_mass = w[:ladder].sum()
    other = w[ladder:].sum() - masses.sum()
    return torch.cat((masses, visible[:8], torch.stack((ladder_mass, other, error))))


class ReadProbe:
    """Intercept a single prediction position in each layer, including an odd pending tail."""

    def __init__(self, blocks, targets):
        self.layer = {id(b.attn.kv_cache): i for i, b in enumerate(blocks)}
        self.groups = [t[k] for k in ("key_positions", "value_positions") for t in targets] + [[] for _ in targets]
        self.native = model_module.log_kv_chunk_attention
        self.end = None

    def __call__(self, cache, q, k, v, scale, second_order_scale, **kwargs):
        result = self.native(cache, q, k, v, scale, second_order_scale, **kwargs)
        if self.end == cache.token_count + k.size(2):
            if second_order_scale or cache.group_budgets or cache.copy_pool_tokens:
                raise ValueError("D21 requires the native first-order Alpha attention configuration")
            self.rows[self.layer[id(cache)]] = read_mass(cache, q, k, v, scale, result, self.groups)
        return result

    def forward(self, lm, tokens, pos, capture=True):
        self.end = pos + len(tokens) if capture else None
        self.rows = [None] * len(self.layer)
        logits = lm._forward(tokens, pos, len(tokens) - 1)[0, -1]
        self.end = None
        if not capture:
            return None, None
        if any(row is None for row in self.rows):
            raise RuntimeError("Missing a D21 attention layer")
        return logits.float().log_softmax(-1), torch.stack(self.rows)


def format_read(tensor):
    # The four columns always refer to D19 targets, not to order of occurrence in the prompt.
    return dict(
        key=tensor[:, :4].tolist(),
        value=tensor[:, 4:8].tolist(),
        previous=tensor[:, 8:12].tolist(),
        visible_key=tensor[:, 12:16].tolist(),
        visible_value=tensor[:, 16:20].tolist(),
        ladder=tensor[:, 20].tolist(),
        other=tensor[:, 21].tolist(),
        max_relative_error=tensor[:, 22].max().item(),
    )


def average_read(stack):
    avg = stack.mean(0)
    avg[:, 22] = stack[:, :, 22].amax(0)
    return format_read(avg.cpu())


def greedy_read(lm, probe, n, first, first_read, archived, max_new):
    """Same single-token greedy trajectory as D19, including the query that predicts EOS."""
    reads, tokens = [], []
    logp, read = first, first_read
    for j in range(max_new):
        if j:
            logp, read = probe.forward(lm, tokens[-1], n + j - 1)
        reads.append(read)
        token = logp.argmax().view(1)
        tokens.append(token)
        if token.item() == lm.tokenizer.eos_id:
            break
    ids = torch.cat(tokens)
    generated = lm.tokenizer.decode(ids)
    stack = torch.stack(reads)
    # Per-token averages across layers complement per-layer averages across generated tokens.
    match = generated == archived["generated"] and len(tokens) == archived["generated_tokens"]
    return dict(
        matches_d19=match,
        generated=generated,
        token_ids=ids.tolist(),
        key_by_token=stack[:, :, :4].mean(1).tolist(),
        value_by_token=stack[:, :, 4:8].mean(1).tolist(),
        first_read=format_read(first_read.cpu()),
        mean_read=average_read(stack),
    )


def mark(blocks):
    return [(b.attn.kv_cache.token_count, b.attn.kv_cache.recent_count, b.attn._log_kv_pending) for b in blocks]


def rewind(blocks, marks):
    """Discard an append-only branch. If it flushed, reconstruct from the prompt instead."""
    for block, (total, recent, _) in zip(blocks, marks):
        c = block.attn.kv_cache
        if c.token_count - c.recent_count != total - recent:
            return False
    for block, (total, recent, pending) in zip(blocks, marks):
        c = block.attn.kv_cache
        # Only the live prefix is read. Subsequent appends overwrite the discarded tail.
        c.token_count, c.recent_count = total, recent
        block.attn._log_kv_pending = pending
        c._mid_decode_state = None
    return True


@torch.inference_mode()
def score_arm(lm, arm, ids, targets, prefixes, source):
    """One live prefill per arm normally. The canonical continuation is evaluated last."""
    select_arm(lm, arm)
    blocks = lm.model.transformer.h
    probe = ReadProbe(blocks, targets)
    n = len(ids)
    results = []
    prefills = 1
    try:
        with patch.object(model_module, "log_kv_chunk_attention", probe):
            first, first_read = probe.forward(lm, ids, 0)
            layers = retention(blocks, targets, n)
            marks = mark(blocks)
            greedy = greedy_read(lm, probe, n, first, first_read, source[arm], source["max_new"])
            if not greedy["matches_d19"]:
                print(f"WARNING: {source['task']} #{source['index']} {arm} greedy output differs from D19", flush=True)
            if not rewind(blocks, marks):
                select_arm(lm, arm)
                prefills += 1
                first, first_read = probe.forward(lm, ids, 0)
            consumed = 0
            for step, spec in enumerate(prefixes):
                prefix = ids.new_tensor(spec["prefix_ids"])
                for j in range(consumed, len(prefix)):
                    first, first_read = probe.forward(lm, prefix[j : j + 1], n + j, capture=j == len(prefix) - 1)
                marks = mark(blocks)
                candidates = [None] * 4
                for index in [i for i in range(4) if i != step] + [step]:
                    answer = spec["answer_ids"][index]
                    inputs = ids.new_tensor(answer)
                    losses, reads = [-first[answer[0]]], [first_read]
                    for j in range(1, len(answer)):
                        logp, reading = probe.forward(lm, inputs[j - 1 : j], n + len(prefix) + j - 1)
                        losses.append(-logp[answer[j]])
                        reads.append(reading)
                    per_token = torch.stack(losses).tolist()
                    candidates[index] = dict(
                        target_index=index,
                        value=targets[index]["value"],
                        already_answered=index < step,
                        answer_token_nll=per_token,
                        answer_nll=mean(per_token),
                        answer_logprob=-sum(per_token),
                        mean_read=average_read(torch.stack(reads)),
                    )
                    if index != step and not rewind(blocks, marks):
                        # A real flush changes both pool and ladder. Never restore just the counters in that case.
                        select_arm(lm, arm)
                        prefills += 1
                        probe.forward(lm, ids, 0, capture=False)
                        for j in range(len(prefix)):
                            probe.forward(lm, prefix[j : j + 1], n + j, capture=False)
                probabilities = torch.tensor([c["answer_logprob"] for c in candidates], dtype=torch.float64).softmax(0)
                for c, p in zip(candidates, probabilities.tolist()):
                    c["p_among_four"] = p
                results.append(
                    dict(
                        step=step,
                        first_read=format_read(first_read.cpu()),
                        candidates=candidates,
                        repeat_p_among_four=probabilities[:step].sum().item(),
                    )
                )
                # Continue the canonical branch with its final digit and the next separator.
                consumed = len(prefix) + len(answer) - 1
                probe.groups[8 + step] = list(range(n + len(prefix), n + consumed + 1))
    finally:
        lm._reset_eval_cache()
    return dict(swap_policy=POLICIES[arm], prefills=prefills, layers=layers, steps=results, greedy=greedy)


def compare_target(row, i):
    """Compare BEFORE supplying the next value. Do not confuse absence with weak attention."""
    value = row["target"][i]
    a, b = (value in row[arm]["hits"] for arm in POLICIES)
    status = {(True, False): "lost", (False, True): "rescued", (True, True): "kept", (False, False): "missed"}[a, b]
    key_len = len(row["targets"][i]["key_positions"])
    value_len = len(row["targets"][i]["value_positions"])
    full = {}
    reads = {}
    for arm in POLICIES:
        full[arm] = {lay["layer"] for lay in row[arm]["layers"] if lay["targets"][i]["full_binding"]}
        reads[arm] = row[arm]["steps"][i]["first_read"]
    common = sorted(full["P3"] & full["D18"])
    common = [
        l
        for l in common
        if all(r["visible_key"][l][i] == key_len and r["visible_value"][l][i] == value_len for r in reads.values())
    ]
    pair = dict(
        target_index=i,
        value=value,
        status=status,
        lost_layers=sorted(full["P3"] - full["D18"]),
        gained_layers=sorted(full["D18"] - full["P3"]),
        common_read_layers=common,
    )
    reproduced = all(row[k]["greedy"]["matches_d19"] for k in POLICIES)
    for arm, read in reads.items():
        steps = row[arm]["steps"]
        live = row[arm]["greedy"]["mean_read"]
        pair[arm] = dict(
            full_layers=len(full[arm]),
            first_nll=steps[0]["candidates"][i]["answer_nll"],
            answer_nll=steps[i]["candidates"][i]["answer_nll"],
            greedy_key_mass=mean(layer[i] for layer in live["key"]) if reproduced else None,
            greedy_value_mass=mean(layer[i] for layer in live["value"]) if reproduced else None,
            key_mass=mean(layer[i] for layer in read["key"]),
            value_mass=mean(layer[i] for layer in read["value"]),
            common_key_mass=mean(read["key"][l][i] for l in common) if common else None,
            common_value_mass=mean(read["value"][l][i] for l in common) if common else None,
        )
    # A crossover table, not a causal attribution. Churn can occur even at equal layer counts.
    retention_change = "fewer" if len(full["D18"]) < len(full["P3"]) else "same_or_more"
    read_change = (
        "unmatched"
        if not common
        else ("weaker" if pair["D18"]["common_value_mass"] < pair["P3"]["common_value_mass"] else "same_or_stronger")
    )
    pair["binding_count"] = retention_change
    pair["matched_value_read"] = read_change
    pair["delta_nll"] = pair["D18"]["answer_nll"] - pair["P3"]["answer_nll"]
    return pair


def replay(lm, source):
    # D15 locates matching evidence in text order and verifies the sorted reference set.
    refs = source["target"]
    ids, evidence = encode_targets(lm.tokenizer, dict(source, prompt_len=source["tokens"], target=sorted(refs)))
    by_value = {t["value"]: t for t in evidence}
    targets = [by_value[v] for v in refs]
    prefixes = fixed_prefixes(lm.tokenizer, source["prompt"], refs)
    if any(
        len(ids) + len(p["prefix_ids"]) + max(map(len, p["answer_ids"])) > lm.model.max_seq_length for p in prefixes
    ):
        raise ValueError("D21 answer exceeds the model context")
    ids = ids.to(lm._device)
    row = {k: source[k] for k in (*SETTINGS, "task", "index", "prompt_hash", "tokens", "cohort", "target")}
    row.update(targets=targets, prefixes=prefixes, checkpoint=str(lm.checkpoint_dir))
    for arm in POLICIES:
        row[arm] = score_arm(lm, arm, ids, targets, prefixes, source)
        row[arm]["hits"] = source[arm]["hits"]
    row["comparisons"] = [compare_target(row, i) for i in range(4)]
    return row


def summarize(rows):
    """Descriptive paired evidence, with a separate denominator for matched reads."""
    summary = {}
    for group in (*COHORTS, "all"):
        part = [r for r in rows if group == "all" or r["cohort"] == group]
        targets = [c for r in part for c in r["comparisons"]]
        result = dict(prompts=len(part), targets=len(targets))
        print(f"D21 {group} n={len(part)}  P3 -> D18")
        for arm in POLICIES:
            steps = [s for r in part for s in r[arm]["steps"]]
            errors = [c["mean_read"]["max_relative_error"] for s in steps for c in s["candidates"]]
            errors.extend(r[arm]["greedy"]["mean_read"]["max_relative_error"] for r in part)
            result[arm] = dict(
                repeat_p_among_four=mean(s["repeat_p_among_four"] for s in steps if s["step"]),
                greedy_matches=sum(r[arm]["greedy"]["matches_d19"] for r in part),
                max_relative_error=max(errors),
                prefill_runs=sum(r[arm]["prefills"] for r in part),
            )
            print(
                f"  {arm} greedy_match={result[arm]['greedy_matches']}/{len(part)} "
                f"repeat_p_among_four={result[arm]['repeat_p_among_four']:.3%} "
                f"max_read_relative_error={result[arm]['max_relative_error']:.4g}"
            )
        for status in ("lost", "rescued", "kept", "missed"):
            pairs = [p for p in targets if p["status"] == status]
            if not pairs:
                continue
            common = [p for p in pairs if p["common_read_layers"]]
            matched_greedy = sum(p["P3"]["greedy_value_mass"] is not None for p in pairs)
            worse = [p for p in pairs if p["delta_nll"] > 0]
            evidence = Counter(f"{p['binding_count']}/{p['matched_value_read']}" for p in worse)
            stats = dict(
                n=len(pairs),
                matched=len(common),
                greedy_pairs=matched_greedy,
                nll_worse=len(worse),
                nll_worse_by_retention_and_read=dict(evidence),
            )
            for arm in POLICIES:
                stats[arm] = {}
                for k in pairs[0][arm]:
                    values = [p[arm][k] for p in pairs if p[arm][k] is not None]
                    stats[arm][k] = mean(values) if values else None
            stats["delta_nll"] = stats["D18"]["answer_nll"] - stats["P3"]["answer_nll"]
            result[status] = stats
            fields = ["first_nll", "answer_nll", "full_layers", "key_mass", "value_mass"]
            if matched_greedy:
                fields += ["greedy_key_mass", "greedy_value_mass"]
            if common:
                fields += ["common_key_mass", "common_value_mass"]
            print(
                f"  {status} n={len(pairs)} matched={len(common)} greedy_pairs={matched_greedy} "
                + " ".join(f"{k}={stats['P3'][k]:.5g}->{stats['D18'][k]:.5g}" for k in fields)
            )
            if status == "lost":
                print(f"    higher NLL: {len(worse)}/{len(pairs)}  binding count/matched value read: {dict(evidence)}")
        summary[group] = result
    return summary


def run(args, rank, world_size, build_lm):
    out = Path(args.out)
    tmp = out.with_suffix(".partial")
    path = out.with_suffix(".summary.json")
    d28b = getattr(args, "d28b_from", None)
    d26 = getattr(args, "d26_from", None)
    d22b = getattr(args, "d22b_from", None)
    if d28b:
        from unused import niah_d28b

        label, load = "D28-B", niah_d28b.select_prompts
    elif d26 or d22b:
        from unused import niah_d22b

        label, load = ("D26", load_d23) if d26 else ("D22-B", load_d19)
    else:
        label, load = "D21", select_prompts
    source_path = d28b or d26 or d22b or args.d21_from
    if Path(source_path).resolve() in {f.resolve() for f in (out, tmp, path)} or out in (tmp, path):
        raise ValueError(f"{label} must not overwrite its source or summary")
    shards = None
    if rank == 0:
        selected = load(source_path)
        print(label, Counter(r["task" if d26 or d22b else "cohort"] for r in selected), flush=True)
        # Empty ranks still participate in checkpoint and tokenizer resolution.
        shards = [(selected[0]["checkpoint"], selected[i::world_size]) for i in range(world_size)]
        out.parent.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dest = [None]
        dist.scatter_object_list(dest, shards, src=0)
        args.checkpoint, local = dest[0]
    else:
        args.checkpoint, local = shards[0]
    _, lm = build_lm(args)
    if lm._prefill_chunk() != SETTINGS["prefill_chunk"]:
        raise ValueError(f"{label} prefill chunk mismatch")
    results = []
    for i, source in enumerate(local):
        print(f"{label} rank {rank} {source.get('cohort', '')} {source['task']} #{source['index']}", flush=True)
        if d28b:
            results.append(niah_d28b.replay(lm, source, rank))
        elif d26 or d22b:
            results.append(niah_d22b.replay(lm, source, rank, i, d26=bool(d26)))
        else:
            results.append(replay(lm, source))
    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(results, gathered, dst=0)
        if rank:
            return
        results = [r for shard in gathered for r in shard]
    keyed = {r["prompt_hash"]: r for r in results}
    if len(results) != len(selected) or keyed.keys() != {r["prompt_hash"] for r in selected}:
        raise RuntimeError(f"Missing or duplicate {label} prompts")
    rows = [keyed[r["prompt_hash"]] for r in selected]
    if d26:
        for row, source in zip(rows, selected):
            row.update(prompt=source["prompt"], seed=source["seed"])
    with tmp.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(out)
    if d28b:
        summary = niah_d28b.summarize(rows)
    elif d26 or d22b:
        summary = niah_d22b.summarize(rows, label)
    else:
        summary = summarize(rows)
    if d26 or d28b:
        summary["d26_from" if d28b else "d23_from"] = str(source_path)
        summary.update(checkpoint=rows[0]["checkpoint"], beam_width=2, length_penalty=1.0, **SETTINGS)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Saved {out} and {path}")
