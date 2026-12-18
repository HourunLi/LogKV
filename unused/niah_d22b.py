"""Paired greedy and width-two decoding on D19 prompts (D22-B) or fresh prompts (D23)."""

from __future__ import annotations

import time
from copy import deepcopy
from statistics import mean, median

import torch

from unused.niah_d19 import POLICIES, TASKS, score_generation, select_arm
from unused.niah_d21 import SETTINGS, mark, rewind


def greedy(lm, first, pos, limit):
    logits = first
    ids = []
    for step in range(limit):
        token = logits.argmax().view(1)
        ids.append(token.item())
        if ids[-1] == lm.tokenizer.eos_id or step + 1 == limit:
            break
        logits = lm._forward(token, pos + step, 0)[0, -1]
    return dict(token_ids=ids, forwards=len(ids) - 1)


def beam_search(first, eos, limit, advance):
    """Expand by cumulative log probability. Finalize by its mean over generated tokens (including EOS)."""
    live = [([], 0.0)]
    logits = [first]
    finished = []
    forwards = 0
    for step in range(limit):
        logp = torch.stack(logits).float().log_softmax(-1)
        scores = logp + logp.new_tensor([score for _, score in live])[:, None]
        # Two EOS candidates can occupy the top two ranks. Keep enough non-EOS continuations.
        values, indices = scores.flatten().topk(min(4, scores.numel()))
        children, continuing = [], []
        for rank, (score, index) in enumerate(zip(values.tolist(), indices.tolist())):
            parent, token = divmod(index, scores.size(1))
            ids = live[parent][0] + [token]
            if token == eos or step + 1 == limit:
                if rank < 2:
                    finished.append(dict(token_ids=ids, logprob=score, mean_logprob=score / len(ids)))
            else:
                children.append((parent, token))
                continuing.append((ids, score))
                if len(children) == 2:
                    break
        finished.sort(key=lambda x: x["mean_logprob"], reverse=True)
        del finished[2:]
        # Even a suffix of probability one cannot beat this bound at the length cap.
        if not children or (len(finished) == 2 and continuing[0][1] / limit <= finished[-1]["mean_logprob"]):
            break
        live = continuing
        logits = advance(children)
        forwards += len(children)
    return dict(finished[0], runner_up=finished[1], forwards=forwards)


def _tail(c, start):
    end = c.recent_count
    return (
        c.recent_k[:, :, start:end],
        c.recent_k_raw[:, :, start:end],
        c.recent_v[:, :, start:end],
        c.recent_pos[:, start:end],
    )


def _fork(c):
    """A real flush mutates both ladder and pool. Share only RoPE, dropping transient workspaces/events."""
    memo = {id(c.cos_cache): c.cos_cache, id(c.sin_cache): c.sin_cache}
    for name in ("_mid_decode_state", "_alpha_prefetch", "_route_ready"):
        value = getattr(c, name, None)
        if value is not None:
            memo[id(value)] = None
    return deepcopy(c, memo)


class BeamCache:
    """Run batch-one LogKV on two paths, saving only the mutable Recent suffix between steps."""

    def __init__(self, lm, pos):
        self.lm = lm
        self.pos = pos
        self.layers = [b.attn for b in lm.model.transformer.h]
        self.original = [a.kv_cache for a in self.layers]
        self.committed = self.original[0].token_count  # odd prompts can have one pending token
        self.states = [self.capture()]

    def capture(self):
        state = []
        for a in self.layers:
            c = a.kv_cache
            n = c.recent_count
            start = max(0, n - (c.token_count - self.committed))
            data = tuple(t.clone() for t in _tail(c, start)) if n > start else ()
            state.append(
                (
                    c,
                    a._log_kv_pending,
                    c.token_count,
                    n,
                    start,
                    data,
                    c._recent_pos_host[0][start:n],
                    c._recent_span_ends[0][start:n],
                )
            )
        return state

    def restore(self, state):
        for a, (c, pending, total, n, start, data, positions, ends) in zip(self.layers, state):
            if a.kv_cache is not c:
                a.kv_cache = c
            a._log_kv_pending = pending
            c.token_count, c.recent_count = total, n
            c._mid_decode_state = None
            if data:
                for dst, src in zip(_tail(c, start), data):
                    dst.copy_(src)
                c._recent_pos_host[0][start:n] = positions
                c._recent_span_ends[0][start:n] = ends

    def __call__(self, children):
        parents = [self.states[i] for i, _ in children]
        c, pending, _, n = parents[0][0][:4]
        # All paths have equal length. Fork before either sibling can compact a shared prefix.
        if len(parents) == 2 and c is parents[1][0][0] and pending is not None and n + 2 > c.recent_size:
            parents[1] = [(_fork(layer[0]), *layer[1:]) for layer in parents[1]]
        logits = []
        self.states = []
        for parent, (_, token) in zip(parents, children):
            self.restore(parent)
            x = torch.tensor([token], device=self.lm._device)
            logits.append(self.lm._forward(x, self.pos, 0)[0, -1])
            self.states.append(self.capture())
        self.pos += 1
        return logits


def beam2(lm, first, pos, limit):
    branches = BeamCache(lm, pos)
    try:
        return beam_search(first, lm.tokenizer.eos_id, limit, branches)
    finally:
        # Rewind/reset must see the original buffers, including any real flush.
        for a, c in zip(branches.layers, branches.original):
            a.kv_cache = c


def measure(device, fn, *args):
    cuda = device.type == "cuda"
    start_bytes = peak = None
    if cuda:
        torch.cuda.synchronize(device)
        start_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = fn(*args)
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if cuda:
        peak = torch.cuda.max_memory_allocated(device)
    return result, dict(
        time_s=elapsed, start_bytes=start_bytes, peak_bytes=peak, extra_bytes=peak - start_bytes if cuda else None
    )


DECODERS = {"greedy": greedy, "beam2": beam2}


def run_arm(lm, ids, source, arm, order):
    n = len(ids)
    blocks = lm.model.transformer.h
    result = dict(swap_policy=POLICIES[arm], prefills=[])
    first = None
    try:
        for i, name in enumerate(order):
            if first is None:
                select_arm(lm, arm)
                if any(
                    getattr(lm.model, f"log_kv_{s}_stream", None) is not None for s in ("cue", "literal", "surprisal")
                ):
                    raise ValueError("D22-B/D23 require the D19 settings without stateful scoring streams")
                first, prefill = measure(ids.device, lm._forward, ids, 0, n - 1)
                marks = mark(blocks)
                result["prefills"].append(prefill)
            out, cost = measure(ids.device, DECODERS[name], lm, first[0, -1], n, source["max_new"])
            # Decode and score only after the model has selected its single winning sequence.
            tokens = out["token_ids"]
            text = lm.tokenizer.decode(ids.new_tensor(tokens))
            if name == "beam2":
                second = out["runner_up"]
                second["generated"] = lm.tokenizer.decode(ids.new_tensor(second["token_ids"]))
            elif arm in source:
                out["matches_d19"] = text == source[arm]["generated"] and len(tokens) == source[arm]["generated_tokens"]
            result[name] = dict(
                out,
                **score_generation(text, source["target"]),
                generated_tokens=len(tokens),
                ended_eos=tokens[-1] == lm.tokenizer.eos_id,
                at_limit=len(tokens) == source["max_new"],
                decode=cost,
                prefill_index=len(result["prefills"]) - 1,
            )
            if i == 0 and not rewind(blocks, marks):
                first = marks = None
    finally:
        lm._reset_eval_cache()
    return result


@torch.inference_mode()
def replay(lm, source, rank, local_index, *, fresh=False):
    ids = lm.tokenizer.encode(source["prompt"]).to(lm._device)
    if fresh:
        if not 0.9 * source["length"] <= len(ids) <= source["length"]:
            raise ValueError(f"Unexpected D23 prompt length {len(ids)}: {source['prompt_hash']}")
        source = dict(source, tokens=len(ids))
    if len(ids) != source["tokens"] or len(ids) + source["max_new"] > lm.model.max_seq_length:
        raise ValueError(f"Token count mismatch or prompt would be truncated: {source['prompt_hash']}")
    if local_index == 0 and ids.is_cuda:
        # Warm the model and search kernels outside the measurements.
        select_arm(lm, "P3")
        chunk = ids[: lm._prefill_chunk() - 8]
        first = lm._forward(chunk, 0, len(chunk) - 1)[0, -1]
        beam2(lm, first, len(chunk), 4)
        del first
        lm._reset_eval_cache()

    row = {k: source[k] for k in (*SETTINGS, "task", "index", "prompt_hash", "tokens", "target")}
    # Balance both orders within a GPU and across GPUs. Each prompt stays on a single GPU.
    order = list(POLICIES)
    if (local_index + rank) % 2:
        order.reverse()
    row.update(rank=rank, checkpoint=str(lm.checkpoint_dir), order=order, beam_width=2, length_penalty=1.0)
    for arm in order:
        decoders = list(DECODERS)
        if (local_index // 2 + rank // 2 + (arm == "D18")) % 2:
            decoders.reverse()
        row[arm] = run_arm(lm, ids, source, arm, decoders)
        row[arm]["order"] = decoders
        a, b = row[arm]["greedy"], row[arm]["beam2"]
        before, after = set(a["hits"]), set(b["hits"])
        row[arm]["beam_vs_greedy"] = dict(
            rescued=sorted(after - before),
            regressed=sorted(before - after),
            net=len(after) - len(before),
            decode_delta_s=b["decode"]["time_s"] - a["decode"]["time_s"],
            peak_delta_bytes=b["decode"]["peak_bytes"] - a["decode"]["peak_bytes"] if ids.is_cuda else None,
        )
        check = "" if fresh else f" greedy_matches_d19={a['matches_d19']}"
        print(
            f"  rank {rank} {source['task']} #{source['index']} {arm} greedy -> beam2 "
            f"hits={len(a['hits'])}->{len(b['hits'])} decode={a['decode']['time_s']:.3f}->{b['decode']['time_s']:.3f}s{check}",
            flush=True,
        )
    return row


def _metrics(group, arm, name):
    outputs = [r[arm][name] for r in group]
    prefills = [r[arm]["prefills"][out["prefill_index"]] for r, out in zip(group, outputs)]
    hits = [len(o["hits"]) for o in outputs]
    times = [o["decode"]["time_s"] for o in outputs]
    peaks = [o["decode"]["peak_bytes"] for o in outputs]
    gpu = peaks[0] is not None
    result = dict(
        hits=sum(hits),
        recall=sum(hits) / (4 * len(group)),
        hits_0_to_4=[hits.count(i) for i in range(5)],
        at_least_two=sum(n >= 2 for n in hits) / len(group),
        at_least_three=sum(n >= 3 for n in hits) / len(group),
        all_four=hits.count(4) / len(group),
        mean_prefill_s=mean(p["time_s"] for p in prefills),
        mean_decode_s=mean(times),
        median_decode_s=median(times),
        mean_decode_peak_bytes=mean(peaks) if gpu else None,
        max_decode_peak_bytes=max(peaks) if gpu else None,
        mean_decode_extra_bytes=mean(o["decode"]["extra_bytes"] for o in outputs) if gpu else None,
        max_total_peak_bytes=max(max(peaks), max(p["peak_bytes"] for p in prefills)) if gpu else None,
        **{
            k: sum(o[k] for o in outputs)
            for k in (
                "wrong_numbers",
                "wrong_7digit",
                "repeats",
                "ended_eos",
                "at_limit",
                "generated_tokens",
                "forwards",
            )
        },
    )
    if "matches_d19" in outputs[0]:
        result["d19_mismatches"] = [[r["task"], r["index"]] for r, o in zip(group, outputs) if not o["matches_d19"]]
    return result


def _compare(group, before, after):
    a, b = before
    c, d = after
    pairs = [(r[a][b], r[c][d]) for r in group]
    hits = [(set(x["hits"]), set(y["hits"])) for x, y in pairs]
    rescued = sum(len(y - x) for x, y in hits)
    regressed = sum(len(x - y) for x, y in hits)
    dt = [y["decode"]["time_s"] - x["decode"]["time_s"] for x, y in pairs]

    def memory_deltas(key):
        return [y["decode"][key] - x["decode"][key] for x, y in pairs if x["decode"][key] is not None]

    peaks = memory_deltas("peak_bytes")
    extra = memory_deltas("extra_bytes")
    return dict(
        rescued=rescued,
        regressed=regressed,
        net=rescued - regressed,
        improved=sum(len(y) > len(x) for x, y in hits),
        tied=sum(len(y) == len(x) for x, y in hits),
        worse=sum(len(y) < len(x) for x, y in hits),
        all_four_gained=sum(len(y) == 4 > len(x) for x, y in hits),
        all_four_lost=sum(len(x) == 4 > len(y) for x, y in hits),
        mean_decode_delta_s=mean(dt),
        median_decode_delta_s=median(dt),
        decode_change=sum(dt) / sum(x["decode"]["time_s"] for x, _ in pairs),
        mean_decode_peak_delta_bytes=mean(peaks) if peaks else None,
        max_decode_peak_delta_bytes=max(peaks, default=None),
        mean_decode_extra_delta_bytes=mean(extra) if extra else None,
        max_decode_extra_delta_bytes=max(extra, default=None),
    )


def summarize(rows, experiment="D22-B"):
    summary = {}
    for task in (*TASKS, "all"):
        group = [r for r in rows if task == "all" or r["task"] == task]
        result = dict(prompts=len(group), targets=4 * len(group))
        summary[task] = result
        print(f"{experiment} {task} n={len(group)}")
        for arm in POLICIES:
            for name in DECODERS:
                label = f"{arm}_{name}"
                m = result[label] = _metrics(group, arm, name)
                print(
                    f"  {label} hits={m['hits']}/{result['targets']} recall={m['recall']:.2%} "
                    f"0-4={m['hits_0_to_4']} full={m['all_four']:.2%} "
                    f"wrong7={m['wrong_7digit']} wrong={m['wrong_numbers']} repeats={m['repeats']} "
                    f"mean prefill={m['mean_prefill_s']:.3f}s decode={m['mean_decode_s']:.3f}s"
                )
                if m.get("d19_mismatches"):
                    print(f"  WARNING {label} differs from D19 on {len(m['d19_mismatches'])} prompts. See summary.")
        pairs = [((p, "greedy"), (p, "beam2")) for p in POLICIES] + [(("P3", d), ("D18", d)) for d in DECODERS]
        for left, right in pairs:
            key = "_".join(left) + "_to_" + "_".join(right)
            s = result[key] = _compare(group, left, right)
            mem = s["mean_decode_peak_delta_bytes"]
            peak = f"{mem / 2**20:+.1f} MiB" if mem is not None else "n/a"
            extra = s["mean_decode_extra_delta_bytes"]
            workspace = f"{extra / 2**20:+.1f} MiB" if extra is not None else "n/a"
            print(
                f"  {key} rescued={s['rescued']} regressed={s['regressed']} net={s['net']:+d} "
                f"full +{s['all_four_gained']}/-{s['all_four_lost']} mean decode delta={s['mean_decode_delta_s']:+.3f}s "
                f"({s['decode_change']:+.1%}) mean decode peak delta={peak} above-start delta={workspace}"
            )
    return summary
