"""CPU replay of the actual per-token candidates observed during baseline prefill."""

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import torch

from litgpt import log_kv_copy_pool
from unused.niah_retention import observe_prefill, snapshot_evidence

TAU = 16384
REUSE_NGRAM = 2
TRACE_VERSION = 1
POLICIES = ("A", "B", "C")
FIELDS = ("key", "value", "key_and_value")
PAIRS = (("A", "B"), ("B", "C"), ("A", "C"))


def select(positions, scores, last, quota, tie, *, time, tau):
    priority = scores * np.exp((last - time) / tau) if tau is not None else scores
    keep = np.lexsort((-tie[positions], -priority))[:quota] if len(positions) > quota else slice(None)
    return positions[keep], scores[keep], last[keep]


def replay(events, ids, quota, seed, *, prompt_hash, tau=TAU, reuse_ngram=REUSE_NGRAM):
    """Re-evaluate selection at each native commit on its committed token prefix."""
    ids = np.asarray(ids, dtype=np.int64)
    # Positions without a full n-gram have unique labels and cannot refresh.
    prefix = min(reuse_ngram - 1, len(ids))
    labels = np.arange(len(ids))
    if prefix < len(ids):
        words = np.lib.stride_tricks.sliding_window_view(ids, reuse_ngram)
        _, groups = np.unique(words, axis=0, return_inverse=True)
        labels[prefix:] = prefix + np.asarray(groups).reshape(-1)
    tie = log_kv_copy_pool.copy_token_priority(np.arange(len(ids), dtype=np.int64), seed)
    positions = {}
    stats = Counter(flushes=0, checked_layer_groups=0, candidates=0, refreshed_copies=0, b_c_different_pool_checks=0)
    empty = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32))
    for layer, flushes in events.items():
        if not flushes:
            raise RuntimeError(f"{prompt_hash}: no native prefill flush at layer {layer}")
        latest = np.zeros(len(ids), dtype=np.int32)
        states = {}
        previous = 0
        for time, lanes in flushes:
            if not previous <= time <= len(ids):
                raise RuntimeError(f"{prompt_hash}: invalid commit prefix {time} after {previous} at layer {layer}")
            np.maximum.at(latest, labels[previous:time], np.arange(previous + 1, time + 1, dtype=np.int32))
            stats["flushes"] += 1
            for group, (offered, scores, native) in enumerate(lanes):
                valid = offered >= 0
                fresh = offered[valid].astype(np.int32)
                scores = scores[valid]
                if np.any(fresh >= time) or not np.isfinite(scores).all():
                    raise RuntimeError(f"{prompt_hash}: invalid candidate at layer {layer}, group {group}, prefix {time}")
                stats["candidates"] += len(fresh)
                for policy in POLICIES:
                    old_pos, old_scores, old_last = states.get((group, policy), empty)
                    if policy == "C":
                        seen = latest[labels[old_pos]]
                        refresh = seen > previous
                        stats["refreshed_copies"] += int(refresh.sum())
                        old_last = np.where(refresh, seen, old_last)
                    states[group, policy] = select(
                        np.r_[old_pos, fresh], np.r_[old_scores, scores], np.r_[old_last, fresh + 1],
                        quota, tie, time=time, tau=None if policy == "A" else tau,
                    )
                a, b, c = (np.sort(states[group, policy][0]) for policy in POLICIES)
                expected = np.sort(native[native >= 0])
                if not np.array_equal(a, expected):
                    missing = np.setdiff1d(expected, a)[:8].tolist()
                    unexpected = np.setdiff1d(a, expected)[:8].tolist()
                    raise RuntimeError(f"{prompt_hash}: A replay differs at layer {layer}, group {group}, "
                                       f"flush {stats['flushes']}, prefix {time}: "
                                       f"missing {missing}, unexpected {unexpected}")
                stats["checked_layer_groups"] += 1
                stats["b_c_different_pool_checks"] += int(not np.array_equal(b, c))
            previous = time
        positions.update({(layer, group, policy): set(state[0].tolist())
                          for (group, policy), state in states.items()})
    if not stats["flushes"] or not stats["candidates"]:
        raise RuntimeError(f"{prompt_hash}: no native prefill candidate trace to verify")
    return positions, dict(stats)


def retention(cells, evidence, positions):
    counts = {name: Counter(dict.fromkeys(FIELDS, 0)) for name in POLICIES}
    pool_counts = {name: Counter(dict.fromkeys(FIELDS, 0)) for name in POLICIES}
    paired = {f"{a}->{b}": {field: dict(gained=0, lost=0, net=0) for field in FIELDS} for a, b in PAIRS}
    targets = {role: set(item["positions"]) for role, item in evidence.items()}
    for cell in cells:
        flags = {}
        for policy in POLICIES:
            pool = positions.get((cell["layer"], cell["group"], policy), set())
            full, pool_full = {}, {}
            for role, target in targets.items():
                native = cell[role]
                if policy == "A" and pool & target != set(native["pool"]):
                    raise RuntimeError("A replay differs from the native end-of-prefill pool")
                full[role] = target <= (set(native["recent"]) | set(native["singleton"]) | pool)
                pool_full[role] = target <= pool
            for values, totals in ((full, counts), (pool_full, pool_counts)):
                values["key_and_value"] = values["key"] and values["value"]
                totals[policy].update({field: int(value) for field, value in values.items()})
            flags[policy] = full
        for a, b in PAIRS:
            for field, delta in paired[f"{a}->{b}"].items():
                change = int(flags[b][field]) - int(flags[a][field])
                delta["gained"] += change > 0
                delta["lost"] += change < 0
                delta["net"] += change
    return dict(layer_groups=len(cells), exact=counts, pool_only=pool_counts, paired=paired)


def trace_directory(out):
    return Path(out).with_suffix(".traces")


def write_trace(path, events, ids, *, prompt_hash, quota, seed, cells, evidence):
    layout, offered, scores, native = [], [], [], []
    for layer, flushes in events.items():
        for time, lanes in flushes:
            counts = []
            for positions, values, kept in lanes:
                valid = positions >= 0
                offered.append(positions[valid].astype(np.int32))
                scores.append(values[valid])
                native.append(kept[kept >= 0].astype(np.int32))
                counts.append((len(offered[-1]), len(native[-1])))
            layout.append((layer, time, counts))
    meta = dict(version=TRACE_VERSION, prompt_hash=prompt_hash, quota=quota, seed=seed,
                layout=layout, cells=cells, evidence=evidence, layers=list(events))
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.savez_compressed(tmp, meta=json.dumps(meta), ids=np.asarray(ids, dtype=np.int32),
                                offered=np.concatenate(offered), scores=np.concatenate(scores),
                                native=np.concatenate(native))
            tmp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def replay_trace(path, *, prompt_hash, quota, seed, tau, reuse_ngram):
    with np.load(path, allow_pickle=False) as trace:
        meta = json.loads(trace["meta"].item())
        if (meta["version"], meta["prompt_hash"], meta["quota"], meta["seed"]) != (
            TRACE_VERSION, prompt_hash, quota, seed
        ):
            raise ValueError(f"{path}: trace version, prompt hash, quota or seed differs from the run")
        ids, offered, scores, native = (trace[name] for name in ("ids", "offered", "scores", "native"))
    events = {layer: [] for layer in meta["layers"]}
    start = kept_start = 0
    for layer, time, counts in meta["layout"]:
        lanes = []
        for candidates, kept in counts:
            stop, kept_stop = start + candidates, kept_start + kept
            lanes.append((offered[start:stop], scores[start:stop], native[kept_start:kept_stop]))
            start, kept_start = stop, kept_stop
        events[layer].append((time, lanes))
    if start != len(offered) or start != len(scores) or kept_start != len(native):
        raise ValueError(f"{path}: trace arrays do not match the flush layout")
    positions, stats = replay(events, ids, quota, seed, prompt_hash=prompt_hash, tau=tau, reuse_ngram=reuse_ngram)
    return dict(stats=stats, **retention(meta["cells"], meta["evidence"], positions))


@contextmanager
def pool_replay_probe(model, ids, evidence, prompt_hash, *, trace_path=None, run_replay=True):
    """Bulk copy numeric inputs and native position sets once per commit, then replay on CPU."""
    layers = {block.attn.kv_cache: i for i, block in enumerate(model.transformer.h)}
    first = next(iter(layers))
    events = {layer: [] for layer in layers.values()}
    cells = None
    result = {}
    commit = log_kv_copy_pool.commit_candidates

    def observe_commit(cache):
        if cells is not None or cache not in layers:
            return commit(cache)
        if cache.batch_size != 1 or cache.copy_pool_policy != "per_token" or cache.token_count > len(ids):
            raise RuntimeError("pool replay requires a single per_token prefill with sequential token positions")
        chunks = cache._copy_candidates
        empty = cache.alpha_pos.new_empty(0)
        candidates = []
        for group in range(cache.n_groups):
            group_chunks = chunks.get((0, group), ())
            if group_chunks:
                candidates.append((torch.cat([chunk[0] for chunk in group_chunks]).float(),
                                   torch.cat([chunk[2] for chunk in group_chunks])))
            else:
                candidates.append((empty.float(), empty.float()))
        commit(cache)
        # Positions in a 32K prompt are exact in FP32, so scores and IDs share one transfer.
        parts = []
        for group, (positions, scores) in enumerate(candidates):
            lane = cache._copy_pool_lane(0, group)
            native = cache.alpha_pos[lane].masked_fill(~cache.alpha_valid[lane], -1)
            parts.extend((positions, scores, native.float()))
        packed = torch.cat(parts).detach().cpu().numpy()
        ends = np.cumsum([part.numel() for part in parts[:-1]])
        parts = np.split(packed, ends)
        events[layers[cache]].append((cache.token_count, list(zip(parts[::3], parts[1::3], parts[2::3]))))

    def capture():
        nonlocal cells
        cells = snapshot_evidence(model, evidence)

    with patch.object(log_kv_copy_pool, "commit_candidates", observe_commit), observe_prefill(model, len(ids), capture):
        yield result
    quota, seed = first.copy_pool_tokens, first.copy_pool_seed
    if run_replay:
        positions, stats = replay(events, ids, quota, seed, prompt_hash=prompt_hash)
        result.update(stats=stats, **retention(cells, evidence, positions))
    if trace_path is not None:
        write_trace(trace_path, events, ids, prompt_hash=prompt_hash, quota=quota, seed=seed,
                    cells=cells, evidence=evidence)


def summarize(rows, *, tau=TAU, reuse_ngram=REUSE_NGRAM):
    reports = [row["pool_replay"] for row in rows]
    stats = Counter()
    for row in reports:
        stats.update(row["stats"])
    paired = {}
    for a, b in PAIRS:
        pair = f"{a}->{b}"
        paired[pair] = {
            field: {kind: sum(row["paired"][pair][field][kind] for row in reports)
                    for kind in ("gained", "lost", "net")}
            for field in FIELDS
        }
    return dict(
        tau_tokens=tau, reuse_ngram=reuse_ngram, **stats, layer_groups=sum(row["layer_groups"] for row in reports),
        **{metric: {policy: {field: sum(row[metric][policy][field] for row in reports) for field in FIELDS}
                    for policy in POLICIES} for metric in ("exact", "pool_only")},
        paired=paired,
        changed_prompts=[
            dict(prompt_hash=row["prompt_hash"], index=row["index"], exact=report["exact"], paired=report["paired"])
            for row, report in zip(rows, reports)
            if any(delta["gained"] or delta["lost"] for fields in report["paired"].values() for delta in fields.values())
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="finished ModelArts JSONL run with its sibling .traces directory")
    parser.add_argument("--tau", type=int, default=TAU, help="forgetting time constant in tokens")
    parser.add_argument("--reuse-ngram", type=int, default=REUSE_NGRAM, help="exact token n-gram used to refresh C")
    args = parser.parse_args()
    if min(args.tau, args.reuse_ngram) < 1:
        parser.error("--tau and --reuse-ngram must be positive")
    with args.run.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    rows = [row for row in records if row["kind"] == "sample"]
    hashes = {row["prompt_hash"] for row in rows}
    if (not rows or records[-1]["kind"] != "summary" or records[-1]["samples"] != len(rows)
            or len(hashes) != len(rows) or not all("pool_trace" in row for row in rows)):
        parser.error("expected a finished run with one saved trace per prompt")
    budget = records[0]
    for row in rows:
        row["pool_replay"] = replay_trace(
            args.run.parent / row["pool_trace"], prompt_hash=row["prompt_hash"],
            quota=budget["copy_pool_tokens_per_group"], seed=budget["copy_pool_seed"],
            tau=args.tau, reuse_ngram=args.reuse_ngram,
        )
    print(json.dumps(dict(samples=len(rows), **summarize(rows, tau=args.tau, reuse_ngram=args.reuse_ngram))))


if __name__ == "__main__":
    main()
