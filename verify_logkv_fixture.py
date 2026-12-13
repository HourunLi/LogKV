"""CPU audit of the synthetic ladder fixture in HourunLi/LogKV, Ulysses.

From the checkout root, with its test dependencies installed, run
    python verify_logkv_fixture.py
Optional: --seed 2 --case single|alternating|both --strict

Writes JSON to stdout. --strict returns 1 for a reference/capture discrepancy.
No model weights, GPU, repository edits, or network access are needed.
Tests the ladder only. Copy-pool duplicates are excluded from archived mass.
The member reconstruction assumes ordered, contiguous runs WITHIN each
assigned cluster, as in these two synthetic cases. It checks the partition
after every flush. Do not extrapolate this assumption to arbitrary eviction.
"""
import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

root = Path.cwd()
if not (root / "tests/test_log_kv_r2_ladder.py").is_file():
    raise SystemExit("Run from the LogKV checkout root (Ulysses).")
if not __debug__:
    raise SystemExit("Run without -O so the audit checks remain active.")
sys.path[:0] = [str(root), str(root / "tests")]
import test_log_kv_r2_ladder as fixture
import litgpt.log_kv_copy_pool as cp
from litgpt.log_kv_int8 import decode
from litgpt.log_kv_r2_ladder import capture_ladder_state, compare_ladder_states


def rows(cache, g):
    """Physical coordinates plus the logical owner. Only batch 0 is used."""
    top = cache.L_alloc - 1
    for c in range(cache.K_max):
        for lev in range(top):
            for s in range(int(cache.level_count[0, g, c, lev])):
                yield c, (0, g, c, lev, s)
    for slot, owner in enumerate(cache.tier_cluster[0, g].tolist()):
        if owner >= 0:
            bank, offset = divmod(slot, cache.B)
            yield owner, (0, g, bank, top, offset)


def partition(cache, g, owners):
    seen = set()
    counts = [0] * cache.K_max
    result = []
    for owner, idx in rows(cache, g):
        w = float(cache.level_w[idx])
        assert w > 0 and bool(cache.alive[0, g, owner])
        lo, hi = int(cache.level_p_lo[idx]), int(cache.level_p_hi[idx])
        members = tuple(p for p in range(lo, hi + 1) if owners[p] == owner)
        assert len(members) == w and sum(members) == int(cache.level_sum_wp[idx])
        assert members[0] == lo and members[-1] == hi and seen.isdisjoint(members)
        seen.update(members)
        counts[owner] += len(members)
        result.append((owner, idx, members))
    assert seen == set(owners) and counts == cache.n_total[0, g].tolist()
    return result


def compare_capture(cache, g, owners, parts):
    try:
        state = capture_ladder_state(cache, owners.keys(), owners, b=0, g=g)
    except ValueError as exc:
        return {"complete": False, "error": str(exc)}
    expected = Counter((c, idx[-2], p) for c, idx, p in parts)
    observed = Counter((s.cluster, s.level, s.members) for s in state.summaries)
    out = dict(mass=sum(state.masses), rows=len(state.summaries),
               complete=expected == observed and sum(state.masses) == len(owners))
    if state.summaries:
        first = state.summaries[0]
        for key, value in (("cluster", (first.cluster + 1) % cache.K_max),
                           ("level", (first.level + 1) % cache.L_alloc)):
            changed = replace(first, **{key: value})
            alt = replace(state, summaries=(changed,) + state.summaries[1:])
            out["detects_changed_" + key] = not compare_ladder_states(state, alt)["match"]
    return out


def measure(cache, parts, retained, field, ward):
    values, scales = ((cache.level_k, cache.level_k_scale),
                      (cache.level_v, cache.level_v_scale))[field]
    stats = np.zeros((3, 3), dtype=np.float64)
    for owner, idx, members in parts:
        # Singletons also have storage distortion. Include them in total SSE.
        bucket = 2 if idx[-2] == cache.L_alloc - 1 else int(len(members) > 1)
        summary = decode(values[idx], scales[idx], torch.float32).double()
        x = torch.stack([retained[p] for p in members]).double()
        mu = x.mean(0)
        stats[bucket] += [float((x - mu).square().sum()),
                          float((x - summary).square().sum()),
                          float(len(members) * (mu - summary).square().sum())]
    ideal, realized, surplus = stats.sum(0)
    np.testing.assert_allclose(ideal + surplus, realized, rtol=1e-10, atol=1e-9)
    return dict(ideal_sse=ideal, realized_sse=realized, storage_surplus=surplus,
                surplus_pct_of_ideal=100 * surplus / ideal if ideal else None,
                ward_private=ward[0], ward_shared=ward[1], ward_total=ward.sum(),
                ward_bias_pct_of_realized=100 * (ward.sum() / realized - 1) if realized else None,
                merged_private_only=dict(ideal_sse=stats[1, 0], storage_surplus=stats[1, 2]))


@torch.no_grad()
def run(seed, case):
    # Each call starts with the original fixture and fresh observers.
    n = np.zeros((2, 2), dtype=int)
    ward = np.zeros((2, 2, 2))  # group, tier, K/V
    both_gt_one = [0, 0]
    original_beta, original_tier = cp.collect_beta, cp.collect_tier_pair
    flushes = 0

    def observe(g, tier, block, indices):
        if len(indices) < 2:
            return
        w = block[2][indices].double()
        assert (w > 0).all()
        n[g, tier] += 1
        if tier == 1 and bool((w > 1).all()):
            both_gt_one[g] += 1
        # Weighted scatter about the actual inputs' ideal parent. This also
        # handles adaptive Beta's three-child case, without binary assumptions.
        for f in (0, 1):
            x = block[f][indices].double()
            mu = (x * w[:, None]).sum(0) / w.sum()
            ward[g, tier, f] += float((w * (x - mu).square().sum(-1)).sum())

    def beta(cache, block, parents, layout, cuts, lanes, lengths):
        idx, w, _, parent = cp.beta_parent_rows(block, layout, cuts)
        start = 0
        for (b, g, c), length in zip(lanes, lengths):
            assert b == 0
            end = start + int(length) // 2
            for i in range(start, end):
                children = idx[(w > 0) & (parent == i)]
                assert float(block[2][children].sum()) == float(parents[2][i])
                observe(g, 0, block, children)
            start = end
        assert start == len(parents[2])
        return original_beta(cache, block, parents, layout, cuts, lanes, lengths)

    def shared(cache, batch, group, pair):
        observe(group, 1, pair, [0, 1])
        return original_tier(cache, batch, group, pair)

    def check_flush(cache, f, rk, rv, owners):
        nonlocal flushes
        for g in range(cache.n_groups):
            partition(cache, g, owners[g])
        flushes += 1

    with (patch.object(cp, "collect_beta", beta),
          patch.object(cp, "collect_tier_pair", shared)):
        cache, rk, rv, owners, callbacks = fixture._run_fixture(
            seed=seed, interleave=case == "alternating", on_flush=check_flush
        )

    result = []
    for g in range(cache.n_groups):
        parts = partition(cache, g, owners[g])
        assert n[g, 0] > 0 and both_gt_one[g] > 0
        private = [p for _, idx, p in parts if idx[-2] < cache.L_alloc - 1]
        top = [p for _, idx, p in parts if idx[-2] == cache.L_alloc - 1]
        start, end = cache.pool_offsets[g:g+2].tolist()
        result.append(dict(
            group=g, archived=len(owners[g]), private_rows=len(private),
            private_mass=sum(map(len, private)), shared_rows=len(top),
            shared_mass=sum(map(len, top)),
            copy_slots=int(cache.alpha_valid[0, start:end].sum()),
            capture=compare_capture(cache, g, owners[g], parts),
            private_merged_parents=int(n[g, 0]), shared_merges=int(n[g, 1]),
            shared_both_masses_gt_one=both_gt_one[g],
            K=measure(cache, parts, rk[g], 0, ward[g, :, 0]),
            V=measure(cache, parts, rv[g], 1, ward[g, :, 1])))
    return dict(case=case, seed=seed, checked_flushes=flushes,
                fixture_counters=callbacks, groups=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--case", choices=("single", "alternating", "both"), default="both")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = ("single", "alternating") if args.case == "both" else (args.case,)
    runs = [run(args.seed, case) for case in cases]
    ok = all(g["capture"]["complete"] and g["capture"]["detects_changed_cluster"]
             and g["capture"]["detects_changed_level"] for r in runs for g in r["groups"])
    print(json.dumps(dict(torch=torch.__version__, capture_checks_pass=ok, runs=runs),
                     indent=2, allow_nan=False))
    return int(args.strict and not ok)


if __name__ == "__main__":
    raise SystemExit(main())

