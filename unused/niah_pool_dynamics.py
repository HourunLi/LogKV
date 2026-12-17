"""D12 host-side observations. Only the live selection is committed to the KV cache."""

from collections import Counter
from math import fsum

import numpy as np

from litgpt import alpha_log_kv as al


POLICIES = {"novelty_tok": "full", "p3": "p3", "p3_guard": "p3_guard"}


def refill_stats(trace, lengths):
    """Attribute free admissions to the preceding accepted eviction within this flush."""
    density = trace["densities"]
    totals = Counter(swaps=0, surplus_tokens=0, refilled_tokens=0, refill_value=0.,
                     room_at_next_eviction=0, marginal_value=0., applied_credit=0., immediate_delta=0.)
    discounted = totals.copy()
    active = ()
    for i, attempt in trace["attempts"].items():
        if not attempt["accepted"]:
            continue
        victims = attempt["victims"]
        size = lengths[i]
        value = density[i] * size
        if not victims:
            for counts in active:
                counts["refilled_tokens"] += size
                counts["refill_value"] += value
            continue

        # The next eviction consumes any remaining room. Do not credit the mixed
        # admission to the previous swap, or carry a claim into another flush.
        for counts in active:
            counts["room_at_next_eviction"] += attempt["room"]
        active = ()
        surplus = attempt["available"] - size
        if not surplus:
            continue
        active = (totals, discounted) if value <= attempt["cost"] else (totals,)
        for counts in active:
            counts["swaps"] += 1
            counts["surplus_tokens"] += surplus
            counts["marginal_value"] += surplus * density[victims[-1]]
            counts["applied_credit"] += attempt["cost"] - attempt["threshold"]
            counts["immediate_delta"] += value - attempt["cost"]
    for counts in (totals, discounted):
        counts["room_at_end"] = (counts["surplus_tokens"] - counts["refilled_tokens"]
                                 - counts["room_at_next_eviction"])
    return dict(refill=dict(totals), discount_only=dict(discounted))


def select(history, arm, cut, scores, budget, sink_tokens, new_positions, *, cold):
    """Use production ordering, mandatory spans and incumbent bonus for every decision."""
    trace = []
    live = al.choose_spans(cut, scores, budget, sink_tokens, diagnostics=trace, swap_policy=POLICIES[arm])
    diag = trace[0]
    sizes = cut.length_rows[0]
    starts = cut.token_rows[0][sizes.cumsum() - sizes]
    values = sizes * np.asarray(diag["densities"])

    def pool_value(selection):
        mask = np.zeros(len(cut.positions[0]), dtype=bool)
        mask[selection.keep[0]] = True
        return float(values[mask[starts]].sum())

    positions = np.asarray(live.positions[0], dtype=np.int64)
    end = int(max(new_positions))
    ends = [f["flush_end"] for f in history] + [end]
    ages = len(history) - np.searchsorted(ends, positions)
    span_ends = np.cumsum([n for n, _ in live.spans[0]], dtype=np.int64) - 1
    event = dict(flush_end=end, cold=cold, incoming_tokens=len(new_positions),
                 pool_tokens=len(positions), pool_value=pool_value(live),
                 age_tokens=np.bincount(ages, minlength=len(ends)).tolist(),
                 age_spans=np.bincount(ages[span_ends], minlength=len(ends)).tolist(),
                 **refill_stats(diag, sizes.tolist()))
    if not history:
        event["sink_tokens"] = sum(int(p < sink_tokens) for p in new_positions)
    if arm == "novelty_tok":
        event["same_state"] = {}
        for other in ("p3", "p3_guard"):
            trial = al.choose_spans(cut, scores, budget, sink_tokens, swap_policy=POLICIES[other])
            value = pool_value(trial)
            event["same_state"][other] = dict(pool_tokens=len(trial.keep[0]), pool_value=value,
                                              delta=value - event["pool_value"])
    history.append(event)
    return live


def ratio(n, d):
    return n / d if d else None


def summary(layers, budget):
    """Sum numerators and denominators across layers (or across prompts) before division."""
    final = [layer["flushes"][-1] for layer in layers]
    first = [layer["flushes"][0] for layer in layers]
    events = [f for layer in layers for f in layer["flushes"]]
    first_size = sum(f["incoming_tokens"] for f in first)
    sinks = sum(f["sink_tokens"] for f in first)

    def histogram(key):
        return [sum(f[key][i] for f in final if i < len(f[key])) for i in range(max(len(f[key]) for f in final))]

    age = histogram("age_tokens")
    kept = sum(f["age_tokens"][-1] for f in final)
    stats = dict(flushes=len(events), cold_flushes=sum(f["cold"] for f in events),
                 occupancy=sum(f["pool_tokens"] for f in events) / (budget * len(events)),
                 final_age_tokens=age, final_age_spans=histogram("age_spans"),
                 mean_age_flushes=ratio(sum(i * n for i, n in enumerate(age)), sum(age)),
                 first_tokens=first_size, first_kept=kept, sink_tokens=sinks,
                 first_retention=ratio(kept, first_size), first_non_sink_retention=ratio(kept - sinks, first_size - sinks))
    for key in ("refill", "discount_only"):
        total = Counter()
        for event in events:
            total.update(event[key])
        surplus, filled = total["surplus_tokens"], total["refilled_tokens"]
        stats[key] = dict(total, fill_rate=ratio(filled, surplus),
                          realized_density=ratio(total["refill_value"], surplus),
                          filled_density=ratio(total["refill_value"], filled),
                          marginal_density=ratio(total["marginal_value"], surplus),
                          value_ratio=ratio(total["refill_value"], total["marginal_value"]))
    if "same_state" in events[0]:
        stats["same_state"] = {}
        baseline = fsum(f["pool_value"] for f in events)
        for arm in ("p3", "p3_guard"):
            deltas = [f["same_state"][arm]["delta"] for f in events]
            delta = fsum(deltas)
            stats["same_state"][arm] = dict(
                f_value=baseline, trial_value=fsum(f["same_state"][arm]["pool_value"] for f in events),
                delta=delta, mean_delta=delta / len(deltas), relative_delta=ratio(delta, baseline),
                positive=sum(d > 0 for d in deltas), zero=deltas.count(0), negative=sum(d < 0 for d in deltas))
    return stats


def summarize(rows):
    def fmt(value, spec=".5f"):
        return format(value, spec) if value is not None else "n/a"

    print(f"D12 prefill only, prompts={len(rows)}. Age bins count tokens from newest flush to oldest.")
    for arm in POLICIES:
        stats = summary([layer for r in rows for layer in r[arm]["layers"]], rows[0]["alpha_exact_tokens"])
        print(f"{arm}: mean age={fmt(stats['mean_age_flushes'])} flushes, occupancy={stats['occupancy']:.2%}, "
              f"first kept={stats['first_kept']}/{stats['first_tokens']} "
              f"(excluding sinks {fmt(stats['first_non_sink_retention'], '.2%')})")
        print(f"  final age tokens={stats['final_age_tokens']}")
        for key in ("refill", "discount_only"):
            s = stats[key]
            if s["swaps"]:
                print(f"  {key}: swaps={s['swaps']} filled={s['refilled_tokens']}/{s['surplus_tokens']} "
                      f"({fmt(s['fill_rate'], '.2%')}) realized/marginal value="
                      f"{s['refill_value']:.3f}/{s['marginal_value']:.3f} "
                      f"per surplus slot={fmt(s['realized_density'])}/{fmt(s['marginal_density'])}")
        for trial, s in stats.get("same_state", {}).items():
            print(f"  F state, {trial} - F: mean delta={s['mean_delta']:+.5f}, "
                  f"relative delta={fmt(s['relative_delta'], '+.3%')}, "
                  f"positive/zero/negative={s['positive']}/{s['zero']}/{s['negative']}")
