"""Anchor-ranked whole-span admission for LogKV copy slots."""

from typing import NamedTuple

import torch

from litgpt import log_kv_copy_pool

SPAN_WIDTH = 8


class Span(NamedTuple):
    positions: tuple[int, ...]  # Anchor first.
    priority: tuple[float, int]  # Native distortion and seeded tie-break.
    rows: tuple[int, ...]  # Candidate indices before admission, pool slots afterwards.


def form_spans(positions, scores, seed, resident_positions, *, mean_distortion=False):
    priorities = [(score, log_kv_copy_pool.copy_token_priority(pos, seed)) for pos, score in zip(positions, scores)]
    eligible = (i for i, pos in enumerate(positions) if pos >= 0 and pos not in resident_positions)
    ranked = sorted(eligible, key=priorities.__getitem__, reverse=True)
    available = {}
    for row in ranked:
        available.setdefault(positions[row], row)
    for row in ranked:
        anchor = positions[row]
        if available.get(anchor) != row:
            continue
        del available[anchor]
        start = anchor - 3
        members = (anchor, *(pos for pos in range(start, start + SPAN_WIDTH) if pos in available))
        rows = (row, *(available.pop(pos) for pos in members[1:]))
        priority = priorities[row]
        if mean_distortion:
            priority = (sum(scores[member] for member in rows) / len(rows), priority[1])
        yield Span(members, priority, rows)


def commit_spans(cache, residents, *, mean_distortion=False, observe=None):
    quota = cache.copy_pool_tokens
    for (batch, group), chunks in cache._copy_candidates.items():
        lane = (batch, group)
        old_spans = residents.get(lane, ())
        old_positions = {pos for span in old_spans for pos in span.positions}
        positions = torch.cat([chunk[0] for chunk in chunks])
        scores = torch.cat([chunk[2] for chunk in chunks])
        incoming = list(form_spans(positions.tolist(), scores.tolist(), cache.copy_pool_seed, old_positions,
                                   mean_distortion=mean_distortion))
        if not incoming:
            continue
        ranked = [(span, False) for span in old_spans] + [(span, True) for span in incoming]
        ranked.sort(key=lambda item: item[0].priority, reverse=True)
        kept, fresh, remaining = [], [], quota
        for span, is_fresh in ranked:
            size = len(span.rows)
            if size <= remaining:
                (fresh if is_fresh else kept).append(span)
                remaining -= size

        kept_slots = {slot for span in kept for slot in span.rows}
        free_slots = [slot for slot in range(quota) if slot not in kept_slots]
        candidate_rows = [row for span in fresh for row in span.rows]
        assigned = free_slots[:len(candidate_rows)]
        if assigned:
            device = positions.device
            slots = torch.tensor(assigned, device=device)
            rows = torch.tensor(candidate_rows, device=device)
            rows, keys, values = log_kv_copy_pool.gather_candidate_kv(chunks, rows)
            cache._store_copy_rows(batch, group, slots, positions[rows], keys, values, scores[rows])

        cleared = {slot for span in old_spans for slot in span.rows} - kept_slots - set(assigned)
        if cleared:
            cache.alpha_valid[cache._copy_pool_lane(batch, group)].index_fill_(
                0, torch.tensor(sorted(cleared), device=positions.device), False)
            cache._mid_decode_state = None

        if observe is not None:
            observe(cache, lane, incoming, fresh)
        offset = 0
        for span in fresh:
            size = len(span.rows)
            kept.append(Span(span.positions, span.priority, tuple(assigned[offset:offset + size])))
            offset += size
        residents[lane] = kept
