"""Diagnostic-only joint retention of nearby LogKV copy candidates."""

from collections import Counter
from typing import NamedTuple
from unittest.mock import patch

import torch

from litgpt import log_kv_copy_pool
from unused.niah_retention import observe_prefill, snapshot_evidence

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


class SpanPool:
    """Own span membership for one request. The existing cache owns the K/V slots."""

    def __init__(self, evidence, *, mean_distortion=False):
        self.mean_distortion = mean_distortion
        self.targets = {pos for span in evidence.values() for pos in span["positions"]}
        self.residents = {}
        self.formed_targets = {}
        self.admitted_targets = {}
        self.formed = Counter()
        self.admitted = Counter()

    def commit(self, cache):
        quota = cache.copy_pool_tokens
        for (batch, group), chunks in cache._copy_candidates.items():
            lane = (cache, batch, group)
            old_spans = self.residents.get(lane, ())
            old_positions = {pos for span in old_spans for pos in span.positions}
            positions = torch.cat([chunk[0] for chunk in chunks])
            scores = torch.cat([chunk[2] for chunk in chunks])
            incoming = list(form_spans(positions.tolist(), scores.tolist(), cache.copy_pool_seed, old_positions,
                                       mean_distortion=self.mean_distortion))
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

            # Record evidence only after deciding which spans get slots.
            self.formed.update(len(span.rows) for span in incoming)
            self.admitted.update(len(span.rows) for span in fresh)
            self.record_targets(self.formed_targets, lane, incoming)
            self.record_targets(self.admitted_targets, lane, fresh)
            offset = 0
            for span in fresh:
                size = len(span.rows)
                kept.append(Span(span.positions, span.priority, tuple(assigned[offset:offset + size])))
                offset += size
            self.residents[lane] = kept

    def record_targets(self, history, lane, spans):
        anchors, neighbors = history.setdefault(lane, (set(), set()))
        for span in spans:
            if len(span.rows) > 1:
                anchors.update(self.targets.intersection(span.positions[:1]))
                neighbors.update(self.targets.intersection(span.positions[1:]))

    def prefill_report(self, model, evidence):
        cells = snapshot_evidence(model, evidence)
        resident_sizes = Counter()
        for cell in cells:
            cache = model.transformer.h[cell["layer"]].attn.kv_cache
            lane = (cache, 0, cell["group"])
            spans = self.residents.get(lane, ())
            resident_sizes.update(len(span.rows) for span in spans)
            resident_anchors = {span.positions[0] for span in spans if len(span.rows) > 1}
            resident_neighbors = {pos for span in spans if len(span.rows) > 1 for pos in span.positions[1:]}
            for role in evidence:
                state = cell[role]
                pool = set(state["pool"])
                positions = set(evidence[role]["positions"])
                for stage, history in (("formed", self.formed_targets), ("admitted", self.admitted_targets)):
                    anchors, neighbors = history.get(lane, (set(), set()))
                    state[f"multi_member_{stage}"] = dict(anchor=sorted(anchors & positions),
                                                          neighbor=sorted(neighbors & positions))
                state["multi_member_resident"] = dict(anchor=sorted(resident_anchors & pool),
                                                      neighbor=sorted(resident_neighbors & pool))
        return dict(cells=cells, formed_by_size=dict(self.formed), admitted_by_size=dict(self.admitted),
                    resident_by_size=dict(resident_sizes))


def generate_with_spans(lm, request, prompt_length, evidence, *, mean_distortion=False):
    pool = SpanPool(evidence, mean_distortion=mean_distortion)
    prefill = {}

    def capture():
        prefill.update(pool.prefill_report(lm.model, evidence))

    with patch.object(log_kv_copy_pool, "commit_candidates", pool.commit), observe_prefill(
        lm.model, prompt_length, capture
    ):
        output, = lm.generate_until([request])
    return output, prefill
