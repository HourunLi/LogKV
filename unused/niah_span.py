"""Diagnostic-only joint retention of nearby LogKV copy candidates."""

from collections import Counter
from unittest.mock import patch

from litgpt import log_kv_copy_pool
from litgpt.log_kv_span import SPAN_WIDTH, commit_spans, form_spans
from unused.niah_retention import observe_prefill, snapshot_evidence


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
        residents = self.residents.setdefault(cache, {})
        commit_spans(cache, residents, mean_distortion=self.mean_distortion, observe=self.observe)

    def observe(self, cache, lane, incoming, fresh):
        lane = (cache, *lane)
        self.formed.update(len(span.rows) for span in incoming)
        self.admitted.update(len(span.rows) for span in fresh)
        self.record_targets(self.formed_targets, lane, incoming)
        self.record_targets(self.admitted_targets, lane, fresh)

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
            spans = self.residents.get(cache, {}).get((0, cell["group"]), ())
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
