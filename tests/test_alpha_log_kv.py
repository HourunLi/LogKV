"""Whole-span ownership, delayed archival, fused packing and replay invariants."""
from copy import deepcopy
from unittest.mock import patch
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing

from litgpt.alpha_log_kv import select_spans
from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache, LogKVStreamTrainingAttention, log_kv_chunk_attention
from litgpt.log_kv_checkpoint import enable_logkv_checkpoint_replay
from litgpt.log_kv_pack import pack_mid_kv
from litgpt.model import GPT, Block


ROUTES = ["attach", "unified"]


def cache_for(device="cpu", dtype=torch.float32, route="attach", **overrides):
    args = dict(B=8, recent_size=8, semantic_clusters=True, cluster_k_max=4,
                semantic_unified_route=route == "unified", semantic_merge_passes=1, semantic_anchor_mode="mid", allocate_second_order=False,
                semantic_replay_updates=True, semantic_flush_granularity=8,
                cos_cache=torch.ones(128, 8, device=device), sin_cache=torch.zeros(128, 8, device=device),
                rope_n_elem=8, alpha_exact_tokens=8, alpha_span_max_tokens=4)
    args.update(overrides)
    return LogStructuredKVCache((2, 2, 128, 8), (2, 2, 128, 8), device=device, dtype=dtype, **args)


def boundaries(n):
    return [[i % 3 == 2 for i in range(n)], [i % 4 == 3 for i in range(n)]]


def test_tokenizer_boundary_table_keeps_identifier_hyphens_and_colons():
    from litgpt.tokenizer import Tokenizer
    texts = ["abc", "-", ":", ".", "; ", "。”,", "。\"", "\n  ", "?", "<eos>"]
    tokenizer = Tokenizer.__new__(Tokenizer)
    tokenizer.backend, tokenizer.eos_id = "huggingface", 9
    tokenizer.processor = SimpleNamespace(get_vocab_size=lambda **_: len(texts), decode=lambda ids: texts[ids[0]])
    assert tokenizer.alpha_span_boundary_ids == (3, 4, 6, 7, 8, 9)


def _token_loop_runs(new_pos, ends, pending, pending_pos, max_span):
    """The per-token span rule that `_new_runs` vectorizes."""
    current, out, pending_closed = list(range(-pending, 0)), [], False
    last = pending_pos
    for j, (pos, end) in enumerate(zip(new_pos, ends)):
        if current and pos != last + 1:
            if current[0] < 0 and current[-1] < 0:
                pending_closed = True
            else:
                out.append((max(current[0], 0), current[-1] + 1, True))
            current = []
        current.append(j)
        last = pos
        if end or len(current) == max_span:
            out.append((max(current[0], 0), current[-1] + 1, True))
            current = []
    if current and current[-1] >= 0:
        out.append((max(current[0], 0), current[-1] + 1, False))
    return pending_closed, out


def test_vectorized_span_runs_match_token_loop():
    from litgpt.alpha_log_kv import _new_runs

    generator = torch.Generator().manual_seed(11)
    for _ in range(400):
        count, max_span = int(torch.randint(0, 30, (), generator=generator)), int(torch.randint(1, 6, (), generator=generator))
        pending = int(torch.randint(0, max_span + 2, (), generator=generator))
        steps = 1 + (torch.rand(count, generator=generator) < .1).long() * torch.randint(1, 4, (count,), generator=generator)
        new_pos = (100 + steps.cumsum(0)).tolist()
        ends = (torch.rand(count, generator=generator) < .2).tolist()
        pending_pos = new_pos[0] - int(torch.randint(1, 3, (), generator=generator)) if count else 0
        closed, starts, stops, done = _new_runs(new_pos, ends, pending, pending_pos, max_span)
        assert (closed, list(zip(starts.tolist(), stops.tolist(), done.tolist()))) == \
            _token_loop_runs(new_pos, ends, pending, pending_pos, max_span)


def _span_loop_cut(old_spans, old_positions, new_positions, ends, old_width, max_span):
    """The per-span candidate loop `cut_spans` vectorizes: (ranges, old, closed) per span."""
    from litgpt.alpha_log_kv import _new_runs

    rows = []
    for spans, old_pos, new_pos, boundaries in zip(old_spans, old_positions, new_positions, ends):
        row, offset, pending = [], 0, None
        for length, closed in spans:
            if closed:
                row.append(([(offset, offset + length)], True, True))
            else:
                pending = (offset, offset + length)
            offset += length
        all_pos = [*old_pos, *[0] * (old_width - len(old_pos)), *new_pos]
        pending_len = 0 if pending is None else pending[1] - pending[0]
        pending_closed, starts, stops, closed = _new_runs(
            new_pos, boundaries, pending_len, all_pos[pending[1] - 1] if pending_len else 0, max_span)
        if pending_closed:
            row.append(([pending], False, True))
        for i, (start, stop, done) in enumerate(zip(starts.tolist(), stops.tolist(), closed.tolist())):
            ranges = [(start + old_width, stop + old_width)]
            if not i and pending_len and not pending_closed:
                ranges.insert(0, pending)
            row.append((ranges, False, done))
        if pending_len and not pending_closed and not len(starts):
            row.append(([pending], False, False))
        rows.append((row, all_pos))
    return rows


def test_vectorized_span_cut_matches_span_loop():
    from litgpt.alpha_log_kv import choose_spans, cut_spans

    generator = torch.Generator().manual_seed(12)
    randint = lambda low, high: int(torch.randint(low, high, (), generator=generator))
    for _ in range(300):
        max_span, count = randint(1, 8), randint(0, 16)
        old_spans, old_positions, ends = [], [], []
        for _ in range(randint(1, 4)):
            # Random closed flags, including an unfinished span before the last.
            spans = [(randint(0, max_span + 2), bool(randint(0, 4))) for _ in range(randint(0, 6))]
            old_spans.append(spans)
            old_positions.append(list(range(sum(n for n, _ in spans))))
            ends.append((torch.rand(count, generator=generator) < .3).tolist())
        steps = 1 + (torch.rand(count, generator=generator) < .15).long() * torch.randint(1, 4, (count,), generator=generator)
        new_positions = [(100 + steps.cumsum(0)).tolist()] * len(old_spans)
        width = max(map(len, old_positions))
        cut = cut_spans(old_spans, old_positions, new_positions, ends, width, max_span)
        rows = _span_loop_cut(old_spans, old_positions, new_positions, ends, width, max_span)
        if not any(row for row, _ in rows):
            assert cut is None
            continue
        for b, (row, all_pos) in enumerate(rows):
            assert cut.positions[b].tolist() == all_pos
            assert cut.token_rows[b].tolist() == [t for ranges, _, _ in row for a, z in ranges for t in range(a, z)]
            assert cut.length_rows[b].tolist() == [sum(z - a for a, z in ranges) for ranges, _, _ in row]
            assert cut.old_rows[b].tolist() == [old for _, old, _ in row]
            assert cut.closed_rows[b].tolist() == [closed for _, _, closed in row]
        scores = torch.rand(sum(len(row) for row, _ in rows), generator=generator).tolist()
        selection = choose_spans(cut, scores, randint(0, 12))
        for b, (archive, positions) in enumerate(zip(selection.archive, selection.archive_positions)):
            assert positions.tolist() == [cut.positions[b][t] for t in archive]


def test_spans_are_whole_and_pending_crosses_flush_and_cap():
    k = torch.randn(1, 2, 7, 8)
    result = select_spans(k, k, [[(2, False)]], [[0, 1]], [[2, 3, 4, 5, 6]],
                          [[False, True, False, False, False]], 2, 7, 4)
    assert result.keep == [list(range(7))]
    assert result.spans == [[(4, True), (3, False)]]
    assert result.archive == [[]]
    # Completed old spans cannot be partially evicted to fill a small hole.
    k[:, :, :4] = 1.
    result = select_spans(k, k, [[(4, True)]], [[0, 1, 2, 3]], [[4, 5, 6]],
                          [[False, False, True]], 4, 4, 4)
    assert result.keep == [[4, 5, 6]]
    assert result.archive == [[0, 1, 2, 3]]


def test_predict_key_admission_changes_selection_without_a_needle():
    from unused.niah_needle_trace import Tracer

    keys = torch.tensor([[[[1., 0.], [1., 0.], [1., 0.], [1., 0.], [-1., 0.], [1., 0.]]]])
    candidates = (keys, keys, [[]], [[]], [list(range(6))], [[True] * 6], 0, 2, 1)
    tracer = Tracer("none", admission_ab=True)
    tracer.admission_score = "predict_key"
    assert select_spans(*candidates, sink_tokens=1).keep == [[0, 1]]
    assert tracer.select(*candidates, sink_tokens=1).keep == [[0, 4]]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_novelty_tok_matches_d7_with_ragged_spans_and_partially_live_groups(device):
    from litgpt.alpha_log_kv import cut_spans, score_spans
    from unused.niah_needle_trace import _novelty_tok_scores

    torch.manual_seed(42)
    k = torch.randn(4, 8, 144, 128, device=device, dtype=torch.bfloat16)
    centers = torch.randn(4, 8, 24, 128, device=device)
    live = torch.zeros(4, 8, 24, device=device, dtype=torch.bool)
    live[1, 5, :3] = True
    live[2, :6, :7] = True
    positions = [list(range(8, n)) for n in (144, 80, 144, 8)]
    ends = [[i in (8, 22, 30, 49, 113, 141) for i in row] for row in positions]
    cut = cut_spans([[(3, True)]] * 3 + [[]], [[0, 1, 2]] * 3 + [[]], positions, ends, 8, 64)
    actual = score_spans(k, k, cut, centroids=centers, centroid_valid=live, alpha_score="novelty_tok")
    expected = []
    for b in range(3):
        x = k[b][:, cut.token_rows[b]].float()
        lengths = cut.length_rows[b].tolist()
        ref = _novelty_tok_scores(x, lengths, centers[b:b+1], live[b:b+1])
        expected.append(x.new_zeros(len(lengths)) if ref is None else ref)
    torch.testing.assert_close(actual, torch.cat(expected))


@pytest.mark.parametrize("conflict", [dict(alpha_hybrid=True), dict(gamma_cue_tokens=4),
                                     dict(alpha_exact_tokens=0), dict(retention_head=True)])
def test_novelty_tok_rejects_nonstandard_selection(conflict):
    with pytest.raises(ValueError, match="novelty_tok"):
        cache_for(alpha_score="novelty_tok", **conflict)


def test_alpha_swap_policy_requires_novelty_and_a_known_policy():
    with pytest.raises(ValueError, match="novelty_tok"):
        cache_for(alpha_swap_policy="p3")
    with pytest.raises(ValueError, match="unknown alpha_swap_policy"):
        cache_for(alpha_score="novelty_tok", alpha_swap_policy="invalid")


@pytest.mark.parametrize("policy,study", [("full", None), ("p3", "D9"), ("p3_guard", "D11")])
@torch.inference_mode()
def test_novelty_tok_prefill_and_generation_match_diagnostic(monkeypatch, policy, study):
    from unused import niah_needle_trace as trace

    torch.manual_seed(127)
    cfg = Config(block_size=96, n_layer=2, n_embd=64, n_head=2, head_size=128, n_query_groups=2,
                 vocab_size=41, padding_multiple=1, rotary_percentage=1.)
    model = GPT(cfg).eval()
    model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
    prompt = torch.randint(41, (1, 62))

    def run(score, tracer=None, swap_policy="full"):
        model.set_log_kv_cache(batch_size=1, B=128, recent_size=8, prefill_block=8, second_order_scale=0.,
                               semantic_clusters=True, cluster_k_max=4, semantic_flush_granularity=8,
                               semantic_anchor_mode="post_rope_mean", alpha_exact_tokens=8, alpha_span_max_tokens=4,
                               budget_mode="direct_int8", storage_bits=8, shared_tier=True, B_prime=4,
                               gamma_level_slack=0, gamma_level0_reinsert=True, gamma_top_merge="lightest",
                               beta_novelty=True, beta_adaptive_merge=True, alpha_score=score,
                               alpha_swap_policy=swap_policy)
        if tracer is not None:
            tracer.install(model)
        x = prompt
        generated, pools = [], []
        start = 0
        for _ in range(6):
            logits = model(x, input_pos=torch.arange(start, start + x.size(1)))
            start += x.size(1)
            x = logits[:, -1].argmax(-1, keepdim=True)
            generated.append(x.item())
            pools.append([deepcopy(block.attn.kv_cache._alpha_positions) for block in model.transformer.h])
        return generated, pools

    tracer = trace.Tracer("none", admission_ab=True)
    tracer.f_study = study
    tracer.admission_score = policy if study else "novelty_tok"
    # Isolate the diagnostic's class-wide hooks from the production runs.
    with monkeypatch.context() as mp:
        mp.setattr(trace, "_ACTIVE", [None])
        mp.setattr(trace.al, "select_spans", select_spans)
        mp.setattr(LogStructuredKVCache, "_niah_trace_installed", False, raising=False)
        for name in ("_alpha_route_flush", "_alpha_prefetch_scores"):
            mp.setattr(LogStructuredKVCache, name, getattr(LogStructuredKVCache, name))
        reference = run("novelty_tok" if study else "cache", tracer)
    # P equals the flush size, so the first block fits without creating centers.
    if not study:
        assert tracer.cold_flushes == 2 * cfg.n_layer
        assert run("cache")[1] != reference[1]
    assert run("novelty_tok", swap_policy=policy) == reference
    with patch.object(LogStructuredKVCache, "_alpha_prefetch_on_cpu", True):
        assert run("novelty_tok", swap_policy=policy) == reference


def test_hybrid_order_scores_match_the_diagnostic_across_ema_blocks():
    import numpy as np

    from litgpt.alpha_log_kv import SpanCut, predict_key_order_scores
    from unused.niah_needle_trace import _predict_key_span_scores

    generator = torch.Generator().manual_seed(17)
    keys = torch.randn(1, 4, 323, 16, generator=generator)
    lengths = np.array([1, 4, 63, 64, 64, 64, 63])
    positions = torch.randperm(323, generator=generator).numpy()
    cut = SpanCut([positions], [np.arange(323)], [lengths], [np.zeros(len(lengths), dtype=bool)],
                  [np.ones(len(lengths), dtype=bool)])
    expected = _predict_key_span_scores(keys[0], positions, lengths.tolist())
    actual = predict_key_order_scores(keys, cut)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)


def test_hybrid_ab_trace_accepts_cache_selector_keyword(monkeypatch):
    from unused import niah_needle_trace as trace

    cache_type = type("Cache", (), {"_alpha_route_flush": lambda *args, **kwargs: None})
    monkeypatch.setattr(trace, "LogStructuredKVCache", cache_type)
    monkeypatch.setattr(trace, "_ACTIVE", [None])
    monkeypatch.setattr(trace.al, "select_spans", select_spans)
    monkeypatch.setattr(trace.al, "score_spans", lambda *args, **kwargs: torch.full((2,), 0.5))
    tracer = trace.Tracer("none", admission_ab=True)
    tracer.install(SimpleNamespace(transformer=SimpleNamespace(h=[])))

    keys = torch.tensor([[[[1., 0.], [-1., 0.]]]])
    candidates = (keys, keys, [[]], [[]], [[0, 1]], [[True, True]], 0, 1, 1)
    assert trace.al.select_spans(*candidates, hybrid=True).keep == [[0]]
    tracer.admission_score = "hybrid"
    assert trace.al.select_spans(*candidates, hybrid=False).keep == [[1]]
    assert tracer.selection_flushes == 2

    tracer.admission_ab = False
    tracer.admission_score = "cache"
    assert trace.al.select_spans(*candidates, hybrid=True).keep == [[1]]


def test_answer_replay_matches_prompt_hash_and_distinguishes_token_losses():
    from hashlib import sha256

    from unused.niah_needle_trace import classify_answer_loss, match_replay_prompts

    prompt = "Example answer prefix"
    original = dict(index=7, prompt_hash=sha256(prompt.encode()).hexdigest(), target=["7"],
                    cache={"correct": True, "value_full_layers": [2, 4, 5]},
                    predict_key={"correct": True, "value_full_layers": [2, 6]})
    only_accuracy_loss = dict(index=8, prompt_hash="not archived",
                              cache={"correct": True, "value_full_layers": [2]},
                              predict_key={"correct": False, "value_full_layers": [2]})
    wrong = dict(index=7, prompt="Different prompt")
    with pytest.raises(ValueError, match=r"did not match for samples \[7\]"):
        match_replay_prompts([original], [wrong])
    same = dict(index=12, input="Example answer", gen_prefix="prefix")
    replay, = match_replay_prompts([original, only_accuracy_loss], [wrong, same])
    assert replay["prompt"] == prompt
    assert replay["lost_layers"] == [4, 5]

    events = [dict(flush_end=15, offered=[10, 11], pool_before=[], pool_after=[11]),
              dict(flush_end=23, offered=[], pool_before=[11], pool_after=[])]
    first = classify_answer_loss(4, [10], events)
    evicted = classify_answer_loss(5, [11], events)
    assert first["losses"] == [dict(position=10, reason="never_admitted", flush_end=15)]
    assert evicted["losses"] == [dict(position=11, reason="evicted", flush_end=23)]
    timeline = [dict(index=7, prompt_hash=original["prompt_hash"], layers=[first, evicted])]
    replay, = match_replay_prompts([original], [same], timeline)
    assert replay["lost_layers"] == [4]
    assert replay["first_admission"] == {4: first["losses"]}
    timeline[0]["prompt_hash"] = "wrong"
    with pytest.raises(ValueError, match="timeline prompt hash or lost layers do not match"):
        match_replay_prompts([original], [same], timeline)


def test_cache_gain_replay_selects_only_predict_key_gains_and_checks_coverage():
    from hashlib import sha256

    from unused.niah_needle_trace import cache_gain_samples, validate_cache_gain_coverage

    row = dict(index=3, prompt="original", prompt_hash=sha256(b"original").hexdigest(), target=["7"],
               cache={"value_full_layers": [2, 4]}, predict_key={"value_full_layers": [2, 6]})
    no_gain = dict(row, index=4, prompt="another", prompt_hash=sha256(b"another").hexdigest(),
                   predict_key={"value_full_layers": [2]})
    sample, = cache_gain_samples([no_gain, row])
    assert sample["index"] == 3
    assert sample["cache_gain_layers"] == [6]

    recorded = dict(index=3, prompt_hash=row["prompt_hash"], layer=6)
    expected = {(3, row["prompt_hash"], 6)}
    validate_cache_gain_coverage(expected, [recorded])
    with pytest.raises(RuntimeError, match="exactly once"):
        validate_cache_gain_coverage(expected, [recorded, recorded])
    with pytest.raises(RuntimeError, match="exactly once"):
        validate_cache_gain_coverage(expected, [dict(recorded, layer=4)])


def test_first_admission_uses_real_whole_span_swap_cost_for_both_scores():
    from litgpt.alpha_log_kv import cut_spans
    from unused.niah_needle_trace import compare_admission

    cut = cut_spans([[(6, True)]], [list(range(6))], [[10, 11]], [[False, True]], 6, 64)
    selection, (span,) = compare_admission(cut, [.5, .9], [.1, .9], 6, 0, {11})
    assert selection.positions == [list(range(6))]
    predict, cache = span["predict_key"], span["cache"]
    assert predict["rank"] == cache["rank"] == 1
    assert not predict["kept"] and predict["rejection"] == "score_threshold"
    assert predict["victims"][0]["incumbent"] and predict["victims"][0]["positions"] == list(range(6))
    assert predict["eviction_cost"] == pytest.approx(3.3)
    assert predict["score_margin"] == pytest.approx(-1.5)
    assert cache["kept"] and cache["eviction_cost"] == pytest.approx(.66)


def test_local_relaxation_compares_final_pool_and_all_candidates():
    import numpy as np

    from litgpt.alpha_log_kv import choose_spans, cut_spans
    from unused.niah_needle_trace import per_span_tokens_needed, replay_relaxed_swaps

    # At equal density each span counts only its own length and strictly better spans.
    needed = per_span_tokens_needed(np.array([2., 1., 2., 3.]), [4, 3, 2, 1])
    assert needed.tolist() == [5, 10, 3, 1]
    old_positions = [0, 1]
    cut = cut_spans([[(1, True)] * 2], [old_positions], [[2, 3]], [[True, True]], 2, 1)
    host = [10., 10., 10.8, 10.7]
    baseline = choose_spans(cut, host, 2)
    assert baseline.positions == [old_positions]
    spans = [np.array([i]) for i in range(4)]
    cache_needed = per_span_tokens_needed(np.array([11., 11., 10.8, 10.7]), [1] * 4)

    def replay(predict_needed):
        return replay_relaxed_swaps(cut, host, 2, 0, baseline,
                                    dict(cache=cache_needed, predict_key=np.array(predict_needed)),
                                    spans, old_positions, {2}, np.arange(4) + 100)

    rescued = replay([3, 1, 2, 4])
    answer, = rescued["added_spans"]
    assert answer["answer_positions"] == [2] and answer["token_ids"] == [102]
    # Both qualify. The second candidate displaces the answer accepted earlier in this flush.
    churn = replay([3, 4, 1, 2])
    other, = churn["added_spans"]
    assert other["positions"] == [3] and other["answer_positions"] == [] and churn["eligible_spans"] == 2
    assert churn["displaced_preflush_positions"] == [1] and churn["lost_spans"][0]["token_ids"] == [101]
    assert baseline.positions == [old_positions] and not replay([1, 2, 3, 4])["added_spans"]
    # Equal to 90% still fails the strict swap comparison.
    assert choose_spans(cut, [10., 10., 9.9, 0.], 2, swap_cost_factors=[1, 1, .9, 1]).positions == [old_positions]


def test_relaxed_generation_admits_eligible_span_without_tracking_an_answer(monkeypatch):
    from unused import niah_needle_trace as trace

    keys = torch.ones(1, 1, 4, 2)
    candidates = (keys, keys, [[(1, True)] * 2], [[0, 1]], [[2, 3]], [[True, True]], 2, 2, 1)
    monkeypatch.setattr(trace.al, "score_spans", lambda *a, **kw: torch.tensor([10., 10., 10.8, 10.7]))
    monkeypatch.setattr(trace, "_predict_key_span_scores", lambda *a: torch.tensor([1., 2., 3., 0.]))
    tracer = trace.Tracer("none", admission_ab=True)
    assert trace.al.select_spans(*candidates).positions == [[0, 1]]
    tracer.admission_score = "relax10"
    assert tracer.select(*candidates).positions == [[0, 2]]


def test_relax_flush_replay_records_admission_then_eviction(monkeypatch):
    from unused import niah_needle_trace as trace

    keys = torch.ones(1, 1, 4, 2)
    candidates = (keys, keys, [[(1, True)] * 2], [[0, 1]], [[2, 3]], [[True, True]], 2, 2, 1)
    monkeypatch.setattr(trace.al, "score_spans", lambda *a, **kw: torch.tensor([10., 10., 10.8, 10.7]))
    monkeypatch.setattr(trace, "_predict_key_span_scores", lambda *a: torch.tensor([1., 1., 3., 2.]))
    tracer = trace.Tracer("none", admission_ab=True)
    tracer.current = object()
    tracer.layer_of[id(tracer.current)] = 17
    tracer.target_flushes = {(17, 3)}
    assert tracer.select(*candidates).positions == [[0, 1]]
    native = tracer.admission_decisions[17, 3]["candidates"][2]
    assert native["eligible_for_relax10"] and native["cost_factor"] == 1
    assert not native["attempt"]["accepted"] and native["attempt"]["effective_margin"] == pytest.approx(-0.2, abs=1e-6)

    tracer.admission_score = "relax10"
    assert tracer.select(*candidates).positions == [[0, 3]]
    recorded = tracer.admission_decisions[17, 3]["candidates"]
    target = recorded[2]
    assert target["ranks"] == {"cache": 3, "predict_key": 1}
    assert target["tokens_needed"] == {"cache": 3, "predict_key": 1}
    assert target["attempt"]["accepted"] and target["attempt"]["effective_margin"] == pytest.approx(0.9, abs=1e-6)
    evictor = recorded[target["evicted_by_span"]]
    assert evictor["positions"] == [3] and evictor["attempt"]["order"] > target["attempt"]["order"]
    assert not target["kept"]


def test_generation_span_trace_detects_eviction_after_first_token():
    import numpy as np

    from unused.niah_needle_trace import Tracer, trace_sample

    pool = SimpleNamespace(_alpha_positions=[[]], _recent_pos_host=[[]], recent_count=0, alpha_exact_tokens=1024)

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.transformer = SimpleNamespace(h=[SimpleNamespace(attn=SimpleNamespace(kv_cache=pool))])

        def forward(self, index):
            pool._alpha_positions[0] = [0, 1] if index == 0 else [0]

    model = Decoder()
    tracer = Tracer("none", admission_ab=True)
    prompt = "One of the special magic numbers for Alice is: 7."
    offsets = [(0, prompt.index("7")), (prompt.index("7"), len(prompt))]

    def generate(tokens, count):
        model(0)
        tracer.answer_trace[0].append({"flush_end": 1, "pool_after": [0, 1]})
        model(1)
        return torch.cat((tokens, torch.tensor([7, 7])))

    target = dict(layer=0, flush_end=1, positions=[0, 1], answer_positions=[1], token_ids=[4, 7])
    record = trace_sample(model, tracer, [4, 7], offsets, prompt, ["7"], lambda _: "7", generate,
                          lambda: pool._alpha_positions[0].clear(), 2, np.zeros(2), generation_spans=[target])
    span, = record["tracked_spans"]
    assert record["correct"] and span["at_saved_flush"] == [0, 1]
    assert span["pool_positions_by_generation_step"] == [[0, 1], [0]]
    assert not span["answer_kept_through_generation"] and span["final_pool_positions"] == [0]
    assert pool._alpha_positions == [[]]


@pytest.mark.parametrize("score, closed, answer_span, reason, margin", [
    (.5, True, 1, "score_threshold", -1.5),
    (.1, True, 0, "evicted", 1.14),
    (.1, False, 0, "capacity", None),
])
def test_cache_swap_trace_captures_native_rejection_or_eviction(score, closed, answer_span, reason, margin):
    import numpy as np

    from litgpt.alpha_log_kv import choose_spans, cut_spans
    from unused.niah_needle_trace import describe_cache_miss

    cut = cut_spans([[(6, True)]], [list(range(6))], [[10, 11]], [[False, closed]], 6, 64)
    trace = []
    selection = choose_spans(cut, [score, .9], 6, diagnostics=trace)
    assert selection.keep == choose_spans(cut, [score, .9], 6).keep
    spans = [np.arange(6), np.array([10, 11])]
    miss, = describe_cache_miss(spans, cut.old_rows[0], [answer_span], {int(spans[answer_span][0])}, selection, trace[0])
    assert miss["reason"] == reason
    assert miss["score_margin"] == pytest.approx(margin)
    assert miss["room_tokens"] == (4 if reason == "capacity" else 0)
    assert miss["trimmed_for_mandatory"] == (reason == "capacity")
    assert [v["positions"] for v in miss["victims"]] == ([] if reason == "capacity" else [list(range(6))])


def test_hybrid_archived_ab_validates_prompt_hash_and_pairs_results(capsys):
    from hashlib import sha256

    from unused.niah_needle_trace import archived_ab_samples, summarize_admission_ab

    def result(correct, exact):
        return dict(correct=correct, value_full_layers=[0] if exact else [], value_exact_per_layer=[int(exact)])

    first = dict(index=3, prompt="first", prompt_hash=sha256(b"first").hexdigest(), target=["a"],
                 cache=result(False, False), predict_key=result(True, True))
    second = dict(index=4, prompt="second", prompt_hash=sha256(b"second").hexdigest(), target=["b"],
                  cache=result(True, True), predict_key=result(False, False))
    archived = [second, first]
    assert [row["prompt"] for row in archived_ab_samples(archived)] == ["second", "first"]
    with pytest.raises(ValueError, match="prompt_hash does not match"):
        archived_ab_samples([dict(first, prompt="modified")])
    with pytest.raises(ValueError, match="duplicate prompt_hash"):
        archived_ab_samples([first, dict(first, index=5)])

    summarize_admission_ab(
        [dict(first, predict_key=result(False, True), second_arm="hybrid"),
         dict(second, predict_key=result(True, True), second_arm="hybrid")],
        archived,
    )
    output = capsys.readouterr().out
    assert "hybrid: correct=1/2 full_answer_prefill_layers=2/2" in output
    assert "cache -> hybrid\nanswers rescued=0 [] regressed=0 []" in output
    assert "predict_key -> hybrid\nanswers rescued=1 [4] regressed=1 [3]" in output


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("archive_width", [0, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_exact_partition_copies_payload_and_padding(archive_width, dtype):
    from litgpt.log_kv_updates_triton import alpha_partition

    k = torch.randn(2, 3, 13, 7, device="cuda", dtype=dtype)
    v = torch.randn(2, 3, 13, 11, device="cuda", dtype=dtype)
    pos = torch.arange(26, device="cuda").view(2, 13)
    index = torch.tensor([[12, 7, -1, -1, 0, 5, 9, 3, 4],
                          [0, 1, 12, -1, 7, 8, -1, -1, -1]], device="cuda")[:, :4 + archive_width].contiguous()
    exact = (k.new_full((2, 3, 4, 7), float("nan")), v.new_full((2, 3, 4, 11), float("nan")),
             pos.new_full((2, 4), -9), torch.ones(2, 4, device="cuda", dtype=torch.bool))
    archive = alpha_partition(k, v, pos, index, exact)
    mask, src = index >= 0, index.clamp_min(0)
    for expected, actual in ((k.gather(2, src[:, None, :, None].expand(-1, 3, -1, 7)), torch.cat((exact[0], archive[0]), 2)),
                              (v.gather(2, src[:, None, :, None].expand(-1, 3, -1, 11)), torch.cat((exact[1], archive[1]), 2))):
        expected.masked_fill_(~mask[:, None, :, None], 0)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat((exact[2], archive[2]), 1), pos.gather(1, src).masked_fill(~mask, 0), rtol=0, atol=0)
    torch.testing.assert_close(exact[3], mask[:, :4], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("gamma", [False, True])
def test_mass_payload_positions_and_budget_are_conserved(dtype, device, beta, route, gamma):
    torch.manual_seed(17)
    c = cache_for(dtype=dtype, device=device, route=route, beta_novelty=beta, beta_adaptive_merge=beta,
                  gamma_level0_reinsert=gamma, gamma_top_merge="lightest" if gamma else "fold")
    baseline = cache_for(dtype=dtype, device=device, route=route, alpha_exact_tokens=0)
    payload_bytes = lambda cache: sum(x.numel() * x.element_size() for x in cache.buffers())
    assert payload_bytes(c) <= payload_bytes(baseline)
    assert c.alpha_budget_bytes[1] <= c.alpha_budget_bytes[0]
    assert c.recent_size == baseline.recent_size == 8 and c.B < baseline.B
    k, v = (torch.randn(2, 2, 96, 8, device=device).to(dtype) for _ in range(2))
    ends = boundaries(96)
    delayed = c._alpha_commit_joins
    with patch.object(c, "_alpha_commit_joins", wraps=delayed) as joins:
        for start in range(0, 96, 8):
            stop = start + 8
            c.add_recent(k[:, :, start:stop], v[:, :, start:stop], k_raw=k[:, :, start:stop],
                         span_ends=[row[start:stop] for row in ends])
            mass = c.level_w.sum((2, 3, 4)) + c.alpha_valid.sum(-1)[:, None] + c.recent_count
            torch.testing.assert_close(mass, torch.full_like(mass, stop))
            for b, spans in enumerate(c._alpha_spans):
                assert sum(n for n, _ in spans) <= 8
                assert all(n <= 4 for n, _ in spans)
                positions = c.alpha_pos[b, c.alpha_valid[b]]
                assert positions.tolist() == c._alpha_positions[b]
                assert len(set(positions.tolist())) == len(positions)
                assert not set(positions.tolist()) & set(c._recent_pos_host[b][:c.recent_count])
                torch.testing.assert_close(c.alpha_k_raw[b, :, :len(positions)], k[b, :, positions], rtol=0, atol=0)
            # Delayed archival keeps each live cluster's p_hi/n_total consistent with its ladder.
            live = c.level_w.sum(-1).sum(-1) > 0
            assert torch.equal(live, c.alive)
            assert (c.level_p_hi.amax((-1, -2)).masked_fill(~live, 0) <= c.p_hi_c.masked_fill(~live, 0)).all()
            torch.testing.assert_close(c.level_w.sum((-1, -2)), c.n_total.to(c.level_w.dtype))
        assert joins.call_count
    for level, exact, recent, source in ((c.level_k, c.alpha_k_raw, c.recent_k_raw, k),
                                          (c.level_v, c.alpha_v, c.recent_v, v)):
        total = (level.float() * c.level_w[..., None]).sum((2, 3, 4))
        total += (exact.float() * c.alpha_valid[:, None, :, None]).sum(2)
        total += recent[:, :, :c.recent_count].float().sum(2)
        torch.testing.assert_close(total, source.float().sum(2), atol=.12 if dtype == torch.bfloat16 else 3e-5, rtol=.01)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("gamma", [False, True])
def test_ordinary_and_delayed_joins_share_one_ladder_append(route, gamma):
    torch.manual_seed(5)
    c = cache_for(route=route, beta_novelty=True, beta_adaptive_merge=True, gamma_level0_reinsert=gamma)
    c.begin_op_log()
    commit, append = c._alpha_commit_joins, c._semantic_append_entries_batched
    checked = []

    def split_reference(jobs, k_raw, v, positions, host, *, record):
        late = [min(host[b][i] for i in offsets) < c._semantic_p_hi_c[b][g][cluster]
                for b, g, cluster, offsets in jobs]
        reference = deepcopy(c)
        for kind in (False, True):
            part = [job for job, is_late in zip(jobs, late) if is_late == kind]
            # deepcopy also copies the instance patch; call the real method.
            LogStructuredKVCache._alpha_commit_joins(reference, part, k_raw, v, positions, host, record=record)
        with patch.object(c, "_semantic_append_entries_batched", wraps=append) as appends:
            commit(jobs, k_raw, v, positions, host, record=record)
        if any(late) and not all(late):
            assert appends.call_count == 1
            checked.append(True)
        for name, value in c.named_buffers():
            torch.testing.assert_close(value, reference.get_buffer(name), rtol=0, atol=0, msg=name)
        for name in c._UPDATE_HOST_FIELDS + ("_semantic_counts", "_op_log_host"):
            assert getattr(c, name) == getattr(reference, name), name

    k, v = torch.randn(2, 2, 96, 8), torch.randn(2, 2, 96, 8)
    ends = boundaries(96)
    with patch.object(c, "_alpha_commit_joins", side_effect=split_reference):
        for start in range(0, 96, 8):
            c.add_recent(k[:, :, start:start + 8], v[:, :, start:start + 8], k_raw=k[:, :, start:start + 8],
                         span_ends=[row[start:start + 8] for row in ends], record_op_log=True)
    assert checked


@pytest.mark.parametrize("gamma", [False, True])
def test_delayed_archive_updates_hi_and_preserves_original_weighted_positions(gamma):
    c = cache_for(gamma_level0_reinsert=gamma)
    k = torch.randn(2, 2, 8, 8)
    with torch.no_grad():
        c._semantic_new_clusters([(0, 0, 0, 0)], k, k, torch.tensor([[40] * 8, [0] * 8]), [[40] * 8, [0] * 8], record=False)
        c._alpha_commit_joins([(0, 0, 0, [0, 1])], k, k,
                              torch.tensor([[3, 4] + [0] * 6, [0] * 8]), [[3, 4] + [0] * 6, [0] * 8], record=False)
    assert c._semantic_p_hi_c[0][0][0] == 40
    assert c.level_w[0, 0, 0].sum() == 3
    assert c.level_sum_wp[0, 0, 0].sum() == 47
    assert c._semantic_n_total[0][0][0] == 3


@pytest.mark.parametrize("merge_passes", [1, 4])
def test_ragged_archive_excludes_padding_and_preserves_empty_lanes(merge_passes):
    torch.manual_seed(71)
    c = cache_for(route="unified", semantic_merge_passes=merge_passes)
    expected_mass = torch.zeros(2, 2)
    expected_sum = torch.zeros(2, 2, 8)
    # One lane per tile also exercises a whole empty tile, not only padding
    # next to a nonempty lane. Later flushes archive older exact positions.
    with patch.object(c, "_semantic_unified_tile", return_value=1), torch.no_grad():
        for step, counts in enumerate(([0, 1], [7, 0], [1, 7], [0, 0])):
            k = torch.randn(2, 2, 7, 8)
            pos = torch.arange(30 - 7 * step, 23 - 7 * step, -1).expand(2, -1)
            for b, count in enumerate(counts):
                expected_mass[b] += count
                expected_sum[b] += k[b, :, :count].sum(1)
                k[b, :, count:] = 10000  # Padding must never become an entry.
            c._semantic_route_unified(k, k, pos, pos.tolist(), record=False, token_counts=counts)
            torch.testing.assert_close(c.level_w.sum((2, 3, 4)), expected_mass)
            actual = (c.level_k.float() * c.level_w[..., None]).sum((2, 3, 4))
            torch.testing.assert_close(actual, expected_sum, atol=3e-6, rtol=3e-5)
            assert (c.alive.sum(-1) <= c.K_max).all()


def test_attach_ragged_archive_excludes_padding_and_inserts_old_positions():
    torch.manual_seed(73)
    c = cache_for(route="attach")
    expected_mass = torch.zeros(2, 2)
    expected_sum = torch.zeros(2, 2, 8)
    delayed = c._alpha_commit_joins
    with patch.object(c, "_alpha_commit_joins", wraps=delayed) as joins, torch.no_grad():
        # Later flushes archive older positions, as evicted exact spans do.
        for step, counts in enumerate(([0, 1], [7, 0], [1, 7], [0, 0], [5, 3])):
            k = torch.randn(2, 2, 7, 8)
            pos = torch.arange(40 - 7 * step, 33 - 7 * step, -1).expand(2, -1)
            for b, count in enumerate(counts):
                expected_mass[b] += count
                expected_sum[b] += k[b, :, :count].sum(1)
                k[b, :, count:] = 10000  # Padding must never become an entry.
            with c._semantic_deferred_scalars():
                c._semantic_route_three_phase(k, k, pos, pos.tolist(), record=False, token_counts=counts)
            torch.testing.assert_close(c.level_w.sum((2, 3, 4)), expected_mass)
            torch.testing.assert_close(c.n_total.sum(-1).float(), expected_mass)
            actual = (c.level_k.float() * c.level_w[..., None]).sum((2, 3, 4))
            torch.testing.assert_close(actual, expected_sum, atol=3e-6, rtol=3e-5)
            assert (c.alive.sum(-1) <= c.K_max).all()
            assert (c.level_p_hi.amax((-1, -2)) <= c.p_hi_c).all()
    assert joins.call_count


def test_alpha_flush_routes_by_configured_route():
    k = torch.randn(2, 2, 24, 8)
    ends = boundaries(24)
    for route, used, unused in (("attach", "_semantic_route_three_phase", "_semantic_route_unified"),
                                ("unified", "_semantic_route_unified", "_semantic_route_three_phase")):
        c = cache_for(route=route)
        with patch.object(c, unused, side_effect=AssertionError(unused)), \
             patch.object(c, used, wraps=getattr(c, used)) as called:
            for start in range(0, 24, 8):
                c.add_recent(k[:, :, start:start + 8], k[:, :, start:start + 8], k_raw=k[:, :, start:start + 8],
                             span_ends=[row[start:start + 8] for row in ends])
        assert called.call_count
        assert all(call.kwargs["token_counts"] is not None for call in called.call_args_list)


@pytest.mark.parametrize("overrides", [dict(semantic_legacy_route=True), dict(semantic_cluster_chunk_size=4),
                                       dict(semantic_anchor_mode="multi"), dict(cluster_k_max=1)])
def test_alpha_rejects_routes_and_layouts_it_cannot_archive_into(overrides):
    with pytest.raises(ValueError):
        cache_for(**overrides)


@pytest.mark.parametrize("route,merge_passes", [("attach", 1), ("unified", 1), ("unified", 4)])
@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("gamma", [False, True])
@pytest.mark.parametrize("anchor", ["mid", "post_rope_mean"])
def test_backward_replays_exact_pool_without_reselection_and_matches_naive_gradients(route, merge_passes, beta, gamma, anchor):
    torch.manual_seed(31)
    originals = [torch.randn(2, 2, 40, 8) for _ in range(3)]
    results, grads = [], []
    ends = boundaries(40)
    for lowmem in (False, True):
        phase = torch.arange(128).float()[:, None].expand(-1, 8) * .2
        c = cache_for(route=route, semantic_anchor_mode=anchor, cos_cache=phase.cos(), sin_cache=phase.sin(),
                      semantic_merge_passes=merge_passes, beta_novelty=beta, beta_adaptive_merge=beta,
                      gamma_level0_reinsert=gamma, gamma_top_merge="lightest" if gamma else "fold")
        q, k, v = [x.clone().requires_grad_() for x in originals]
        if lowmem:
            y = LogKVStreamTrainingAttention.apply(q, k, v, c, .3, 8, 0., k, ends)
        else:
            outputs = []
            for start in range(0, 40, 8):
                stop = start + 8
                outputs.append(log_kv_chunk_attention(c, q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop], .3, 0.))
                with torch.no_grad():
                    c.add_recent(k[:, :, start:stop], v[:, :, start:stop], k_raw=k[:, :, start:stop],
                                 span_ends=[row[start:stop] for row in ends])
            y = torch.cat(outputs, 2)
        with patch.object(c, "_alpha_route_flush", side_effect=AssertionError("rerouted during backward")), \
             patch("litgpt.beta_log_kv.select_cuts", side_effect=AssertionError("reselected cuts during backward")):
            y.square().sum().backward()
        results.append(y.detach())
        grads.append([x.grad for x in (q, k, v)])
    for a, b in zip([results[0]] + grads[0], [results[1]] + grads[1]):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packing_includes_exact_rope_mask_and_current_gradients(device, dtype):
    c = cache_for(device=device, dtype=dtype)
    c.alpha_count = 3
    c.alpha_valid[:, :3] = torch.tensor([[True, True, True], [True, False, False]], device=device)
    c.alpha_pos[:, :3] = torch.tensor([[7, 9, 11], [5, 0, 0]], device=device)
    c.alpha_k_raw.normal_()
    c.alpha_v.normal_()
    phase = torch.arange(128, device=device).float()[:, None] * .1
    c.cos_cache.copy_(phase.cos().expand(-1, 8))
    c.sin_cache.copy_(phase.sin().expand(-1, 8))
    plan = c._semantic_attention_plan()
    k, v = [torch.randn(2, 2, 2, 8, device=device, dtype=dtype, requires_grad=True) for _ in range(2)]
    ka, va = pack_mid_kv(c, plan, k, v, 16, backend="torch")
    if device == "cuda":
        actual = pack_mid_kv(c, plan, k, v, 16, backend="triton")
        for a, b in zip(actual, (ka, va)):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    raw = c.alpha_k_raw[:, :, :3].float()
    cos = c.cos_cache[c.alpha_pos[:, :3]][:, None]
    sin = c.sin_cache[c.alpha_pos[:, :3]][:, None]
    expected = (cos * raw + sin * torch.cat((-raw[..., 4:], raw[..., :4]), -1)).to(dtype)
    expected.masked_fill_(~c.alpha_valid[:, None, :3, None], 0)
    torch.testing.assert_close(ka[:, :, :3, :8], expected)
    assert (ka[1, :, 1:3, 8] == -10000).all()
    (ka.sum() + va.sum()).backward()
    torch.testing.assert_close(k.grad, torch.ones_like(k))
    torch.testing.assert_close(v.grad, torch.ones_like(v))
    buffers = (torch.empty_like(ka), torch.empty_like(va))
    with torch.no_grad():
        a = pack_mid_kv(c, plan, k.detach(), v.detach(), 16, buffers=buffers)
        b = pack_mid_kv(c, plan, k.detach(), v.detach(), 16, buffers=buffers, skip_pooled=True)
        for x, y in zip(b, (ka, va)):
            torch.testing.assert_close(x, y)


@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("cues", [0, 6])
def test_model_checkpoint_and_odd_prefill_decode(beta, route, cues):
    # Zero thresholds give these short streams cue evidence, so cues change selection.
    with patch("litgpt.alpha_log_kv.CUE_TAU", 0.), patch("litgpt.alpha_log_kv.CUE_FLOOR", 0.), \
         patch("litgpt.alpha_log_kv.CUE_PRIOR", 0):
        _model_checkpoint_and_odd_prefill_decode(beta, route, cues)


def _model_checkpoint_and_odd_prefill_decode(beta, route, cues):
    torch.manual_seed(55)
    config = Config(block_size=64, n_layer=2, n_embd=32, n_head=4, n_query_groups=2,
                    vocab_size=41, padding_multiple=1, rotary_percentage=1.)
    original = GPT(config)
    models = [deepcopy(original), deepcopy(original), deepcopy(original)]
    kwargs = dict(batch_size=2, B=8, recent_size=8, second_order_scale=0., semantic_clusters=True,
                  cluster_k_max=4, semantic_unified_route=route == "unified", semantic_merge_passes=1,
                  semantic_flush_granularity=8,
                  semantic_anchor_mode="mid", allocate_second_order=False, semantic_replay_updates=True,
                  alpha_exact_tokens=8, alpha_span_max_tokens=4, beta_novelty=beta, beta_adaptive_merge=beta,
                  gamma_cue_tokens=cues)
    for model in models:
        model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
        model.enable_log_kv_training(train_block=8, **kwargs)
    apply_activation_checkpointing(models[1], check_fn=lambda m: isinstance(m, Block))
    enable_logkv_checkpoint_replay(models[1], Block)
    # Long enough that later chunks attend pools the cues changed.
    xs = [torch.randint(41, (2, n)) for n in (40, 48)]
    reference = models.pop()
    reference.enable_log_kv_training(train_block=8, **{**kwargs, "gamma_cue_tokens": 0})
    with torch.no_grad():
        without_cues = torch.stack([reference(x).square().mean() for x in xs])
    losses, grads = [], []
    for model in models:
        ys = [model(x).square().mean() for x in xs]
        with patch.object(LogStructuredKVCache, "_alpha_route_flush", side_effect=AssertionError("rerouted")), \
             patch("litgpt.beta_log_kv.select_cuts", side_effect=AssertionError("reselected cuts")):
            ys[1].backward()
            ys[0].backward()
        losses.append(torch.stack([y.detach() for y in ys]))
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip([losses[0]] + grads[0], [losses[1]] + grads[1]):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    assert (losses[0] != without_cues).all() if cues else torch.equal(losses[0], without_cues)
    model = original.eval()
    model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
    model.set_log_kv_cache(prefill_block=8, **{k: v for k, v in kwargs.items() if k != "allocate_second_order"})
    with torch.no_grad():
        model(xs[0][:, :17], input_pos=torch.arange(17))
        model(xs[0][:, 17:18], input_pos=torch.tensor([17]))
    for block in model.transformer.h:
        c = block.attn.kv_cache
        assert c.token_count == 18
        assert block.attn._log_kv_pending is None
        assert (c.level_w.sum((2, 3, 4)) + c.alpha_valid.sum(-1)[:, None] + c.recent_count == 18).all()


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("cues", [0, 4])
@patch("litgpt.alpha_log_kv.CUE_TAU", 0.)  # Short streams then carry cue evidence.
@patch("litgpt.alpha_log_kv.CUE_FLOOR", 0.)
@patch("litgpt.alpha_log_kv.CUE_PRIOR", 0)
def test_score_prefetch_reproduces_on_demand_selection(route, beta, cues):
    from litgpt.alpha_log_kv import CueStream
    torch.manual_seed(91)
    k, v = torch.randn(2, 2, 96, 8), torch.randn(2, 2, 96, 8)
    ends = boundaries(96)
    ids = torch.randint(24, (2, 96)).numpy()  # A small vocabulary, so cues recur.
    caches, hits = [], []
    for prefetch in (False, True):
        c = cache_for(route=route, beta_novelty=beta, beta_adaptive_merge=beta, gamma_cue_tokens=cues)
        if cues:
            c.cue_stream = CueStream(cues)
            c.cue_stream.ingest(ids, [[2 * e for e in row] for row in ends], [0, 0])
        used, original = [], c._alpha_take_prefetch

        def take(*args):
            result = original(*args)
            used.append(result is not None)
            return result

        with patch.object(LogStructuredKVCache, "_alpha_prefetch_on_cpu", prefetch), \
             patch.object(c, "_alpha_take_prefetch", side_effect=take):
            for start in range(0, 96, 8):
                c.add_recent(k[:, :, start:start + 8], v[:, :, start:start + 8], k_raw=k[:, :, start:start + 8],
                             span_ends=[row[start:start + 8] for row in ends])
        hits.append(sum(used))
        caches.append(c)
    assert hits[0] == 0 and hits[1] > 0
    for name, value in caches[0].named_buffers():
        torch.testing.assert_close(value, caches[1].get_buffer(name), rtol=0, atol=0, msg=name)
    assert caches[0]._alpha_spans == caches[1]._alpha_spans
    assert caches[0]._alpha_positions == caches[1]._alpha_positions


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
@pytest.mark.parametrize("beta", [False, True])
def test_post_rope_mean_matches_independently_rotated_values(device, beta):
    torch.manual_seed(2026)
    phase = torch.arange(128, device=device)[:, None] * torch.tensor([.13, .73], device=device)
    phase = phase.repeat(1, 2)
    c = cache_for(device=device, semantic_anchor_mode="post_rope_mean", rope_n_elem=4,
                  cos_cache=phase.cos(), sin_cache=phase.sin(), gamma_level0_reinsert=True,
                  beta_adaptive_merge=beta, beta_novelty=True, gamma_top_merge="lightest")
    raw = torch.randn(2, 2, 96, 8, device=device)
    r = raw[..., :4]
    rotated = torch.cat((r * phase[:96].cos() + torch.cat((-r[..., 2:], r[..., :2]), -1)
                         * phase[:96].sin(), raw[..., 4:]), -1)
    ends = boundaries(96)
    for start in range(0, 96, 8):
        part = slice(start, start+8)
        c.add_recent(rotated[:, :, part], rotated[:, :, part], k_raw=raw[:, :, part],
                     span_ends=[row[part] for row in ends])
    assert c.level_w.max() > 1
    torch.testing.assert_close(c.level_k, c.level_v)
    for b in range(2):
        archived = sorted(set(range(96)) - set(c._alpha_positions[b]) - set(c._recent_pos_host[b][:c.recent_count]))
        raw_sum = (c.centroid[b] * c.n_total[b, ..., None]).sum(1)
        torch.testing.assert_close(raw_sum, raw[b, :, archived].sum(1), atol=2e-5, rtol=2e-5)
    state = c.get_attention_state(with_stats=False)
    torch.testing.assert_close(state.slot_k, state.slot_v)
    chunk = rotated[:, :, -1:]
    for backend in (("torch", "triton") if device == "cuda" else ("torch",)):
        k, v = pack_mid_kv(c, c._semantic_attention_plan(), chunk, chunk, 16, backend=backend)
        torch.testing.assert_close(k[..., :8], v[..., :8])


def _pool_and_flush(rng, max_span):
    """One row of `cut_spans` inputs: closed residents, an optional pending tail, and a flush."""
    sizes = [int(rng.integers(1, max_span + 1)) for _ in range(int(rng.integers(0, 4)))]
    closed = [True] * len(sizes)
    if sizes and rng.random() < .3:
        closed[-1] = False  # Only the last pool span may be unfinished.
    count = int(rng.integers(1, 2 * max_span))
    start = sum(sizes) + int(rng.integers(0, 3))
    return (list(zip(sizes, closed)), list(range(sum(sizes))),
            list(range(start, start + count)), (rng.random(count) < .25).tolist())


def _accepted_swaps(cut, trace):
    """Rebuild the surplus and the true utility change of every accepted replacement
    from the recorded eviction decisions alone, without repricing them."""
    for lengths, row in zip(cut.length_rows, trace):
        size, density = lengths.tolist(), row["densities"]
        for i, attempt in row["attempts"].items():
            if not (attempt["accepted"] and attempt["victims"]):
                continue
            victims = attempt["victims"]
            assert attempt["cost"] == pytest.approx(sum(density[j] * size[j] for j in victims))
            freed = attempt["room"] + sum(size[j] for j in victims)
            assert attempt["available"] == freed
            yield dict(surplus=freed - size[i], delta=density[i] * size[i] - attempt["cost"],
                       marginal=density[victims[-1]], last_span=size[victims[-1]])


@pytest.mark.parametrize("policy", ["full", "p3"])
def test_pool_swaps_bound_the_one_step_utility_loss(policy):
    """Alpha F never lowers the pool's value; P3 lowers it by at most the surplus
    capacity priced at the marginal evicted span. See docs/paper-writing.md."""
    import numpy as np

    from litgpt.alpha_log_kv import choose_spans, cut_spans

    rng, swaps = np.random.default_rng(20241221), 0
    for _ in range(200):
        max_span = int(rng.integers(2, 33))
        rows = [_pool_and_flush(rng, max_span) for _ in range(int(rng.integers(1, 4)))]
        old_spans, old_positions, new_positions, ends = map(list, zip(*rows))
        width = max(len(positions) for positions in old_positions)
        cut = cut_spans(old_spans, old_positions, new_positions, ends, width, max_span)
        if cut is None:
            continue
        scores = rng.random(sum(len(lengths) for lengths in cut.length_rows)).tolist()
        widest = max(int(lengths.sum()) for lengths in cut.length_rows)
        budget = max(1, int(rng.integers(20, 80)) * widest // 100)  # Keep the pool contended.
        trace = []
        selection = choose_spans(cut, scores, budget, swap_policy=policy, diagnostics=trace)
        assert selection.keep == choose_spans(cut, scores, budget, swap_policy=policy).keep
        for swap in _accepted_swaps(cut, trace):
            swaps += 1
            # Free slots and whole-span eviction together never release more
            # capacity than the marginal span holds, whatever the free room was.
            assert 0 <= swap["surplus"] < swap["last_span"]
            bound = -swap["surplus"] * swap["marginal"] if policy == "p3" else 0.
            assert swap["delta"] > bound - 1e-9 * max(1., abs(bound))
    assert swaps > 80, "the trials must exercise replacements, not only free admissions"


def test_p3_swap_reaches_the_surplus_bound_that_alpha_f_refuses():
    from litgpt.alpha_log_kv import choose_spans, cut_spans

    # A one-token candidate just above the retention bonus evicts a full-length
    # resident: 31 of the 32 freed slots are surplus, and P3 charges none of them.
    cut = cut_spans([[(32, True)]], [list(range(32))], [[100]], [[True]], 32, 32)
    scores = [1., 1.1 + 1e-6]
    trace = []
    selection = choose_spans(cut, scores, 32, swap_policy="p3", diagnostics=trace)
    swap, = _accepted_swaps(cut, trace)
    assert (swap["surplus"], swap["last_span"], swap["marginal"]) == (31, 32, pytest.approx(1.1))
    assert swap["delta"] == pytest.approx(-swap["surplus"] * swap["marginal"] + 1e-6)
    assert swap["delta"] < 0 and selection.spans == [[(1, True)]]
    # Alpha F prices the whole resident, so the same input keeps the resident.
    full = []
    assert choose_spans(cut, scores, 32, swap_policy="full", diagnostics=full).spans == [[(32, True)]]
    assert not list(_accepted_swaps(cut, full))


def test_mandatory_trimming_falls_outside_the_swap_guarantee():
    from litgpt.alpha_log_kv import choose_spans, cut_spans

    # The unfinished tail must stay, so the resident leaves with no acceptance
    # test: the pool's value falls with no recorded swap to account for it.
    cut = cut_spans([[(6, True)]], [list(range(6))], [[10, 11]], [[False, False]], 6, 64)
    trace = []
    selection = choose_spans(cut, [1., .1], 6, swap_policy="p3", diagnostics=trace)
    assert selection.spans == [[(2, False)]]
    assert not list(_accepted_swaps(cut, trace))
    assert 2 * .1 < 6 * 1.1, "the trimmed resident was worth more than what the pool keeps"


def test_p3_prices_the_surplus_at_the_marginal_span_only():
    from litgpt.alpha_log_kv import choose_spans, cut_spans

    # Two residents of unequal density are evicted for one six-token span. The
    # four surplus slots are credited at the marginal (strongest) resident, so
    # the swap passes; crediting the weakest, the mean, or only the marginal
    # span's own slots would all price it out.
    cut = cut_spans([[(4, True), (5, True)]], [list(range(9))], [list(range(100, 106))],
                    [[False] * 5 + [True]], 9, 6)
    trace = []
    selection = choose_spans(cut, [.5, .9, .6], 10, swap_policy="p3", diagnostics=trace)
    attempt = trace[0]["attempts"][2]
    assert attempt["victims"] == [0, 1] and attempt["cost"] == pytest.approx(.55 * 4 + .99 * 5)
    assert attempt["threshold"] == pytest.approx(attempt["cost"] - 4 * .99)
    swap, = _accepted_swaps(cut, trace)
    assert (swap["surplus"], swap["marginal"]) == (4, pytest.approx(.99))
    assert swap["delta"] == pytest.approx(.6 * 6 - attempt["cost"])
    assert swap["delta"] > -swap["surplus"] * swap["marginal"]
    assert selection.spans == [[(6, True)]]
