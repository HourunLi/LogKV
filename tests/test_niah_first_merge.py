import hashlib
import json
import math
import random
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from litgpt.beta_log_kv import make_layout, merge_blocks
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_shared import _tier
from test_beta_log_kv import entry_block
from unused import niah_surprisal as diag
from unused.niah_copy_gain import beta_copy_gains, tier_copy_gains
from unused.niah_evidence import qa2_evidence, qa2_labels


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_beta_diagnostic_accepts_fused_call_and_scores_all_candidates(device):
    values = [1., 3., 7., 9., 2., 6.]
    block = list(entry_block(values, [1.] * len(values), device=device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    lengths = [4, 2]
    layout = make_layout(lengths, device)
    expected_cuts = torch.tensor([2, 1], dtype=torch.uint8, device=device)
    cache = type("Cache", (), {"token_count": 6})()
    trace = diag.FirstMergeTrace({0, 1, 4}, len(values))
    trace.layers = {cache: 0}
    trace.append = cache, {4: (0, [(0, 0, 0), (0, 0, 1)], lengths)}

    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_beta
    else:
        def shared_beta(block, cuts, mass_limit, stats, *, layout):
            return merge_blocks(block, lengths, cuts, mass_limit, stats, layout=layout)

    parent, cuts = trace.wrap_beta(shared_beta, fused=True)(block, expected_cuts, 4, None, layout=layout)
    ref_parent, ref_cuts = merge_blocks(block, lengths, expected_cuts, mass_limit=4, layout=layout)
    torch.testing.assert_close(cuts, ref_cuts)
    torch.testing.assert_close(parent[1], ref_parent[1])
    sites, scores, partners = trace.candidates[0, 0]
    assert sites.tolist() == [1] * 6
    assert partners.tolist() == [1, 0, 3, 2, 5, 4]
    assert scores[0] == scores[1] == pytest.approx(4 / (1 + 9 + 49 + 81))
    assert scores[4] == scores[5] == pytest.approx(4 / 20)
    assert trace.events[0, 0, 0]["legal_beta_cuts"] == [1]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_forced_tier_overflow_observes_live_inputs_and_preserves_cache(device):
    def cache():
        shape = (1, 1, 32, 128)
        return LogStructuredKVCache(
            shape, shape, B=128, B_prime=2, recent_size=16, semantic_flush_granularity=16,
            semantic_clusters=True, cluster_k_max=1, semantic_anchor_mode="post_rope_mean",
            device=device, dtype=torch.float32, cos_cache=torch.ones(32, 128, device=device),
            sin_cache=torch.zeros(32, 128, device=device), rope_n_elem=128, allocate_second_order=False,
            beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
            storage_bits=8, budget_mode="direct_int8", shared_tier=True)

    ref, observed = cache(), cache()
    block = list(entry_block([1., 3., 7., 11.], [1.] * 4, device=device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    lane = (0, 0, 0)
    trace = diag.FirstMergeTrace(range(4), 4, compare_gain=True)
    trace.layers = {observed: 0}
    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_tier_batch

        jobs = []
        for start in (0, 2):
            rows = tuple(x[start:start + 2] if x is not None else None for x in block)
            steps = torch.empty((2, 2), dtype=torch.int32, device=device)
            jobs.append(([lane], [2], rows, steps, False))
        shared_tier_batch(ref, jobs)
        trace.wrap_gpu_tier(shared_tier_batch)(observed, jobs)
        assert [job[3].tolist() for job in jobs] == [[[-1, 0], [-1, 1]], [[0, 1], [0, 1]]]
    else:
        _tier(ref, lane, block, [], None)
        trace.wrap_cpu_tier(_tier)(observed, lane, block, [], None)

    for name, expected in ref.named_buffers():
        torch.testing.assert_close(observed.get_buffer(name), expected, rtol=0, atol=0)
    model = SimpleNamespace(transformer=SimpleNamespace(h=[
        SimpleNamespace(attn=SimpleNamespace(kv_cache=observed, _log_kv_pending=None))
    ]))
    snapshot = trace.snapshot(model)
    assert [row["location"] for row in snapshot] == ["merged", "merged", "merged", "ladder"]
    first, second, third, last = [row["first_merge"] for row in snapshot]
    assert trace.tier_merges == {(0, 0): 2}
    assert first["site"] == second["site"] == third["site"] == "shared_tier"
    assert first["score"] == second["score"] == pytest.approx(0.2, abs=0.004)
    assert third["score"] == pytest.approx((7. - (2 * 2. + 7.) / 3) ** 2 / 19., abs=0.007)
    assert first["pair_partner"] == 1 and third["pair_partner"] is None and last is None
    # Equal keys have no covariance to restore, so the copy only biases the mean.
    assert first["gi"] == second["gi"] == pytest.approx(-0.2 / 9, abs=0.001)
    assert third["gi"] == pytest.approx(-third["v_distortion"] / 16)


def test_gain_uses_both_committed_parents_and_changes_answer_token_cutoff(monkeypatch):
    block = list(entry_block([-1., 1., -1., -1.], [1.] * 4))
    block[0] = block[1] = block[1][:, :1]
    layout = make_layout([4], "cpu")
    cuts = torch.tensor([2], dtype=torch.uint8)
    parents, _ = merge_blocks(block, [4], cuts=cuts, layout=layout)
    gain, = beta_copy_gains(block, parents, layout).tolist()
    assert gain == pytest.approx([-0.0201, 0.1239, -0.0201, -0.0201])

    monkeypatch.setattr(diag, "GAIN_BUDGET", 1)
    cache = type("Cache", (), {"token_count": 4})()
    tracer = diag.FirstMergeTrace({0, 1}, 4, compare_gain=True)
    tracer.layers = {cache: 0}
    tracer.append = cache, {4: (0, [(0, 0, 0)], [4])}
    tracer.wrap_beta(merge_blocks, fused=False)(block, [4], cuts, 4, layout=layout)
    snapshot = [dict(layer=0, group=0, position=i, first_merge=tracer.events[0, 0, i]) for i in (0, 1)]
    # Choose a stable tie-break that retains position 0 under the residual score.
    from litgpt.log_kv_copy_pool import copy_token_priority

    seed = next(seed for seed in range(8) if copy_token_priority(0, seed) > copy_token_priority(1, seed))
    report, = diag.simulate_copy_pools(tracer, snapshot, [dict(key=[], value=[0, 1])], seed)
    assert report["candidates"] == 4
    assert report["gi_only"] == [1]
    assert report["per_token_only"] == [0]


def test_weighted_tier_gain_matches_beta_two_row_gain():
    from litgpt.log_kv_copy_pool import tier_distortion

    block = list(entry_block([-1., 3.], [1., 5.]))
    block[0] = block[1] * 2
    layout = make_layout([2], "cpu")
    parents, _ = merge_blocks(block, [2], layout=layout)
    expected = beta_copy_gains(block, parents, layout)[0, 0].item()
    key_mse = (block[0][0] - block[0][1]).square().mean().item()
    gain, _ = tier_copy_gains([(1,), (5,)], tier_distortion(block).tolist(), key_mse)
    assert gain == pytest.approx(expected)


def test_qa2_uses_annotated_occurrences_inside_the_current_document():
    labels = qa2_labels([
        "1 Mary got the milk.",
        "2 Mary moved to the office.",
        "3 Where is the milk?\toffice\t1 2",
        "4 Mary got the milk.",
        "5 Where is the milk?\toffice\t4 2",
    ])
    doc = dict(input="Mary got the milk. Other text. Mary moved to the office. More text. Mary got the milk.",
               question="Where is the milk?", target="office")
    prompt = "Example: Mary moved to the office.\n" + doc["input"] + "\n" + doc["question"]
    move, pickup = qa2_evidence(prompt, doc, labels)
    assert move["start"] == prompt.rfind("Mary moved to the office.")
    assert pickup["start"] == prompt.rfind("Mary got the milk.")


def test_qa2_answer_cue_changes_only_the_prompt_suffix(monkeypatch):
    from unused import niah_evidence

    def samples(count):
        return [dict(index=i, input="Where is the milk?", outputs=["office"],
                     generation={"max_gen_toks": 16, "do_sample": False}) for i in range(count)]

    monkeypatch.setattr(niah_evidence, "qa2_samples", samples)
    args = SimpleNamespace(tasks="babilong_qa2_32k", qa2_dense=True, qa2_answer_cue=False, samples=8)
    baseline = list(diag.trace_sample_sets(None, args)[args.tasks])
    args.qa2_answer_cue = True
    answer = list(diag.trace_sample_sets(None, args)[args.tasks])
    assert baseline == list(enumerate(samples(8)))
    assert answer == [(i, dict(row, input=row["input"] + "\nAnswer:")) for i, row in baseline]


@pytest.mark.parametrize("relocated", [False, True])
def test_select_multikey_replays_checks_saved_prompt_hashes(tmp_path, relocated):
    checkpoint = tmp_path / "current-mount" / "k12"
    recorded = tmp_path / "training-mount" / "k12" if relocated else checkpoint
    results = checkpoint / "evaluate"
    results.mkdir(parents=True)
    samples = [dict(index=i, input=f"Multikey prompt {i}", gen_prefix="Answer:", outputs=[str(i)]) for i in range(32)]
    hashes = [hashlib.sha256(diag.sample_prompt(sample).encode()).hexdigest() for sample in samples]
    oracle = [dict(kind="failure", index=i, prompt_hash=hashes[i], rescued=True, oracle_output=str(i))
              for i in (4, 5, 17, 19, 20, 22, 25)]
    paired = [dict(kind="sample", index=i, prompt_hash=h, target=[str(i)],
                   per_token=dict(correct=i in (11, 23, 29)), gi=dict(correct=i in (5, 19)))
              for i, h in enumerate(hashes)]
    for name, rows in (("oracle", oracle), ("paired", paired)):
        budget = dict(kind="budget", checkpoint=str(recorded), copy_pool_seed=0)
        summary = dict(kind="summary", pool_tokens_per_group=1024, prefill_chunk=0)
        path = results / f"first_merge_32k_multikey_1_{name}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in [budget, *reversed(rows), summary]), encoding="utf-8")

    args = SimpleNamespace(out=results / "retention.jsonl", checkpoint=checkpoint, samples=32)
    if relocated:
        with pytest.raises(ValueError, match=r"training-mount/k12.*--checkpoint-alias"):
            diag.select_multikey_replays(samples, args)
        args.checkpoint_alias = tmp_path / "different-mount" / "k12"
        with pytest.raises(ValueError, match="checkpoint differs"):
            diag.select_multikey_replays(samples, args)
        args.checkpoint_alias = recorded
    selected = diag.select_multikey_replays(samples, args)
    assert [i for i, _ in selected] == [4, 11, 17, 20, 22, 23, 25, 29]
    assert [i for i, row in selected if row["replay_reason"] == "gi_lost"] == [11, 23, 29]
    samples[29]["input"] += " changed"
    with pytest.raises(ValueError, match=hashes[29]):
        diag.select_multikey_replays(samples, args)
    samples[29]["input"] = "Multikey prompt 29"
    args.multikey_span = True
    args.copy_seed = 0
    selected = diag.select_multikey_replays(samples, args)
    assert [row["paired_record"]["prompt_hash"] for _, row in selected] == hashes
    assert [i for i, row in selected if row["replay_reason"] == "oracle_rescued_gi_wrong"] == [4, 17, 20, 22, 25]
    samples[31]["input"] += " changed"
    with pytest.raises(ValueError, match=hashes[31]):
        diag.select_multikey_replays(samples, args)


def test_multikey_evidence_finds_a_multiword_key_and_ignores_distractors():
    prompt = (
        "One of the special magic numbers for fast-train is: 7654321. "
        "One of the special magic numbers for quiet-contact lens is: 1234567. "
        "What is the special magic number for quiet-contact lens?"
    )
    ids = list(map(ord, prompt))
    offsets = [(i, i + 1) for i in range(len(ids))]
    sample = dict(index=12, outputs=["1234567"])

    evidence = diag.multikey_evidence(prompt, ids, offsets, sample)

    assert evidence["key"]["text"] == "quiet-contact lens"
    assert evidence["value"]["text"] == "1234567"
    assert evidence["key"]["positions"][0] == prompt.index("quiet-contact lens")
    assert evidence["value"]["token_ids"] == list(map(ord, "1234567"))
    with pytest.raises(RuntimeError, match=r"Multikey sample 12.*9999999.*needle sentence not found"):
        diag.multikey_evidence(prompt, ids, offsets, dict(sample, outputs=["9999999"]))


@pytest.mark.parametrize("mean_distortion,incoming_scores", [(False, [15., 1.]), (True, [7., 3.])])
def test_span_evicts_all_members_and_keeps_groups_isolated(mean_distortion, incoming_scores):
    from litgpt.log_kv_int8 import exact_prefix, read_exact_attention
    from test_log_kv_copy_pool import make_model
    from unused.niah_span import SpanPool

    model = make_model("cpu", 3)
    cache = model.transformer.h[0].attn.kv_cache
    evidence = dict(key=dict(positions=[10]), value=dict(positions=[11, 12]))
    pool = SpanPool(evidence, mean_distortion=mean_distortion)

    def candidates(pos, scores):
        positions = torch.tensor(pos)
        kv = torch.full((len(pos), 128), 3.)
        return [(positions, torch.full_like(positions, -1), torch.tensor(scores), kv, kv)]

    cache._copy_candidates = {(0, 0): candidates([10, 11, 12], [9., 2., 1.]),
                              (0, 1): candidates([11], [2.])}
    pool.commit(cache)
    report = pool.prefill_report(model, evidence)
    assert report["admitted_by_size"] == {3: 1, 1: 1}
    assert report["cells"][0]["key"]["multi_member_resident"] == dict(anchor=[10], neighbor=[])
    assert report["cells"][0]["value"]["multi_member_resident"] == dict(anchor=[], neighbor=[11, 12])

    cache._copy_candidates = {(0, 0): candidates([20, 21], incoming_scores)}
    pool.commit(cache)
    _, _, positions, valid = exact_prefix(cache, 3)
    assert positions[0, 0, valid[0, 0]].tolist() == [20, 21]
    assert positions[0, 1, valid[0, 1]].tolist() == [11]
    keys, values, read_valid = read_exact_attention(cache, 3)
    assert torch.equal(valid, read_valid)
    assert not keys[0, 0, 2].any() and not values[0, 0, 2].any()
    report = pool.prefill_report(model, evidence)
    assert report["cells"][0]["value"]["multi_member_admitted"]["neighbor"] == [11, 12]
    assert report["cells"][0]["value"]["multi_member_resident"]["neighbor"] == []

    cache.reset_parameters()
    new_pool = SpanPool(evidence)
    new_pool.commit(cache)
    assert new_pool.prefill_report(model, evidence)["resident_by_size"] == {2: 1}


def test_span_width_uses_only_nominated_original_positions():
    from unused.niah_span import form_spans

    args = ([110, 105, -1, 101, 97, 96, 100], [1., 3., 20., 2., 5., 4., 9.], 0, {101})
    spans = list(form_spans(*args))
    mean_spans = list(form_spans(*args, mean_distortion=True))
    assert [span.positions for span in spans] == [(100, 97), (96,), (105,), (110,)]
    assert [span.positions for span in mean_spans] == [span.positions for span in spans]
    assert mean_spans[0].priority == (7., spans[0].priority[1])


def test_span_records_prefill_then_decodes_with_live_policy():
    from litgpt import log_kv_copy_pool
    from test_log_kv_copy_pool import make_model
    from unused.niah_span import generate_with_spans

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = make_model("cpu", 2).transformer

        def forward(self, idx):
            cache = self.transformer.h[0].attn.kv_cache
            prefill = idx.size(-1) > 1
            pos = torch.tensor([1, 2] if prefill else [6, 7])
            kv = torch.ones((2, 128))
            scores = torch.tensor([2., 1.] if prefill else [3., 1.])
            cache._copy_candidates = {(0, 0): [(pos, torch.full_like(pos, -1), scores, kv, kv)]}
            log_kv_copy_pool.commit_candidates(cache)
            return cache.alpha_pos[cache.alpha_valid].tolist()

    model = Model()
    native_commit = log_kv_copy_pool.commit_candidates

    def generate_until(requests):
        assert len(requests) == 1
        assert model(torch.zeros((1, 6), dtype=torch.long)) == [1, 2]
        assert model(torch.zeros((1, 1), dtype=torch.long)) == [6, 7]
        return ["42"]

    lm = SimpleNamespace(model=model, generate_until=generate_until)
    evidence = dict(key=dict(positions=[1]), value=dict(positions=[2]))
    output, prefill = generate_with_spans(lm, object(), 6, evidence)
    assert output == "42"
    assert prefill["formed_by_size"] == {2: 1}
    assert prefill["cells"][0]["value"]["multi_member_resident"]["neighbor"] == [2]
    assert log_kv_copy_pool.commit_candidates is native_commit


def test_span_summary_counts_paired_changes_and_oracle_cases(tmp_path):
    budget = dict(persistent_cache_bytes=123, prefill_chunk=0, span_width=8)
    rows = []
    for i in range(32):
        baseline_correct = i >= 12
        span_correct = i in (0, 3, 5) or (baseline_correct and i != 20)
        prefill = dict(cells=[], formed_by_size={2: 1}, admitted_by_size={2: 1}, resident_by_size={2: 1})
        rows.append(dict(kind="sample", task="niah_multikey_1", ordinal=i, index=i, prompt_hash=str(i),
                         target=["42"], oracle_output="42", replay_reason="oracle_rescued_gi_wrong" if i < 5 else None,
                         per_token=dict(correct=baseline_correct, output="baseline", prefill_time_s=1.),
                         gi=dict(correct=False, output="gi"),
                         span=dict(correct=span_correct, output="span", prefill_time_s=1., prefill=prefill)))
    args = SimpleNamespace(multikey_span=True, qa2_dense=False, samples=32, tasks="niah_multikey_1",
                           out=tmp_path / "span.jsonl")
    diag.write_generation_probe(args, [(budget, rows[:16]), (budget, rows[16:])])
    summary = json.loads(args.out.read_text().splitlines()[-1])
    assert (summary["per_token_correct"], summary["span_correct"]) == (20, 22)
    assert (summary["rescued"], summary["lost"], summary["net"]) == (3, 1, 2)
    assert summary["rescued_indices"] == [0, 3, 5] and summary["lost_indices"] == [20]
    assert [case["index"] for case in summary["oracle_rescued_gi_wrong"]] == list(range(5))
    assert summary["oracle_cases_span_correct"] == 2
    assert summary["span_prefill"]["multi_member_resident_slots"] == 64


@pytest.mark.parametrize("name", ["alpha-sweep", "re-center", "smoke", "full", "trace"])
def test_original_multikey_probes_replay_prompts_and_pair_answers(tmp_path, monkeypatch, name):
    from contextlib import contextmanager

    from unused import niah_pool_replay, niah_recenter

    recenter = name != "alpha-sweep"
    pool_replay = name if name in ("smoke", "full") else None
    task = "niah_multikey_1"
    args = SimpleNamespace(multikey_alpha_sweep=not recenter, multikey_recenter=recenter,
                           copy_pool_replay=pool_replay, save_pool_trace=name == "trace",
                           qa2_dense=False, samples=32, tasks=task,
                           length=32768, max_new=128, copy_seed=0, checkpoint=tmp_path,
                           out=tmp_path / "first_merge_32k_multikey_1_alpha_sweep.jsonl")
    prompts = [dict(index=i, input=f"prompt {i}", outputs=["42"]) for i in range(args.samples)]
    original = diag.multikey_result_path(args, "paired")
    records = [dict(kind="budget", checkpoint=str(tmp_path), copy_pool_seed=0)]
    records.extend(dict(kind="sample", index=i, ordinal=i, target=["42"], prompt_tokens=5,
                        prompt_hash=hashlib.sha256(s["input"].encode()).hexdigest())
                   for i, s in enumerate(prompts))
    records.append(dict(kind="summary", prefill_chunk=0, pool_tokens_per_group=1024))
    original.write_text("\n".join(map(json.dumps, records)))
    monkeypatch.setattr(diag, "niah_samples", lambda *_: list(reversed(prompts)))
    selected = diag.trace_sample_sets(None, args)
    count = 1 if name == "smoke" else 32
    assert [ordinal for ordinal, _ in selected[task]] == list(range(count))
    assert [sample["input"] for _, sample in selected[task]] == [s["input"] for s in prompts[:count]]

    cache = SimpleNamespace(K_max=12, real_int8=True, copy_pool_tokens=1024, copy_pool_logit_bias=0.0)
    model = SimpleNamespace(transformer=SimpleNamespace(h=[SimpleNamespace(attn=SimpleNamespace(kv_cache=cache))]))
    lm = SimpleNamespace(model=model, tokenizer=None, log_kv_shared_tier=True, swa_window_size=None, checkpoint_dir=tmp_path,
                         _prefill_chunk=lambda: 0, cache_budget=dict(persistent_cache_bytes=123), gen_metrics=[])

    def set_cache_mode(lm, *, dense, pool_tokens):
        assert not dense and pool_tokens == 1024
        assert lm.log_kv_copy_pool_policy == "per_token" and lm.log_kv_copy_pool_seed == 0

    calls = []
    correct = ({False: {1, 2}, True: {0, 2, 3}} if recenter else {1.0: {1, 2}, 0.5: {0, 2, 3}, 0.25: {0, 1}})
    active = None

    @contextmanager
    def track(model_arg, caches, prompt_length, *, enabled):
        nonlocal active
        assert model_arg is model and caches == [cache] and prompt_length == 5
        active = enabled
        yield dict(prefill_reads=2, decode_reads=3) if enabled else {}
        active = None

    observed = []
    evidence = {"key": {"positions": [0]}, "value": {"positions": [1]}}

    @contextmanager
    def track_pool(model_arg, ids, evidence_arg, fingerprint, *, trace_path, run_replay):
        assert model_arg is model and active is False and len(ids) == 5 and evidence_arg == evidence
        observed.append(fingerprint)
        if name == "trace":
            assert trace_path.name == f"{fingerprint}.npz" and not run_replay
            yield {}
            return
        assert trace_path is None and run_replay
        cells = [dict(layer=0, group=0, key=dict(recent=[], singleton=[], pool=[0]),
                      value=dict(recent=[], singleton=[], pool=[]))]
        positions = {(0, 0, policy): kept for policy, kept in (("A", {0}), ("B", {1}), ("C", {0, 1}))}
        yield dict(stats={"flushes": 1, "checked_layer_groups": 1}, **niah_pool_replay.retention(cells, evidence, positions))

    def generate_until(requests):
        request, = requests
        alpha = math.exp(cache.copy_pool_logit_bias)
        policy = active if recenter else alpha
        calls.append((request.doc_id, policy))
        if recenter:
            assert alpha == 1 and policy in (False, True)
        assert request.args[1] == dict(max_gen_toks=128, do_sample=False)
        lm.gen_metrics.append(dict(truncated_prompt_tokens=0, prompt_len=5, prefill_time_s=1., generated_tokens=1,
                                   decode_time_s=0.))
        return ["42" if request.doc_id in correct[policy] else "wrong"]

    monkeypatch.setattr(diag, "set_trace_cache_mode", set_cache_mode)
    monkeypatch.setattr(niah_recenter, "recenter_probe", track)
    monkeypatch.setattr(diag, "prompt_ids", lambda sample, *_: (sample["input"], range(5), None))
    monkeypatch.setattr(diag, "multikey_evidence", lambda *args: evidence)
    monkeypatch.setattr(niah_pool_replay, "pool_replay_probe", track_pool)
    lm.generate_until = generate_until
    diag.write_generation_probe(args, [diag.generate_probe_samples(lm, args, selected)])
    assert calls == ([(0, False)] if name == "smoke" else
                     [(i, policy) for i in range(32)
                      for policy in (tuple(reversed(correct)) if recenter and i % 2 else correct)])
    assert cache.copy_pool_logit_bias == 0.0
    budget, *rows, summary = map(json.loads, args.out.read_text().splitlines())
    assert budget["copy_alphas"] == ([1.] if recenter else list(correct))
    assert budget["reference_jsonl"] == str(original)
    hashes = [r["prompt_hash"] for r in records[1:count + 1]]
    assert [row["prompt_hash"] for row in rows] == hashes
    assert observed == (hashes if pool_replay or name == "trace" else [])
    if name == "trace":
        assert "pool_replay" not in summary
        assert all((args.out.parent / row["pool_trace"]).name == f"{row['prompt_hash']}.npz" for row in rows)
    if pool_replay:
        summary_replay = summary["pool_replay"]
        assert summary_replay["checked_layer_groups"] == count
        assert summary_replay["exact"]["C"] == {"key": count, "value": count, "key_and_value": count}
        assert summary_replay["paired"]["A->B"]["key"] == dict(gained=0, lost=count, net=-count)
        assert summary_replay["paired"]["A->B"]["value"] == dict(gained=count, lost=0, net=count)
        assert [row["prompt_hash"] for row in summary_replay["changed_prompts"]] == hashes
    if name == "smoke":
        assert summary["prompt_hash"] == hashes[0] and "recenter" not in rows[0]
    elif recenter:
        assert summary["correct"] == {"per_token": 2, "recenter": 3}
        assert (summary["rescued_indices"], summary["lost_indices"], summary["net"]) == ([0, 3], [1], 1)
        assert summary["cache_events"]["prefill_reads"] == 64 and summary["cache_events"]["decode_reads"] == 96
    else:
        assert summary["correct_by_alpha"] == {"1": 2, "0.5": 3, "0.25": 2}
        assert [(p["rescued"], p["lost"], p["net"]) for p in summary["paired"]] == [(2, 1, 1), (1, 1, 0), (1, 2, -1)]

    prompts[0]["input"] = "changed prompt"
    with pytest.raises(ValueError, match="could not reproduce 1 original Multikey prompts by hash"):
        diag.trace_sample_sets(None, args)


def test_independent_multikey_samples_exclude_original_and_duplicate_hashes(tmp_path, monkeypatch):
    def sample(index):
        return dict(index=index, input=f"Multikey prompt {index}", gen_prefix="Answer:", outputs=[str(index)])

    original = [dict(kind="sample", prompt_hash=hashlib.sha256(diag.sample_prompt(sample(i)).encode()).hexdigest())
                for i in range(32)]
    args = SimpleNamespace(multikey_span_paired=True, tasks="niah_multikey_1", samples=64, length=32768,
                           checkpoint=tmp_path, copy_seed=0, out=tmp_path / "span_paired.jsonl")
    path = tmp_path / "first_merge_32k_multikey_1_paired.jsonl"
    budget = dict(kind="budget", checkpoint=str(tmp_path), copy_pool_seed=0)
    summary = dict(kind="summary", pool_tokens_per_group=1024, prefill_chunk=0)
    path.write_text("\n".join(json.dumps(row) for row in [budget, *original, summary]))

    def generate(task, tokenizer, length, count):
        assert (task, length, count) == (args.tasks, 32768, 96)
        assert random.random() == random.Random(1).random()
        return [sample(i) for i in (0, 34, 34, 14, *range(35, 98))]

    monkeypatch.setattr(diag, "niah_samples", generate)
    before = random.getstate()
    selected = list(diag.trace_sample_sets(None, args)[args.tasks])
    assert random.getstate() == before
    assert [ordinal for ordinal, _ in selected] == list(range(64))
    assert [row["index"] for _, row in selected] == list(range(34, 98))
    new_hashes = {row["prompt_hash"] for _, row in selected}
    assert len(new_hashes) == 64 and new_hashes.isdisjoint(row["prompt_hash"] for row in original)


def test_independent_span_pairs_runs_and_writes_both_prefill_snapshots(tmp_path, monkeypatch):
    from unused import niah_retention, niah_span

    def cell(key=(), value=()):
        return dict(layer=0, group=0, key=dict(exact=list(key)), value=dict(exact=list(value)))

    baseline_cells, span_cells = (
        [cell(key=[0], value=[1])],
        [cell(value=[1, 2])],
    )
    monkeypatch.setattr(niah_retention, "snapshot_evidence", lambda model, evidence: baseline_cells)
    monkeypatch.setattr(diag, "prompt_ids", lambda sample, *args: (sample["input"], [0, 1, 2], []))
    monkeypatch.setattr(diag, "multikey_evidence", lambda *args: dict(key=dict(positions=[0]), value=dict(positions=[1, 2])))

    class Model(torch.nn.Module):
        max_seq_length = 32768

        def forward(self, idx):
            return idx

    lm = SimpleNamespace(model=Model(), tokenizer=None, log_kv_shared_tier=True, swa_window_size=None,
                         checkpoint_dir=tmp_path, gen_metrics=[], _prefill_chunk=lambda: 0,
                         cache_budget=dict(copy_pool_policy="per_token", copy_pool_tokens_per_group=1024,
                                           copy_pool_seed=0, persistent_cache_bytes=123))
    calls = []

    def generate(policy, request):
        i = request.doc_id
        calls.append((i, policy))
        lm.model(torch.zeros((1, 3), dtype=torch.long))
        lm.gen_metrics.append(dict(truncated_prompt_tokens=0, prompt_len=3, prefill_time_s=1., generated_tokens=1))
        if policy == "span_mean":
            return "42" if i in (0, 1) or i >= 4 else "wrong"
        return "42" if (i == 0 and policy == "span") or (i >= 1 and policy == "per_token") or i >= 3 else "wrong"

    lm.generate_until = lambda requests: [generate("per_token", requests[0])]
    def generate_span(lm, request, *_, mean_distortion):
        return generate("span_mean" if mean_distortion else "span", request), dict(cells=span_cells)

    monkeypatch.setattr(niah_span, "generate_with_spans", generate_span)

    def set_cache_mode(lm, *, dense, pool_tokens):
        assert not dense and pool_tokens == 1024
        assert lm.eval_prefill_chunk == 0 and lm.log_kv_copy_pool_seed == 0
        assert lm.log_kv_copy_pool_policy == "per_token"

    monkeypatch.setattr(diag, "set_trace_cache_mode", set_cache_mode)
    task = "niah_multikey_1"
    args = SimpleNamespace(multikey_span_paired=True, samples=64, tasks=task, qa2_dense=False, copy_seed=0,
                           max_new=128, length=32768, checkpoint=tmp_path,
                           out=tmp_path / "first_merge_32k_multikey_1_span_paired.jsonl")
    samples = []
    for i in range(args.samples):
        prompt = f"sample {i}"
        samples.append((i, dict(index=i, input=prompt, outputs=["42"],
                                prompt_hash=hashlib.sha256(prompt.encode()).hexdigest())))
    first = diag.generate_probe_samples(lm, args, {task: samples[::2]})
    second = diag.generate_probe_samples(lm, args, {task: samples[1::2]})
    assert calls[:2] == [(0, "per_token"), (0, "span")]
    assert calls[64:66] == [(1, "span"), (1, "per_token")]
    diag.write_generation_probe(args, [second, first])
    budget, *rows, summary = map(json.loads, args.out.read_text().splitlines())
    assert budget["span_width"] == 8 and budget["copy_pool_policies"] == ["per_token", "span"]
    assert len(rows) == 64 and summary["prompt_hash_overlap"] == 0 and summary["reference_samples"] == 32
    assert (summary["rescued"], summary["lost"], summary["net"]) == (1, 2, -1)
    assert summary["rescued_indices"] == [0] and summary["lost_indices"] == [1, 2]
    assert rows[1]["per_token"]["prefill"]["cells"] == baseline_cells
    assert rows[1]["span"]["prefill"]["cells"] == span_cells
    assert rows[1]["prefill_delta"] == [dict(layer=0, group=0, key=dict(gained=[], lost=[0]),
                                             value=dict(gained=[2], lost=[]))]

    paired_path = args.out
    args.out = tmp_path / "first_merge_32k_multikey_1_span_mean.jsonl"
    args.multikey_span_paired = False
    args.multikey_span_mean = True

    def rebuild(task_name, tokenizer, length, count):
        assert (task_name, length, count) == (task, 32768, 96)
        assert random.random() == random.Random(1).random()
        return [dict(sample, index=100 + i) for i, sample in reversed(samples)]

    monkeypatch.setattr(diag, "niah_samples", lambda *a: rebuild(*a)[1:])
    with pytest.raises(ValueError, match="could not reproduce 1 span-paired prompts by hash"):
        diag.trace_sample_sets(None, args)
    monkeypatch.setattr(diag, "niah_samples", rebuild)
    replay = diag.trace_sample_sets(None, args)
    calls.clear()
    diag.write_generation_probe(args, [diag.generate_probe_samples(lm, args, replay)])
    assert calls == [(i, "span_mean") for i in range(64)]
    mean_budget, *mean_rows, mean_summary = map(json.loads, args.out.read_text().splitlines())
    assert mean_budget["copy_pool_policy"] == "span_mean"
    assert [row["prompt_hash"] for row in mean_rows] == [row["prompt_hash"] for row in rows]
    assert mean_summary["reference_jsonl"] == str(paired_path)
    assert (mean_summary["per_token_correct"], mean_summary["span_correct"], mean_summary["span_mean_correct"]) == (63, 62, 62)
    assert (mean_summary["rescued"], mean_summary["lost"], mean_summary["net"]) == (1, 2, -1)
    assert mean_summary["vs_span"] == dict(rescued=1, lost=1, net=0, rescued_indices=[1], lost_indices=[3])
    assert mean_summary["original_rescues_retained"] == dict(count=1, total=1, indices=[0])
    assert mean_summary["original_regressions_recovered"] == dict(count=1, total=2, indices=[1])
    assert mean_summary["new_regressions"] == dict(count=1, indices=[3])


def test_retention_observes_live_pool_admission_and_eviction():
    from litgpt import log_kv_copy_pool
    from test_log_kv_copy_pool import make_model
    from unused.niah_retention import record_retention

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = make_model("cpu", 2).transformer

        def forward(self, idx):
            cache = self.transformer.h[0].attn.kv_cache
            cache.level_w[0, 0, 0, 0, 0] = 1
            cache.level_p_lo[0, 0, 0, 0, 0] = 5
            for positions, scores in (([1, 2, 3], [4., 2., 1.]), ([4], [8.])):
                pos = torch.tensor(positions)
                kv = torch.ones((len(pos), 128))
                cache._copy_candidates = {(0, 0): [(pos, torch.full_like(pos, -1), torch.tensor(scores), kv, kv)]}
                log_kv_copy_pool.commit_candidates(cache)
            cache._copy_candidates = None
            return idx

    model = Model()
    evidence = dict(key=dict(positions=[1, 2]), value=dict(positions=[3, 4, 5]))
    with record_retention(model, 6, evidence) as cells:
        model(torch.zeros((1, 6), dtype=torch.long))
    first, other = cells
    assert first["key"] == dict(exact=[1], recent=[], singleton=[], pool=[1], nominated=[1, 2],
                                never_admitted=[], evicted=[2])
    assert first["value"] == dict(exact=[4, 5], recent=[], singleton=[5], pool=[4], nominated=[3, 4],
                                  never_admitted=[3], evicted=[])
    assert not other["key"]["nominated"]


def test_evidence_oracle_replays_real_copy_admission_at_fixed_capacity():
    from litgpt import log_kv_copy_pool
    from test_log_kv_copy_pool import make_model

    model = make_model("cpu", 2)
    cache = model.transformer.h[0].attn.kv_cache
    request = SimpleNamespace(task_name="niah_multikey_1", doc_id=0, args=("complete prompt", {"max_gen_toks": 8}),
                              evidence=[dict(positions=[3]), dict(positions=[4])])

    class LM:
        _device = torch.device("cpu")

        def generate_until(self, requests):
            assert requests == [request]
            positions = torch.arange(1, 5)
            kv = torch.ones(4, 128)
            cache._copy_candidates = {(0, 0): [(positions, torch.full_like(positions, -1),
                                               torch.tensor([10., 9., 1., 2.]), kv, kv)]}
            log_kv_copy_pool.commit_candidates(cache)
            kept = set(cache.alpha_pos[cache.alpha_valid].tolist())
            return ["answer" if kept == {3, 4} else "miss"]

    lm = LM()
    assert lm.generate_until([request]) == ["miss"]
    result = diag.replay_evidence_oracle(lm, request, 4, "answer", "miss", ["answer"])
    assert result["rescued"] is True and result["prompt"] == "complete prompt"
    assert cache.alpha_valid.sum() == 2


def test_pool_policies_report_cutoff_whole_value_and_uniform_expectation(monkeypatch):
    monkeypatch.setattr(diag, "COPY_BUDGETS", (2, 4))
    trace = diag.FirstMergeTrace({0, 1, 2, 3, 4, 5}, 6)
    cache = type("Cache", (), {"token_count": 6, "L_alloc": 3})()
    trace.layers = {cache: 0}
    trace.record(cache, 0, 0, 0, [(1, 0, 0), (1, 1, 1)], [(0, 2), (0, 2)], (2, {0: [], 1: []}))
    trace.record_tier(cache, 0, 0, [(1, 2, 2), (1, 3, 3)], [(0, 2), (0, 2)])
    snapshot = [dict(layer=0, group=0, position=i, first_merge=trace.events.get((0, 0, i))) for i in range(6)]
    needles = [dict(key=[4], value=[0, 1]), dict(key=[5], value=[2, 3])]
    report, = diag.simulate_copy_pools(trace, snapshot, needles)
    assert report["candidates_by_site"] == {"beta": 2, "shared_tier": 2}
    results = {(r["budget"], r["policy"]): r for r in report["pools"]}
    per_token = results[2, "per_token"]
    assert per_token["tied_value_tokens"] == 4
    assert per_token["kept_tied_value_tokens"] == 2
    assert per_token["expected_random_coverage"] == per_token["merged_value_coverage"] == 0.5
    assert results[4, "per_token"]["whole_values"] == [True, True]
    assert results[4, "one_per_pair"]["whole_values"] == [False, False]
    assert all(r["first_merge"]["pair_same_value"] for r in snapshot if r["first_merge"])


def fake_trace_worker(device, args, cfg, hf_dir, samples, conn):
    with conn:
        stats = diag.trace_stats(samples)
        fingerprints = {}
        for task, rows in samples.items():
            assert [ordinal for ordinal, _ in rows] == list(range(device, 4, 2))
            stats[task].update(screened=len(rows), dense_correct=len(rows), logkv_tested=len(rows))
            for ordinal, _ in rows:
                if ordinal != 2:
                    fingerprints[task, ordinal] = f"{task}-{0 if ordinal == 1 else ordinal}"
        conn.send((dict(kind="budget", checkpoint=args.checkpoint), stats, fingerprints))
        selected = conn.recv()
        conn.send([
            (key, dict(kind="failure", task=key[0], index=key[1], device=device, copy_pools=[
                dict(layer=0, group=0, merged_value_positions=[1, 2, 3], pools=[
                    dict(policy="per_token", budget=256, merged_value_coverage=1 / 3,
                         lift_over_random=4., kept_value_positions=[1])
                ])
            ])) for key in selected
        ])


def test_parallel_trace_shards_samples_and_caps_distinct_misses_globally(tmp_path, monkeypatch):
    monkeypatch.setattr(diag, "first_merge_worker", fake_trace_worker)
    monkeypatch.setattr(diag, "niah_samples", lambda *args: list(range(4)))
    args = SimpleNamespace(tasks="niah_single_2,niah_single_3", length=32768, samples=4, failures=2,
                           out=tmp_path / "trace.jsonl", checkpoint="fixed")
    diag.trace_first_merges_parallel(args, {}, "", None, [0, 1])
    budget, *failures, summary = [json.loads(line) for line in args.out.read_text().splitlines()]
    assert budget["devices"] == [0, 1]
    assert [(row["task"], row["index"], row["device"]) for row in failures] == [
        ("niah_single_2", 0, 0), ("niah_single_2", 3, 1), ("niah_single_3", 0, 0), ("niah_single_3", 3, 1)
    ]
    assert summary["tasks"]["niah_single_2"] == dict(screened=4, dense_correct=4, logkv_tested=4, traced_failures=2)
    assert summary["independent_misses"] == 4
    assert summary["coverage_bar"] == "met"


def fake_multi_node_trace_worker(device, args, node, hf_dir, samples, conn):
    with conn:
        assert not dist.is_initialized()
        task, = samples
        rows = samples[task]
        assert [ordinal for ordinal, _ in rows] == list(range(node + device, 8, 3))
        counts = dict(screened=len(rows), dense_correct=len(rows), logkv_tested=len(rows), traced_failures=0)
        conn.send((dict(kind="budget"), {task: counts}, {(task, ordinal): str(sample) for ordinal, sample in rows}))
        conn.send([(key, dict(kind="failure", task=task, index=key[1], node=node, device=device, copy_pools=[]))
                   for key in conn.recv()])


def run_trace_on_two_nodes(rank, root):
    def make_samples(task, tokenizer, length, count):
        assert rank == 0 and count == 8
        return list(range(count))

    diag.first_merge_worker = fake_multi_node_trace_worker
    diag.niah_samples = make_samples
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        devices = [0] if rank == 0 else [0, 1]
        args = SimpleNamespace(tasks="niah_single_2", length=32768, samples=None, failures=2,
                               out=root / "trace.jsonl", devices="auto", device="cuda")
        def check_devices():
            if rank == 1:
                raise ValueError("no CUDA GPUs are visible")
            return devices

        diag.visible_trace_devices = check_devices
        torch.cuda.is_available = lambda: True
        with pytest.raises(SystemExit, match="node rank 1: no CUDA GPUs are visible"):
            diag.check_trace_startup(args, None)
        diag.visible_trace_devices = lambda: devices
        devices = diag.check_trace_startup(args, None)
        diag.trace_first_merges_parallel(args, rank, "", None, devices)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_trace_uses_all_nodes_with_overlapping_local_device_ids(tmp_path):
    torch.multiprocessing.spawn(run_trace_on_two_nodes, args=(tmp_path,), nprocs=2, join=True)
    budget, *failures, summary = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert budget["devices_by_node"] == [[0], [0, 1]]
    assert [(row["index"], row["node"], row["device"]) for row in failures] == [(0, 0, 0), (1, 1, 0)]
    assert summary["tasks"]["niah_single_2"] == dict(screened=8, dense_correct=8, logkv_tested=8, traced_failures=2)


def test_trace_detects_visible_allocated_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("MA_NUM_GPUS", "8")
    monkeypatch.delenv("GPUS_PER_NODE", raising=False)
    assert diag.visible_trace_devices() == [0, 1, 2, 3]
    monkeypatch.setenv("MA_NUM_GPUS", "3")
    assert diag.visible_trace_devices() == [0, 1, 2]
    monkeypatch.setenv("GPUS_PER_NODE", "2")
    assert diag.visible_trace_devices() == [0, 1]
    monkeypatch.setenv("GPUS_PER_NODE", "4")
    with pytest.raises(ValueError, match="must be within 1..3"):
        diag.visible_trace_devices()


def test_serial_screen_only_replays_dense_correct_misses(tmp_path, monkeypatch):
    task = "niah_single_2"
    samples = [dict(index=i, outputs=["needle"]) for i in range(4)]
    monkeypatch.setattr(diag, "niah_samples", lambda *args: samples)
    monkeypatch.setattr(diag, "first_merge_budget", lambda lm, args: dict(kind="budget"))
    monkeypatch.setattr(diag, "prompt_ids", lambda sample, *args: (str(sample["index"]), [1], [(0, 1)]))
    monkeypatch.setattr(diag, "locate", lambda *args, **kwargs: ([], 0))
    monkeypatch.setattr(diag, "trace_failure", lambda lm, args, case: dict(kind="failure", task=task,
                        index=case[0].doc_id, copy_pools=[]))
    calls = []

    class LM:
        log_kv_dense_mode = True
        model = SimpleNamespace(clear_kv_cache=lambda: None, max_seq_length=10)
        tokenizer = None
        cache_budget = {}

        def _set_eval_cache(self):
            pass

        def generate_until(self, requests):
            index = requests[0].doc_id
            calls.append((self.log_kv_dense_mode, index))
            correct = (index != 0) if self.log_kv_dense_mode else (index == 1)
            return ["needle" if correct else "miss"]

    args = SimpleNamespace(tasks=task, length=8, max_new=2, samples=4, failures=1, out=tmp_path / "trace.jsonl")
    diag.trace_first_merges(LM(), None, args)
    _, failure, summary = [json.loads(line) for line in args.out.read_text().splitlines()]
    assert failure["index"] == 2
    assert calls == [(True, 0), (True, 1), (True, 2), (True, 3), (False, 1), (False, 2)]
    assert summary["coverage_bar"] == "inconclusive"
