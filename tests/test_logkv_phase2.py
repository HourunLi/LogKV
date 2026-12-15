"""CPU checks for Pair 1 inputs, non-committing load diagnostics and the paired report."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import logkv_phase2 as phase
from logkv_phase2 import CUT, FLUSH, LENGTH, ORDERS, bg, p1
from litgpt.log_kv_phase2 import MergeCounts, load_shadow, observe_load


def inputs(tmp_path):
    docs = []
    for i in range(4):
        path = tmp_path / f"{i}.txt"
        path.write_text(str(i))
        docs.append((str(path), [2 * i] * CUT + [2 * i + 1] * CUT))
    prompts, meta = bg.crossed_inputs(docs)
    tokenizer = SimpleNamespace(encode=lambda text, **kw: np.array(docs[int(text)][1]))
    return prompts, meta, tokenizer


def test_reference(tmp_path):
    prompts, meta, tokenizer = inputs(tmp_path)
    new, seqs = phase.pair_inputs(meta, tokenizer)
    assert new == prompts[:4] * 2
    assert [s["arm"] for s in seqs] == ["B"] * 4 + ["E"] * 4
    meta["sequences"][1]["sha256"] = "bad"
    with pytest.raises(ValueError, match="prompt mismatch"):
        phase.pair_inputs(meta, tokenizer)
    meta["sources"]["1A"]["hashes"].reverse()
    with pytest.raises(ValueError, match="span hash"):
        phase.pair_inputs(meta, tokenizer)


def test_orphan_moves_pin_seeds_direct_and_mask_inactive():
    ids = np.array([0, 0, 0, 0, 0, 1], dtype=np.int8)
    r = load_shadow(ids, np.array([True, True, False, False, False, False]), [5],
                    np.array([True, False, False]), np.array([[1., 3., 0.]] * 6), 2.)
    assert r["counts"] == [5, 1, 0] and r["shadow_counts"] == [3, 3, 0]
    assert r["movable"] == 3 and r["moved"] == r["extra"] == 2
    assert r["lower_gap"] == r["next_gap"] == 1 and r["new_mass"] == 1
    assert ids.tolist() == [0, 0, 0, 0, 0, 1]
    r = load_shadow(ids, np.ones(6, dtype=bool), [], np.ones(3, dtype=bool), np.zeros((6, 3)), 1.)
    assert r["moved"] == 0 and r["orphan_load"]["effective"] is None


def test_sorted_direct_and_fused_replay():
    actual = torch.tensor([[[0, 0, 1]]], dtype=torch.int8)
    perm = torch.tensor([[2, 0, 1]])
    args = actual.numpy(), np.ones((1, 1, 2), bool), perm.numpy(), torch.ones(1, 1)
    trace = dict(direct=torch.tensor([[[False, True, False]]]), distances=torch.ones(1, 1, 3, 2))
    assert observe_load(*args, trace, None, None)[0]["direct"] == [0, 1]

    def fast(*args, details):
        details.zero_()
        details[..., 2, 1] = 1
        return actual

    tensors = torch.zeros(1, 1, 3, 4), None, perm, None, torch.ones(1, 1, 2, 4)
    assert observe_load(*args, {}, fast, tensors)[0]["direct"] == [0, 1]
    with pytest.raises(ValueError, match="changed assignments"):
        observe_load(*args, {}, lambda *a, **kw: actual + 1, tensors)


def test_deferred_tier_counts_owner_not_inserter():
    cache = SimpleNamespace(n_groups=1, K_max=2, tier_cluster=torch.tensor([[[0, 0, 1, 1]]]),
                            level_p_lo=torch.tensor([[[[[0, 3]], [[7, 8]]]]]))
    counts = MergeCounts(cache, 5)
    steps = torch.empty((2, 2), dtype=torch.int32)
    counts.jobs.append(([(0, 0, 1)], [2], torch.tensor([10, 11]), steps))
    steps[:] = torch.tensor([[0, 1], [2, 3]])
    cache.tier_cluster[0, 0, 1] = 1
    cache.level_p_lo[0, 0, :, -1, 1] = torch.tensor([10, 11])
    r = counts.finish(cache)[0]
    assert r["tier"] == [1, 1] and r["tier_prefix"] == [1, 0]


@pytest.mark.parametrize("historical", [False, True])
def test_shadow_does_not_change_forward(monkeypatch, tmp_path, historical):
    from litgpt.config import Config
    from litgpt.model import GPT
    import litgpt.log_kv_routing_diag as diag

    monkeypatch.setattr(diag, "_diag", None)
    torch.manual_seed(18)
    tokens = torch.arange(128)[None] % 32
    model = GPT(Config(block_size=128, n_layer=1, n_embd=256, n_head=2, n_query_groups=2,
                       padded_vocab_size=32)).eval()
    for enabled in (False, True):
        folder = tmp_path / str(enabled)
        monkeypatch.setenv("LOGKV_P1_DIR", str(folder))
        monkeypatch.setenv("LOGKV_P1_PHASE2", str(int(enabled)))
        monkeypatch.setenv("LOGKV_P1_SHADOW_LAYERS", "0")
        monkeypatch.setenv("LOGKV_GATE_BOUNDARY", "64")
        model.set_log_kv_cache(
            1, device="cpu", dtype=torch.float32, B=128, B_prime=8, recent_size=8, prefill_block=8,
            second_order_scale=0., semantic_clusters=True, cluster_k_max=3, semantic_anchor_mode="post_rope_mean",
            semantic_flush_granularity=8, beta_adaptive_merge=True, gamma_level0_reinsert=True,
            gamma_level_slack=0, budget_mode="direct_int8", storage_bits=8, shared_tier=True,
            semantic_replay_updates=True, copy_pool_tokens=2, semantic_s_h=100.,
            semantic_seed_mode="historical_aware" if historical else "legacy", semantic_lambda_seed=3.)
        with torch.inference_mode():
            logits = model(tokens, input_pos=torch.arange(128), input_pos_maxp1=128, lm_head_start=127)
        events = p1.records(folder, "dispatch")
        shadow = p1.records(folder, "shadow")
        hashes = [e["assignment_sha256"] for e in events]
        if not enabled:
            baseline = logits, hashes, shadow
            assert all("loads" not in e for e in events)
        else:
            assert torch.equal(logits, baseline[0]) and hashes == baseline[1]
            assert len(shadow) == 30 and all(x["match"] for x in shadow)
            assert sum(sum(x["merges"]["beta_prefix"]) for x in shadow) > 0
            for x in shadow:
                for name in phase.SOURCES:
                    assert sum(x[name + "_by_cluster"]) == pytest.approx(x[name])
            assert all(x["suffix_k_energy"] > 0 for x in shadow if x["flush"] >= 8)
            assert all({k: x[k] for k in old} == old for x, old in zip(shadow, baseline[2]))
            assert all(sum(lane["counts"]) == 8 for e in events for lane in e["loads"])
        model.clear_kv_cache()


def test_full_report(tmp_path, monkeypatch):
    """Full-size synthetic log, very large L32 energy. An improvement confined to L0 must survive."""
    _, meta, tokenizer = inputs(tmp_path)
    _, seqs = phase.pair_inputs(meta, tokenizer)
    configs = phase.arm_configs(dict(log_kv_semantic_seed_mode="legacy", log_kv_semantic_seed_stop=False,
                                log_kv_semantic_lambda_attach=1, log_kv_cluster_lambda_rel=1,
                                log_kv_semantic_novelty_dispatch=False, log_kv_budget_mode="direct_int8",
                                log_kv_shared_tier=True, log_kv_copy_pool_tokens=1024,
                                log_kv_copy_pool_policy="per_token", log_kv_cluster_k_max=24), "winner.json")
    p1.write(tmp_path / "boundaries.json", dict(phase=2, sequences=seqs, configs=configs, flush_tokens=FLUSH))
    p1.write(tmp_path / "winner.json", {"s_h": [[1.] * 8] * 36})
    logs = dict(prompts=[dict(tokens=LENGTH, sha256=s["sha256"]) for s in seqs], shadow=[], dispatch=[])
    routes = {}
    for s in range(8):
        for f in range(15):
            active = 24 if s < 4 else 21 + int(f >= 8)
            before = 0 if not f else active - int(f == 8 and s >= 4)
            ids = np.arange(FLUSH) % active
            lane = load_shadow(ids, np.zeros(FLUSH, bool), list(range(before, active)), np.arange(24) < before,
                               np.ones((FLUSH, 24)), 1.)
            for layer in range(36):
                logs["dispatch"].append(dict(layer=layer, start=f*FLUSH, valid=FLUSH*8,
                    active_after=[[active]*8], assignment_sha256=str(f), loads=[lane]*8, opened=8*(active-before)))
                r = dict(n_tokens=FLUSH, min_pos=f*FLUSH, max_pos=(f+1)*FLUSH-1, K_max=24, seed_stop=s>=4,
                         historical=s>=4, active_before=before, r2=1., seed_r2=3., routing_state_sha256="ok",
                         winner_unchanged=1, changed_direct=0, changed_orphan=0, lost_admission=0, threshold_band=0,
                         semantic_admission=0, admission_rate=0, n_orphan=FLUSH, s_winner_p50=1, semantic_min_p50=1,
                         semantic_min_p90=1, semantic_min_p99=1, nn_nonzero_p50=1, novel_frac=0, nn_zero_frac=0,
                         semantic_max_n=1, mean_excess=0, conditional_excess=None)
                for g in range(8):
                    routes[layer, g, s, f] = r
                    if layer not in p1.LAYERS:
                        continue
                    mass = (f + 1) * FLUSH
                    row = dict(layer=layer, g=g, seq=s, flush=f, mass=mass, prefix_mass=min(mass, CUT),
                               suffix_mass=max(0, mass-CUT), mixed_mass=0, match=True, private=2, shared=3,
                               copies=4, cache_bytes=500, merges={k: [0]*24 for k in
                               ("beta", "tier", "beta_prefix", "tier_prefix")})
                    energy = 1e6 if layer == 32 else 10.
                    suffix = energy if f >= 8 else 0.
                    for key in ("k", "v"):
                        err = suffix * (.1 if s == 5 and layer == 0 else .2)
                        row.update({"prefix_"+key: 1., "suffix_"+key: err, "prefix_"+key+"_energy": energy,
                                    "suffix_"+key+"_energy": suffix, "mix_"+key: 0,
                                    key+"_ideal": 1+err, key+"_realized": 1+err})
                    logs["shadow"].append(row)
    monkeypatch.setattr(p1, "records", lambda folder, name: logs[name])
    monkeypatch.setattr(p1.smoke, "table", lambda folder, name: routes.copy())
    phase.report(tmp_path)
    with (tmp_path / "paired.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    row = next(x for x in rows if x["d"] == "0" and x["layer"] == "ALL5" and x["metric"] == "suffix_v")
    assert float(row["AB"]) == pytest.approx(-.02)
    assert float(row["interaction"]) == pytest.approx(-.01)
    assert "E AB 6" in (tmp_path / "phase2_report.txt").read_text()
    logs["dispatch"][15*36]["assignment_sha256"] = "bad"
    with pytest.raises(ValueError, match="prefix assignment"):
        phase.report(tmp_path)
