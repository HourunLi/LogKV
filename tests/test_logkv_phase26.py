"""Seven-flush policy replica. No checkpoint or GPU needed."""
import pytest
import torch

from logkv_phase2 import SOURCES, p1


def test_independent_trajectory(monkeypatch, tmp_path):
    from litgpt.config import Config
    from litgpt.model import GPT
    import litgpt.log_kv_routing_diag as diag

    torch.manual_seed(18)
    tokens = torch.randint(32, (1, 128))
    model = GPT(Config(block_size=128, n_layer=1, n_embd=256, n_head=2, n_query_groups=2,
                       padded_vocab_size=32)).eval()
    monkeypatch.setenv("LOGKV_P1_PHASE2", "1")
    monkeypatch.setenv("LOGKV_P1_SHADOW_LAYERS", "0")
    monkeypatch.setenv("LOGKV_GATE_BOUNDARY", "64")
    for enabled in (False, True):
        folder = tmp_path / str(enabled)
        monkeypatch.setenv("LOGKV_P1_DIR", str(folder))
        monkeypatch.setenv("LOGKV_ROUTING_DIAG_DIR", str(folder / "stage1"))
        monkeypatch.setenv("LOGKV_ROUTING_DIAG_NN_STRIDE", "1")
        monkeypatch.setattr(diag, "_diag", None)
        monkeypatch.setenv("LOGKV_P1_PHASE26", str(int(enabled)))
        model.set_log_kv_cache(
            1, device="cpu", dtype=torch.float32, B=128, B_prime=8, recent_size=8, prefill_block=8,
            second_order_scale=0., semantic_clusters=True, cluster_k_max=3, semantic_anchor_mode="post_rope_mean",
            semantic_flush_granularity=8, beta_adaptive_merge=True, gamma_level0_reinsert=True,
            gamma_level_slack=0, budget_mode="direct_int8", storage_bits=8, shared_tier=True,
            semantic_replay_updates=True, copy_pool_tokens=2, semantic_s_h=1., semantic_seed_mode="legacy")
        with torch.inference_mode():
            logits = model(tokens, input_pos=torch.arange(128), input_pos_maxp1=128)
        events = p1.records(folder, "dispatch")
        prod = p1.records(folder, "shadow")
        assert len(events) == 15 and len(prod) == 30
        routes = p1.smoke.table(folder / "stage1", "routing_diag")
        assert len(routes) == 30
        for e in events:
            del e["decision_ms"]
        if not enabled:
            baseline = logits, events, prod, routes
            assert not (folder / "lb.jsonl").exists()
        else:
            assert torch.equal(logits, baseline[0]) and events == baseline[1] and routes == baseline[3]
            assert all({k: x[k] for k in old} == old for x, old in zip(prod, baseline[2]))
            rows = p1.records(folder, "lb")
            assert len(rows) == 14
            for r in rows:
                g, f = r["g"], r["flush"]
                b = prod[2*f+g]
                assert 8 <= f <= 14 and r["prefix_mass"] == 64 and r["suffix_mass"] == (f-7)*8
                assert r["cache_bytes"] == b["cache_bytes"] and sum(r["levels"]) == r["private"]
                if f == 8:
                    assert r["load"] == events[f]["loads"][g]
                    assert r["provisional_sha256"] == events[f]["assignment_sha256"]
                    assert r["changed"] == r["load"]["moved"]
                for name in SOURCES:
                    assert sum(r[name+"_by_cluster"]) == pytest.approx(r[name])
                    assert r[name+"_energy"] == pytest.approx(b[name+"_energy"])
            assert any(r["load"]["moved"] > 0 for r in rows[:2])
            assert any(r["provisional_sha256"] != events[r["flush"]]["assignment_sha256"] for r in rows[2:])
            assert any(r["prefix_v"] != prod[2*r["flush"]+r["g"]]["prefix_v"] for r in rows)
        model.clear_kv_cache()


def test_token_destinations():
    import numpy as np
    from litgpt.log_kv_phase2 import load_shadow

    ids = np.array([0, 0, 0, 0, 0, 1], dtype=np.int8)
    dest = np.empty_like(ids)
    args = (ids, np.array([True, True, False, False, False, False]), [5],
            np.array([True, False, False]), np.array([[1., 3., 0.]] * 6), 2.)
    expected = load_shadow(*args)
    assert load_shadow(*args, destinations=dest) == expected
    assert dest.tolist() == [0, 0, 1, 1, 0, 1] and ids.tolist() == [0]*5 + [1]
    with pytest.raises(ValueError, match="independent"):
        load_shadow(*args, destinations=ids)


def test_full_report(tmp_path):
    import csv
    import json
    from collections import defaultdict
    import logkv_phase26 as phase
    from logkv_boundary_gate import CUT, FLUSH, LENGTH, ORDERS, crossed_inputs, merge_workers

    _, meta = crossed_inputs([(str(i), [2*i]*CUT + [2*i+1]*CUT) for i in range(4)])
    seqs = [dict(s, arm="B") for s in meta["sequences"][:4]]
    ref = tmp_path / "ref"
    ref.mkdir()
    prompts = [dict(tokens=LENGTH, sha256=s["sha256"]) for s in seqs]
    all_dispatch = []

    def write(folder, name, rows):
        (folder / (name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))

    for s in range(4):
        gpu = tmp_path / f"gpu{s}"
        (gpu / "stage1").mkdir(parents=True)
        logs = defaultdict(list)
        write(gpu, "prompts", [prompts[s]])
        mass = {arm: [0]*24 for arm in ("shadow", "lb")}
        for f in range(15):
            counts = [128, 0, 32, 103]+[85]*19+[170] if f >= 8 else [86]*8+[85]*16
            target = counts.copy()
            if f >= 8:
                target[:3] = [96, 16, 48]
            load = dict(counts=counts, shadow_counts=target, moved=32, extra=8., direct=[0]*24,
                        orphan=counts, opened=[])
            assert sum(counts) == FLUSH
            for layer in range(36):
                logs["dispatch"].append(dict(layer=layer, start=f*FLUSH, valid=FLUSH*8,
                    active_after=[[24]*8], assignment_sha256=str(f), loads=[load]*8))
                route = dict(rank=0, b=0, seq=0, layer=layer, flush=f, n_tokens=FLUSH, min_pos=f*FLUSH,
                             max_pos=(f+1)*FLUSH-1, K_max=24, seed_stop=False, historical=False,
                             active_before=24 if f else 0, r2=1., routing_state_sha256="ok",
                             winner_unchanged=1, changed_direct=0, changed_orphan=0, lost_admission=0,
                             threshold_band=0, semantic_admission=0, admission_rate=0, n_orphan=FLUSH,
                             s_winner_p50=1, semantic_min_p50=1, semantic_min_p90=1, semantic_min_p99=1,
                             nn_nonzero_p50=1, novel_frac=0, nn_zero_frac=0, semantic_max_n=1,
                             mean_excess=0, conditional_excess=None)
                logs["stage1/routing_diag_rank0"].extend(dict(route, g=g) for g in range(8))
            for arm in ("shadow", "lb"):
                mass[arm] = [a+b for a, b in zip(mass[arm], counts if arm == "shadow" else target)]
                if f < 8 and arm == "lb":
                    continue
                l0, l1, spill = map(sum, zip(*map(phase.occupancy, mass[arm])))
                for layer in p1.LAYERS:
                    row = dict(seq=0, layer=layer, flush=f, mass=(f+1)*FLUSH, prefix_mass=min(f+1, 8)*FLUSH,
                               suffix_mass=max(0, f-7)*FLUSH, mixed_mass=0, width=356, levels=[l0,l1],
                               private=l0+l1, shared=min(24*356, spill), copies=1024, cache_bytes=1000,
                               merges={k: [int(f>=8)]*24 for k in ("beta","tier","beta_prefix","tier_prefix")})
                    if arm == "shadow":
                        row.update(match=True)
                    else:
                        row.update(load=load, changed=32, provisional_sha256=str(f))
                    scale = 10000 if layer == 32 else 1
                    for q in "kv":
                        err = 0 if f < 8 else 3 if arm == "lb" and layer == 8 else 2
                        for part, value, energy in (("prefix", 1, 10), ("suffix", err, 5)):
                            key = part+"_"+q
                            row[key] = value*scale
                            row[key+"_by_cluster"] = [value*scale]+[0]*23
                            row[key+"_energy"] = energy*scale
                        row.update({q+"_ideal": (err+1)*scale, q+"_realized": (err+1)*scale, "mix_"+q: 0})
                    logs[arm].extend(dict(row, g=g) for g in range(8))
        all_dispatch.extend(logs["dispatch"])
        for name, rows in logs.items():
            write(gpu, name, rows)
    merge_workers(tmp_path, phase26=True)
    write(ref, "prompts", prompts*2)
    write(ref, "dispatch", all_dispatch*2)
    trace = phase.reference_trace(ref, dict(phase=2, flush_tokens=FLUSH, eval_prefill_chunk=LENGTH,
                                            sequences=seqs*2))
    p1.write(tmp_path / "reference.json", trace)
    p1.write(tmp_path / "boundaries.json", dict(phase=2.6, sequences=seqs, flush_tokens=FLUSH))
    p1.write(tmp_path / "winner.json", dict(s_h=[[1.]*8]*36))
    phase.report(tmp_path)
    with (tmp_path / "phase26_paired.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4*7*6
    assert float(rows[-1]["delta_suffix_v"]) == pytest.approx(1/25)
    assert float(rows[-1]["delta_total_v"]) == pytest.approx(1/75)
    assert int(rows[-1]["LB_beta_prefix"]) == 7*5*8*24
    report = (tmp_path / "phase26_report.txt").read_text()
    assert "BA 6" in report and "AB K +0.0/+0.0/0 V +0.0/+0.0/0" in report
    with (tmp_path / "phase26_cohorts.csv").open(encoding="utf-8-sig") as fh:
        pops = list(csv.DictReader(fh))
    assert {p["cohort"] for p in pops} == {"donor","receiver","reactivated","unchanged"}
    assert sum(float(p["delta_total_v"]) for p in pops if p["order"] == ORDERS[1] and p["d"]=="6"
               and p["layer"]=="8") == pytest.approx(1/15)
    trace[0]["boundary"][0][0]["moved"] += 1
    p1.write(tmp_path / "reference.json", trace)
    with pytest.raises(ValueError, match="d0 load mismatch"):
        phase.report(tmp_path)
    trace[0]["boundary"][0][0]["moved"] -= 1
    trace[35]["hashes"][-1] = "changed"
    p1.write(tmp_path / "reference.json", trace)
    with pytest.raises(ValueError, match="differs from Phase 2"):
        phase.report(tmp_path)
