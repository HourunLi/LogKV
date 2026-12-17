"""J on a real K24 INT8 ladder and a simulated four-worker Phase 3.3 replay."""
import csv
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import logkv_phase3
import logkv_phase34b as phase
import phase34a
from logkv_phase2 import bg, gate, p1
from logkv_phase26 import occupancy
from test_logkv_phase34a import make_reference, trace


@torch.inference_mode()
def test_ordered_transfer_and_shared_overflow():
    from litgpt.log_kv_phase34 import SplitCounts, SplitShadow
    from litgpt.log_kv_r2_ladder import _commit_replica, capture_ladder_state

    torch.manual_seed(42)
    shape = (1, 1, 33792, 128)
    cache = SplitShadow(shape, shape, B=128, B_prime=370, recent_size=2048, allocate_second_order=False,
                        dtype=torch.float32, semantic_clusters=True, cluster_k_max=24, semantic_s_h=1.,
                        semantic_anchor_mode="post_rope_mean", semantic_flush_granularity=2048,
                        beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
                        budget_mode="direct_int8", storage_bits=8, shared_tier=True, copy_pool_tokens=1024,
                        cos_cache=torch.ones(shape[2:]), sin_cache=torch.zeros(shape[2:]), rope_n_elem=128)
    cache._is_prod_shadow = True
    assert cache.B == 356
    # Force a transfer across two banks and 99 tier merges in the very same flush.
    prefix = [[1, 2026]+[1]*21+[0]]+[[0, 2048]+[0]*22]*7
    batches = prefix+[[0, 1636]+[0]*21+[412]]+[[90, 0]+[89]*22]*6
    reference = phase34a.replay(trace(batches), "J")
    owners = []
    beta_rows = tier_in = tier_merges = 0
    for f, (batch, expected) in enumerate(zip(batches, reference)):
        ids = np.repeat(np.arange(24), batch)
        owners.extend(ids)
        assign = ids.reshape(1, 1, -1)
        pos = torch.arange(2048).view(1, -1)+2048*f
        cut = 16384 if f >= 8 else 0
        if f == 8:
            assert cache.early_owner(0) == 1
            with pytest.raises(ValueError, match="transfer"):
                cache.promote(0, 1, [1]*8544, [])
            # Capture the original encoded rows before any normal new-cluster clear.
            fields = (cache.level_k, cache.level_v, cache.level_k_scale, cache.level_v_scale,
                      cache.level_w, cache.level_p_lo, cache.level_p_hi, cache.level_sum_wp)
            before = [t[0, 0, 23, 0].clone() for t in fields]
        observer = SplitCounts(cache, cut, assign)
        step = observer.info[0]
        if f == 8:
            assert step["moved"] == 356 and step["margin"] == 719
            assert cache.tier_cluster[0, 0, 7469:7825].tolist() == [1]*356
            for orig, t in zip(before, fields):
                assert torch.equal(orig, t[0, 0, :, -1].flatten(0, 1)[7469:7825])
        k, v = torch.randn(2, 1, 1, 2048, 128).unbind()
        merges = _commit_replica(cache, assign, np.arange(2048)[None], [2048], k, v, pos, pos.tolist(),
                                 cut, observer=observer)[0]
        beta_rows += step["beta_rows"]
        tier_in += step["tier_in"]
        tier_merges += sum(merges["tier"])
        assert (beta_rows, tier_in, tier_merges) == (expected["J_beta_rows"], expected["J_tier_in"],
                                                   expected["J_tier_merges"])
        assert cache.early_owner(0) == (1 if f < 8 else -1)
        if f in (0, 7, 8, 14):
            state = capture_ladder_state(cache, range(len(owners)), owners, early_owner=1 if f < 8 else None,
                                         decode_vectors=False)
            assert state.private_ladder_occupancy == expected["J_private"]
            assert state.shared_tier_occupancy == expected["J_shared"]
    assert tier_merges == 99


def split_worker(ref, root, s, *, offset=0):
    dst = root / f"gpu{s}"
    shutil.copytree(ref / f"gpu{s+offset}", dst, ignore=shutil.ignore_patterns("held.jsonl", "delayed.jsonl"))
    rows = [r for r in p1.records(root, "delayed") if r["seq"] == s]
    for r in rows:  # Saved in sequence, layer, group, flush order.
        f = r["flush"]
        if not f:
            hist = [0]*24
            beta = incoming = 0
        hist = [a+b for a, b in zip(hist, r["counts"])]
        physical = hist.copy()
        sealed = min(356, hist[0])
        physical[0] -= sealed
        if f < 8:
            physical[23] = sealed
        levels = [occupancy(n) for n in physical]
        l0, l1, spill = map(sum, zip(*levels))
        shared = spill + (356 if f >= 8 else 0)
        step = dict(owner=0 if f <= 8 else -1, moved=356 if f == 8 else 0,
                    margin=8544-incoming-356 if f == 8 else None,
                    beta_rows=l1+spill-beta, tier_in=shared-incoming)
        beta, incoming = l1+spill, shared
        r.update(seq=0, levels=[l0, l1], private=l0+l1, shared=shared, split=step, physical=[x[:2] for x in levels])
        if f >= 8 and r["layer"] == 8:
            for q in "kv":
                r["suffix_"+q] = r["suffix_"+q+"_by_cluster"][0] = 1
                r[q+"_ideal"] = r[q+"_realized"] = 2
    (dst / "split.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


def test_pair_run_and_standalone_report(tmp_path, monkeypatch, capsys):
    g, ref, replay, out = (tmp_path / k for k in ("g", "h", "replay", "j"))
    tokenizer = make_reference(g, ref)
    replay.mkdir()
    data = phase34a.reference(ref)
    for name, rows in zip(("lanes", "paired"), phase34a.replay_all(data)):
        gate.save(replay, "phase34a_"+name+".csv", rows)
    for name in ("lanes", "paired"):
        path = replay / ("phase34a_"+name+".csv")
        original = path.read_bytes()
        path.write_bytes(original.replace(b"AA", b"BA", 1))
        with pytest.raises(ValueError, match=name+" mismatch"):
            phase.check_replay(replay, data)
        path.write_bytes(original)

    def snapshot():
        return {p: p.stat().st_mtime_ns for folder in (ref, replay) for p in folder.rglob("*")}

    before = snapshot()
    monkeypatch.setitem(sys.modules, "eval", SimpleNamespace(Tokenizer=lambda path: tokenizer))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOGKV_P1_PHASE33", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")

    def spawn(fn, args, nprocs):
        assert nprocs == len(args[1]) == 4 and "LOGKV_P1_PHASE33" not in os.environ

        def simulate(s, root, prompts, cfg):
            assert os.environ["LOGKV_P1_PHASE34B"] == os.environ["LOGKV_P1_PHASE2"] == "1"
            assert bg.digest(prompts[s]) == p1.read(ref / "boundaries.json")["sequences"][s]["sha256"]
            assert cfg["log_kv_semantic_s_h_path"] == str(out / "winner.json")
            split_worker(ref, root, s)

        with monkeypatch.context() as m:
            m.setenv("LOGKV_P1_PHASE34B", "0")
            m.setenv("LOGKV_P1_PHASE2", "0")
            m.setattr(bg, "worker", simulate)
            for s in range(nprocs):
                fn(s, *args)

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    monkeypatch.setattr(sys, "argv", [phase.__file__, "run", "--gpus", "4", "--reference", str(ref),
                                      "--replay", str(replay), "--out", str(out)])
    phase.main()
    report = (out / "phase34b_report.txt").read_text()
    assert snapshot() == before and capsys.readouterr().out.endswith(report) and report.endswith("PASS\n")
    for path in (out, ref / "test", replay / "test"):
        with pytest.raises(ValueError, match="outside"):
            phase.prepare(ref, replay, path, tokenizer)
    for folder in (ref, replay, g):
        folder.rename(folder.with_suffix(".offline"))
    assert subprocess.check_output([sys.executable, "-S", phase.__file__, "report", str(out)], text=True) == report

    def read(name):
        with (out / f"phase34b_{name}.csv").open(encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    rows, contrasts = read("paired"), read("contrasts")
    assert len(rows) == 360 and len(contrasts) == 126
    end = next(r for r in rows if r["layer"] == "ALL5" and r["order"] == "AB" and r["d"] == "6")
    assert end["J_moved"] == "14240" and end["gain"] == "7120"
    assert end["J_cache_bytes"] == end["G_cache_bytes"] == end["B_cache_bytes"] == end["H_cache_bytes"]
    assert float(end["J-G_total_v"]) == pytest.approx(-2/75)
    assert float(end["J-B_total_k"]) == pytest.approx(-1/75)
    mean = {k: float(v) for k, v in contrasts[-1].items() if "J-B_total" in k}
    assert mean["M_J-B_total_k"] == pytest.approx(-1/75)
    assert phase.passes(mean) and not phase.passes({**mean, "W_J-B_total_v": 0})
    assert phase.passes({**mean, "M_J-B_total_v": 0}) and not phase.passes({**mean, "M_J-B_total_k": 1e-9})

    split = logkv_phase3.policy_rows(out, data[1], "split")
    expected = phase.check_replay(out, data)
    r = split[1, 8, 0, 8]
    for obj, key, val, msg in ((r, "assignment_sha256", "other", "routing"),
                               (r["split"], "moved", 355, "transfer"),
                               (r["split"], "margin", 0, "transfer"),
                               (r, "physical", [], "differs"),
                               (r["split"], "beta_rows", -1, "differs"),
                               (r["merges"], "tier", [1]+[0]*23, "differs")):
        with monkeypatch.context() as m:
            m.setitem(obj, key, val)
            with pytest.raises(ValueError, match=msg):
                phase.check_group(data[2], split, expected, 1, 8, 0)
    with (out / "held.jsonl").open("a") as fp:
        fp.write("\n")
    with pytest.raises(ValueError, match="changed H"):
        phase.report(out)
