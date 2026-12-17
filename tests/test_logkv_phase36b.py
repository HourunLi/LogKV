"""B+ real INT8 overflow and paired Phase 3.6b / 3.7 reference checks."""
import csv
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import logkv_phase35 as phase35
import logkv_phase36b as phase
import logkv_phase37 as phase37
import phase36a
from logkv_phase2 import ORDERS, bg, gate, p1
from logkv_phase26 import occupancy
from test_logkv_phase33 import held_worker, phase3_reference
from test_logkv_phase34b import split_worker
from test_logkv_phase35 import pair2_reference, write_rows
from test_logkv_phase36a import HOT_LAST


@pytest.mark.parametrize("entry", [phase, phase37])
def test_launcher_ignores_truncated_bytecode_in_spawned_workers(tmp_path, monkeypatch, entry):
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    package = tmp_path / "litgpt"
    package.mkdir()
    (package / "__init__.py").touch()
    module = package / "log_kv_phase2.py"
    module.write_text("def observe_load(): return 24\n")
    cache = Path(py_compile.compile(str(module), doraise=True))
    damaged = cache.read_bytes()[:24]  # Keep the valid header and truncate the code object.
    cache.write_bytes(damaged)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    env = dict(os.environ, PYTHON_BIN=sys.executable, TMPDIR=str(tmp_path))
    bad = subprocess.run([sys.executable, "-B", "-c", "from litgpt.log_kv_phase2 import observe_load"],
                         cwd=tmp_path, env=env, text=True, capture_output=True)
    assert bad.returncode and "EOFError" in bad.stderr

    # Run the real launcher after the ModelArts-only environment setup.
    launcher = (Path(phase.__file__).parent / "diag.sh").read_text()
    tail = launcher[launcher.index("export PYTHONUNBUFFERED=1"):]
    script = tmp_path / Path(entry.__file__).name
    script.write_text("""import multiprocessing as mp
import sys

def worker():
    from litgpt.log_kv_phase2 import observe_load
    assert observe_load() == 24 and sys.dont_write_bytecode
    print("worker imported from source")

if __name__ == "__main__":
    workers = [mp.get_context("spawn").Process(target=worker) for _ in range(4)]
    for p in workers:
        p.start()
    for p in workers:
        p.join()
        assert p.exitcode == 0
""")
    run = subprocess.run(["bash", "-c", tail, "bash", str(script)], cwd=tmp_path, env=env,
                         text=True, capture_output=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert run.stdout.count("worker imported from source") == 4
    assert cache.read_bytes() == damaged and not list(tmp_path.glob("logkv-bplus.*"))


@torch.inference_mode()
def test_real_int8_direct_overflow():
    from litgpt.log_kv_phase36 import DirectCounts, DirectShadow
    from litgpt.log_kv_r2_ladder import _commit_replica, capture_ladder_state

    torch.manual_seed(42)
    shape = (1, 1, 33792, 128)
    cache = DirectShadow(shape, shape, B=128, B_prime=370, recent_size=2048, allocate_second_order=False,
                         dtype=torch.float32, semantic_clusters=True, cluster_k_max=24, semantic_s_h=1.,
                         semantic_anchor_mode="post_rope_mean", semantic_flush_granularity=2048,
                         beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
                         budget_mode="direct_int8", storage_bits=8, shared_tier=True, copy_pool_tokens=1024,
                         cos_cache=torch.ones(shape[2:]), sin_cache=torch.zeros(shape[2:]), rope_n_elem=128)
    cache._is_prod_shadow = True
    # Exact fill at f8 and 64 shared merges at f9, with the first-flush leader in the last slot.
    batches = HOT_LAST[:9] + [[0]+[87]*21+[93, 128]]
    blocks, owners = [], {}
    beta = incoming = tier = 0
    for f, (batch, expected) in enumerate(zip(batches, phase36a.replay(batches, "overflow"))):
        ids = np.repeat(np.arange(24), batch)
        owners.update(enumerate(ids, f*2048))
        assign = ids.reshape(1, 1, -1)
        pos = torch.arange(2048).view(1, -1)+2048*f
        cut = 16384 if f >= 8 else 0
        observer = DirectCounts(cache, cut, assign)
        k, v = torch.randn(2, 1, 1, 2048, 128).unbind()
        blocks.append((k[0, 0].numpy(), v[0, 0].numpy()))
        merges = _commit_replica(cache, assign, np.arange(2048)[None], [2048], k, v, pos, pos.tolist(),
                                 cut, observer=observer)[0]
        step = observer.info[0]
        beta += step["beta_rows"]
        incoming += step["tier_in"]
        tier += sum(merges["tier"])
        assert step["owner"] == 23 and step["direct"] == expected["direct"]
        assert (beta, incoming, tier) == (expected["BP_beta_rows"], expected["BP_tier_in"],
                                          expected["BP_tier_merges"])
        assert cache.direct_positions[0] == list(range(23, 379))
    assert tier == sum(merges["tier_prefix"]) == step["early_merges"] == 64
    state = capture_ladder_state(cache, owners, owners)
    info = observer.cohort(0, owners, range(len(owners)), blocks, state, state, 356)
    assert info["BP_single"] == 356-2*64
    # Independent sum over the actual merged summaries, without relying on the counter.
    merged = [r for r in state.summaries if r.level == 2 and r.p_lo < 379 and r.w > 1]
    assert len(merged) == 64 and all(max(r.members) < 379 for r in merged)
    for col, q in enumerate("kv"):
        sse = sum(np.square(blocks[0][col][p] - getattr(r, "vec_"+q)).sum() for r in merged for p in r.members)
        assert 0 < sse == pytest.approx(info[f"BP_merged_{q}_sse"])
        assert info[f"BP_early_{q}_sse"] > sse


def references(ref, j, replay, pair):
    tokenizer = phase3_reference(ref) if pair == 1 else pair2_reference(ref)
    # In this synthetic B trace no group reaches the shared-tier limit.
    for folder in (ref, *(ref/f"gpu{s}" for s in range(8))):
        rows = p1.records(folder, "shadow")
        for r in rows:
            assert r["shared"] < 8544
            r["merges"]["tier"] = r["merges"]["tier_prefix"] = [0]*24
        write_rows(folder, "shadow", rows)
    if pair == 1:
        # Build a real 3.4b table with H columns, then remove the dependency on the 3.3 folder.
        for i in (2, 3):
            (ref / f"{i}.txt").unlink()
        rows = p1.records(ref, "delayed")
        for r in rows:
            r["merges"]["tier"] = r["merges"]["tier_prefix"] = [0]*24
        write_rows(ref, "delayed", rows)
        held = ref.parent / "held"
        phase.phase33.prepare(ref, held, tokenizer)
        for s in range(4):
            held_worker(ref, held, s)
        bg.merge_workers(held, phase33=True)
        for name, table in zip(("lanes", "paired"), phase.phase34a.analyze(held)):
            gate.save(held, "phase34a_"+name+".csv", table)
        phase.shadow.prepare(held, held, j, tokenizer)
        held.rename(held.with_suffix(".offline"))
    else:
        phase35.prepare(ref, j, tokenizer)
    for s in range(4):
        split_worker(ref, j, s, offset=4*(pair-1))
    bg.merge_workers(j, phase34b=True)
    (phase.shadow if pair == 1 else phase35).report(j)
    if pair == 1:
        # Reproduce the published 3.4b column order from before 3.5 added support for H-free tables.
        with (j / "phase34b_paired.csv").open(encoding="utf-8-sig", newline="") as fp:
            rows = list(csv.DictReader(fp))
        fields = list(rows[0])
        fields.remove("G_changed")
        fields.insert(fields.index("H_changed"), "G_changed")
        gate.save(j, "phase34b_paired.csv", [{k: r[k] for k in fields} for r in rows])
    replay.mkdir()
    for name, table in zip(("lanes", "paired"), phase36a.analyze(ref)):
        gate.save(replay, "phase36a_"+name+".csv", table)
    return tokenizer


def test_legacy_j_header_still_requires_all_columns_and_values(tmp_path):
    path = tmp_path / "j.csv"
    rows = [dict(G_changed=4, H_shared=12, H_changed=7)]
    path.write_text("H_shared,G_changed,H_changed\n12,4,7\n")
    phase.shadow.check_csv(path, rows, "J", allow_reordered=True)
    with pytest.raises(ValueError, match="column mismatch"):
        phase.shadow.check_csv(path, rows, "J")
    for text in ("G_changed,H_changed\n4,7\n", "G_changed,H_shared,H_shared,H_changed\n4,12,12,7\n",
                 "H_shared,G_changed,H_changed\n13,4,7\n"):
        path.write_text(text)
        with pytest.raises(ValueError, match="mismatch"):
            phase.shadow.check_csv(path, rows, "J", allow_reordered=True)


def simulate_bp(ref, root, s, offset):
    dst = root / f"gpu{s}"
    shutil.copytree(ref / f"gpu{s+offset}", dst, ignore=shutil.ignore_patterns("delayed.jsonl"))
    events = p1.records(dst, "dispatch")
    rows = p1.records(dst, "shadow")
    hist = [0]*24
    sent = beta = incoming = 0
    for r in rows:
        f, layer = r["flush"], r["layer"]
        event = events[f*36+layer]
        counts = event["loads"][r["g"]]["counts"]
        if layer == r["g"] == 0:
            hist = [a+b for a, b in zip(hist, counts)]
            direct = min(356-sent, counts[0])
            sent += direct
            levels = [occupancy(hist[0]-sent)] + [occupancy(n) for n in hist[1:]]
            l0, l1, spill = map(sum, zip(*levels))
            step = dict(owner=0, direct=direct, sent=sent, beta_rows=l1+spill-beta, tier_in=sent+spill-incoming,
                        early_merges=0, B_single=sent, BP_single=sent)
            beta, incoming = l1+spill, sent+spill
            for q in "kv":
                step.update({f"B_early_{q}_sse": 0.4, f"BP_early_{q}_sse": 0.1, f"BP_merged_{q}_sse": 0.,
                             f"early_{q}_energy": 1.})
        r.update(counts=counts, levels=[l0, l1], private=l0+l1, shared=incoming, changed=0, cohort=step,
                 assignment_sha256=event["assignment_sha256"], physical=[x[:2] for x in levels])
        if f >= 8 and layer == 8 and s % 2:
            for q in "kv":
                r["suffix_"+q] = r["suffix_"+q+"_by_cluster"][0] = 1.5
                r[q+"_ideal"] = r[q+"_realized"] = 2.5
    write_rows(dst, "bplus", rows)


@pytest.mark.parametrize("pair,entry,prefix,j_csv", [
    (1, phase37, "phase37", "phase34b_paired.csv"),
    (2, phase, "phase36b", "phase35_paired.csv"),
])
def test_references_workers_and_offline_report(tmp_path, monkeypatch, capsys, pair, entry, prefix, j_csv):
    ref, j, replay, out = (tmp_path / d for d in ("phase3", "j", "replay", "bp"))
    tok = references(ref, j, replay, pair)
    offset = 4*(pair-1)
    if pair == 1:
        meta = p1.read(j / "boundaries.json")
        p1.write(j / "boundaries.json", dict(meta, phase=3.5))
        with pytest.raises(ValueError, match="Phase 3.4b Pair 1 inputs differ"):
            phase.prepare(ref, j, replay, out, tok, pair=1)
        p1.write(j / "boundaries.json", meta)
        path = j / "held.jsonl"
        before = path.read_bytes()
        path.write_bytes(before+b"\n")
        with pytest.raises(ValueError, match="changed Phase 3.4b H"):
            phase.prepare(ref, j, replay, out, tok, pair=1)
        path.write_bytes(before)
        assert not out.exists()
    # Mismatch in the *other* pair also invalidates a claimed full 3.6a replay.
    for path in (replay / "phase36a_lanes.csv", replay / "phase36a_paired.csv", j / j_csv):
        before = path.read_bytes()
        path.write_bytes(before.replace(b"AA", b"BA", 1) if pair == 2 else b"AA".join(before.rsplit(b"BA", 1)))
        with pytest.raises(ValueError, match="mismatch"):
            phase.prepare(ref, j, replay, out, tok, pair=pair)
        path.write_bytes(before)
        assert not out.exists()
    for folder in ref, j, replay:
        with pytest.raises(ValueError, match="outside"):
            phase.prepare(ref, j, replay, folder / "child", tok, pair=pair)

    def snapshot():
        return {p: p.stat().st_mtime_ns for folder in (ref, j, replay) for p in folder.rglob("*")}

    before = snapshot()
    monkeypatch.setitem(sys.modules, "eval", SimpleNamespace(Tokenizer=lambda path: tok))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOGKV_P1_PHASE34B", "1")

    def spawn(fn, args, nprocs):
        root, prompts, cfg, selected = args
        assert selected == pair and len(prompts) == nprocs == 4 and "LOGKV_P1_PHASE34B" not in os.environ
        assert cfg["checkpoint_dir"] == str(ref) and cfg["log_kv_semantic_s_h_path"] == str(out / "winner.json")
        assert (root / "split.jsonl").read_bytes() == (j / "split.jsonl").read_bytes()

        def simulate(s, path, inputs, model):
            assert os.environ["LOGKV_P1_PHASE36B"] == os.environ["LOGKV_P1_PHASE2"] == "1"
            assert os.environ["LOGKV_P1_BP_PAIR"] == str(pair)
            assert bg.digest(inputs[s]) == p1.read(ref / "boundaries.json")["sequences"][offset+s]["sha256"]
            simulate_bp(ref, path, s, offset)

        with monkeypatch.context() as m:
            m.setenv("LOGKV_P1_PHASE2", "0")
            m.setenv("LOGKV_P1_PHASE36B", "0")
            m.setenv("LOGKV_P1_BP_PAIR", "0")
            m.setattr(bg, "worker", simulate)
            for seq in range(4):
                fn(seq, *args)

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    monkeypatch.setattr(sys, "argv", [entry.__file__, "run", "--gpus", "4", "--reference", str(ref),
                                      "--j", str(j), "--replay", str(replay), "--out", str(out)])
    entry.main()
    report = (out / f"{prefix}_report.txt").read_text()
    assert capsys.readouterr().out.endswith(report) and f"Pair {pair}" in report and report.endswith("PASS\n")
    assert report.startswith("Phase 3.7" if pair == 1 else "Phase 3.6b")
    assert ("J from 3.4b" if pair == 1 else "J from 3.5") in report
    assert not (out / "held.jsonl").exists()
    with pytest.raises(ValueError, match="wrong report entry point"):
        phase.report(out, pair=3-pair)
    assert before == snapshot()
    for folder in ref, j, replay:
        folder.rename(folder.with_suffix(".offline"))
    assert subprocess.check_output([sys.executable, "-S", entry.__file__, "report", str(out)], text=True) == report

    def read(name):
        with (out / name).open(encoding="utf-8-sig") as fp:
            return list(csv.DictReader(fp))

    assert len(read("phase36a_lanes.csv")) == 2400 and len(read("phase36a_paired.csv")) == 360
    rows = read(f"{prefix}_paired.csv")
    contrasts = read(f"{prefix}_contrasts.csv")
    assert len(rows) == 360 and len(contrasts) == 126 and "H_changed" not in rows[0]
    end = {r["order"]: r for r in rows if r["layer"] == "ALL5" and r["d"] == "6"}
    assert tuple(end) == ORDERS and all(row["pair"] == str(pair) for row in rows)
    ab = end["AB"]
    assert ab["BP_single"] == ab["sent"] == "14240"
    assert ab["BP_cache_bytes"] == ab["B_cache_bytes"] == ab["J_cache_bytes"]
    assert float(ab["BP-B_early_k_contribution"]) == pytest.approx(-.3/15*(4+.0001)/5)
    avg = contrasts[-1]
    assert avg["order"] == "mean" and float(avg["W_BP-B_total_v"]) == pytest.approx(-.5/75)
    assert float(avg["M_BP-B_total_v"]) == pytest.approx(-.25/75)
    assert float(avg["W_BP-J_total_v"]) == pytest.approx(.5/75)
    metrics = {k: float(v) for k, v in avg.items() if "BP-B_total" in k}
    assert phase.passes({**metrics, "M_BP-B_total_v": 0})
    assert not phase.passes({**metrics, "M_BP-B_total_v": 1e-10})
    assert not phase.passes({**metrics, "W_BP-B_total_k": 0})

    data = phase.phase3.validate(out, bplus_pair=pair)
    bp = phase.phase3.policy_rows(out, data[1], "bplus")
    assert len(bp) == 2400
    lanes = phase36a.replay_all(*data[:2], local_pair=pair)[0]
    table = {(ORDERS.index(r["order"]), r["layer"], r["g"], r["flush"]): r for r in lanes}
    r = bp[1, 8, 0, 14]
    for target, key, value, error in (
        (r, "assignment_sha256", "bad", "routing"),
        (r["cohort"], "owner", 23, "3.6a"),
        (r, "physical", [], "3.6a"),
        (r["cohort"], "tier_in", 99999, "3.6a"),
        (r["cohort"], "BP_single", 355, "direct cohort"),
        (r["cohort"], "BP_early_v_sse", 1e9, "early v SSE"),
    ):
        with monkeypatch.context() as m:
            m.setitem(target, key, value)
            with pytest.raises(ValueError, match=error):
                phase.check_group(*data[:2], bp, table, 1, 8, 0)
    with (out / "split.jsonl").open("a") as fp:
        fp.write("\n")
    with pytest.raises(ValueError, match="changed Phase .* J reference"):
        phase.report(out, pair=pair)
