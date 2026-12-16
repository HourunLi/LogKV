"""Read-only Phase 3.1 selection and reconstruction checks."""
import csv
import hashlib
import json
import random
import subprocess
import sys
from itertools import product
from statistics import mean

import pytest

import phase31 as audit
from logkv_phase2 import p1


def test_cold_only_and_prefix_pairing():
    def event(ns):
        return {"loads": [{"counts": [1]*23 + [n]} for n in ns]}

    cold = [100, 7, 40, 7, 8, 99, 1, 82]
    events = {8: [event(cold)] + [None]*14 + [event(cold)]}
    for seq in (0, 1):
        assert audit.select(audit.cold_counts(events, seq, 8)) == ((1, 6), True)
    events[8][15]["loads"][6]["counts"][-1] = 2
    with pytest.raises(ValueError, match="cold counts differ"):
        audit.cold_counts(events, 0, 8)
    with pytest.raises(ValueError, match="bad B cold"):
        audit.select([0] + cold[1:])


def test_unequal_energy_and_hindsight():
    # Small groups have the largest relative changes. Pool SSE and energy before division.
    b, g = [], []
    cold = [30, 40, 50, 60, 70, 80, 1, 2]
    chosen, _ = audit.select(cold)
    for i in audit.GROUPS:
        base = dict(prefix_k=10, prefix_v=10, suffix_k=20, suffix_v=20,
                    prefix_k_energy=10*(i+1), suffix_k_energy=5*(i+1),
                    prefix_v_energy=20*(i+1), suffix_v_energy=10*(i+1))
        b.append(base)
        g.append(dict(base, counts=[0]*23 + [i], prefix_k=10+i, prefix_v=10-i,
                      suffix_k=15, suffix_v=23))
    expected = {}
    for q, energy, diff in (("k", 540, -12), ("v", 1080, -4)):
        expected["B_total_"+q+"_energy"] = energy
        expected["B_total_"+q] = 240/energy
        expected["G_total_"+q] = (240+diff)/energy
        expected["delta_total_"+q] = diff/energy
    values, contributions = audit.combine(b, g, chosen, expected)
    assert values["S-B_total_k"] == pytest.approx(3/540)
    assert values["S-B_total_v"] == pytest.approx(-7/1080)
    assert values["S_total_v"] == pytest.approx(233/1080)
    assert values["S-R_total_k"] == pytest.approx(6/540)
    assert values["R-B_total_v"] == pytest.approx(mean(
        sum(contributions["total_v"][i] for i in ids) for ids in audit.PAIRS))
    assert contributions["total_k"][6] == pytest.approx(1/540)
    assert audit.lane_effect(b[6], g[6], "k") == pytest.approx(1/105)
    expected["delta_total_k"] = 0
    with pytest.raises(ValueError, match="G-B mismatch"):
        audit.combine(b, g, chosen, expected)


def test_cost_and_adaptation_signs():
    assert audit.decompose(9, 5, -2) == dict(P=9, C=5, W=-2, A=7, N=2, A_over_C=1.4)
    assert audit.decompose(9, 5, 3)["N"] == -3
    for cost in (0, -1):
        assert audit.decompose(9, cost, -2)["A_over_C"] is None


def test_joint_can_abstain_or_compensate_across_groups():
    assert audit.joint_choice([(1, 2)] * 8) == ()
    assert audit.joint_choice([(-1, 2), (2, -1)]) == ()
    assert audit.joint_choice([(1, -3), (-3, 1), (5, 5)]) == (0, 1)
    assert audit.joint_choice([(0, -2), (0, 0)]) == ()
    # K and V separately have good groups. Only their combination can improve both.
    rows = [dict(layer=8, g=i, contrib_W_k=k, contrib_W_v=v, contrib_P_k=10*i, contrib_P_v=20*i,
                 contrib_C_k=3*i, contrib_C_v=-i)
            for i, (k, v) in enumerate([(9, 9), (2, -4), (-5, 1)] + [(9, 9)]*5)]
    for fixed in (False, True):
        result = audit.oracle(rows, fixed)
        assert result["mask"] == "8.1 8.2" and result["joint"] == 1
        assert result["W_k"] == result["W_v"] == -3
        assert (result["P_k"], result["C_k"], result["A_k"]) == (30, 9, 12)
        assert result["C_v"] == -3 and result["A_over_C_v"] is None


@pytest.mark.parametrize("fixed", [False, True])
def test_joint_matches_exhaustive_search(fixed):
    rng = random.Random(311)
    for _ in range(8):
        n = 16 if fixed else 11
        effects = [(rng.randrange(-9, 10), rng.randrange(-9, 10)) for _ in range(n)]
        chosen = audit.joint_choice(effects, fixed)
        if fixed:
            assert sum(i < 8 for i in chosen) == 2 and len(chosen) == 4
            masks = (a + tuple(8+i for i in b) for a, b in product(audit.PAIRS, repeat=2))
        else:
            masks = (tuple(i for i in range(n) if bits & 1 << i) for bits in range(1 << n))

        def worst(mask):
            return max(sum(effects[i][j] for i in mask) for j in (0, 1))

        assert worst(chosen) == min(map(worst, masks))


def test_storage_units_and_rejection():
    b = dict(k_ideal=2, v_ideal=2, k_surplus=1, v_surplus=1, k_realized=3, v_realized=3)
    g = dict(k_ideal=1, v_ideal=3, k_surplus=2, v_surplus=3, k_realized=3, v_realized=6)
    base = dict(flush=1, B_total_k_energy=10, B_total_v_energy=20,
                B_total_k_sse=3, B_total_v_sse=3, G_total_k_sse=3, G_total_v_sse=6)
    for key in ("l0", "l1", "shared", "beta", "tier", "beta_prefix", "tier_prefix"):
        base["B_"+key], base["G_"+key] = 1, 3
    one = audit.storage(base, [b], [g])
    combined = audit.aggregate([one, one])
    assert combined["members"] == 2*2*8*2048
    assert combined["delta_beta"] == 4 and combined["sse_v"] == 6
    assert combined["surplus_v"] == pytest.approx(2/20)
    assert combined["ideal_k"] == pytest.approx(-1/10)
    g["k_surplus"] += 1
    with pytest.raises(ValueError, match="ladder decomposition"):
        audit.storage(base, [b], [g])


def test_offline_cli(tmp_path):
    from test_logkv_phase26 import make_logs

    root, out = tmp_path / "phase3", tmp_path / "phase31"
    root.mkdir()
    _, _, meta = make_logs(root, "delayed")
    p1.write(root / "boundaries.json", dict(meta, phase=3))
    p1.write(root / "reference.json", [[str(i % 15) for i in range(120)] for _ in range(36)])
    # Complete the Phase 3 fixture with the observed surplus and a known f7 cost
    # on layer 32, preserving matched continuations and switches.
    for name in ("shadow", "delayed"):
        records = p1.records(root, name)
        for row in records:
            for q in "kv":
                row[q+"_surplus"] = 0
                if name == "delayed" and row["layer"] == 32 and row["flush"] == 7:
                    row[q+"_surplus"] += 100
                    row[q+"_realized"] += 100
                    row["prefix_"+q] += 100
                    row["prefix_"+q+"_by_cluster"][0] += 100
        (root / (name + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in records))

    def snapshot():
        return {p: hashlib.sha256(p.read_bytes()).digest() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    cmd = [sys.executable, "-S", audit.__file__, str(root), "--out", str(out)]
    run = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert run.stdout == (out / "phase31_report.txt").read_text()
    assert "ties 20/20" in run.stdout and "2 EXCL0 6" in run.stdout and "MID3" in run.stdout
    assert snapshot() == before

    def rows(name):
        with (out / f"phase31_{name}.csv").open(encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    data = rows("paired")
    assert len(data) == 8*15*9
    cases = {r["layer"]: r for r in data if r["d"] == "6" and r["pair"] == "2" and r["order"] == "BA"}
    assert float(cases["ALL5"]["G-B_total_k"]) == pytest.approx(1/75)
    assert float(cases["ALL5"]["S-B_total_k"]) == pytest.approx(1/300)
    assert float(cases["EXCL0"]["S-B_total_v"]) == pytest.approx(1/240)
    assert float(cases["MID3"]["S-B_total_v"]) == pytest.approx(1/180)
    assert float(cases["8"]["S-B_suffix_v"]) == pytest.approx(1/20)
    assert float(cases["8"]["S-R_suffix_k"]) == pytest.approx(0)
    assert all(r["S-B_suffix_v"] == "" for r in data if int(r["d"]) < 0)
    pre = {r["layer"]: r for r in data if r["d"] == "-1"}
    assert float(pre["ALL5"]["surplus_v"]) == pytest.approx(0.0002)
    assert float(pre["EXCL32"]["surplus_v"]) == 0
    assert float(pre["ALL5"]["per_member_k"]) == pytest.approx(800/(5*8*16384))
    costs = rows("costs")
    assert len(costs) == 4*9*7*3
    g = next(r for r in costs if r["layer"] == "ALL5" and r["arm"] == "G")
    assert float(g["P_v"]) == pytest.approx(0.0002)
    assert float(g["C_v"]) == 0 and float(g["A_v"]) == pytest.approx(-1/75)
    assert g["A_over_C_v"] == ""
    lanes, layers = rows("lanes"), rows("layers")
    assert len(lanes) == 160 and len(layers) == 20
    assert all(r["chosen"] == "0,1" and not r["rho_cold24_P_k"] for r in layers)
    assert all(int(r["selected"]) == (int(r["g"]) < 2) and int(r["G_suffix24"]) == 7*170 for r in lanes)
    masks = rows("oracle")
    assert len(masks) == 4*9*2
    assert all(r["count"] == "0" and r["joint"] == "0" for r in masks if r["quota"] == "free")
    assert all(r["count"] == "10" and float(r["W_k"]) == pytest.approx(1/300)
               for r in masks if r["quota"] == "two" and r["layer"] == "ALL5")
    for forbidden in (out, root / "new"):
        failure = subprocess.run(cmd[:-1] + [str(forbidden)], capture_output=True, text=True)
        assert failure.returncode and "outside the Phase 3 input" in failure.stderr
    assert not (root / "new").exists()


def test_group_costs_own_prefix_and_ranks():
    prod, delayed, contrib = {}, {}, {}
    for s in (2, 3):
        for f in range(15):
            contrib[s, 8, f] = {"total_k": list(range(8)), "total_v": list(range(8))}
            for i in range(8):
                base = dict(prefix_k=10, prefix_v=10, suffix_k=0, suffix_v=0, prefix_k_energy=10,
                            prefix_v_energy=10, suffix_k_energy=0, suffix_v_energy=0,
                            shared=0, merges=dict(beta=[2], tier=[1]))
                change = i if f < 8 else 2*i if s == 2 else -i
                prod[s, 8, i, f] = base
                delayed[s, 8, i, f] = dict(base, prefix_k=10+change, prefix_v=10+change, counts=[0]*23+[8-i],
                                            shared=i, merges=dict(beta=[i+2], tier=[0]))
    cold = list(range(1, 9))
    rows = audit.matched_lanes(prod, delayed, 3, 8, cold, (0, 1), contrib)
    assert rows[4]["order"] == "BA"
    assert rows[4]["P_v"] == 0.4 and rows[4]["W_v"] == -0.4
    assert rows[4]["C_v"] == 0.8 and rows[4]["A_v"] == pytest.approx(1.2)
    assert rows[4]["pre_beta"] == 32 and rows[4]["switch_beta"] == 28
    assert rows[4]["switch_tier"] == -7 and rows[4]["G_suffix24"] == 28
    stats = audit.lane_stats(rows, False)
    assert stats["joint"] == 7 and stats["selected_joint"] == 1
    assert stats["rho_cold24_A_k"] == 1 and stats["rho_G_suffix24_A_v"] == -1
    assert stats["rho_pre_beta_P_v"] == 1 and stats["rho_pre_shared_pct_P_v"] is None
