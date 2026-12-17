"""Phase 3.4a. Replay J storage counts on G assignments from Phase 3.3, using only the standard library."""
import argparse
from pathlib import Path

import logkv_phase33 as phase33
from logkv_phase2 import FLUSH, LENGTH, ORDERS, arm_configs, gate, p1, require
from logkv_phase26 import WIDTH, occupancy

SLOTS = 24
CAP = SLOTS * WIDTH


def snapshot(physical, moved=0):
    """Snapshot after cumulative writes. Moved singletons bypass Beta and enter the shared tier once."""
    l0, l1, spill = map(sum, zip(*map(occupancy, physical)))
    # Every four-to-two or two-to-one cut removes one row per output, including singleton outputs.
    beta_rows = l1 + spill
    incoming = spill + moved
    shared = min(incoming, CAP)
    return dict(l0=l0, l1=l1, private=l0+l1, beta_rows=beta_rows, tier_in=incoming,
                shared=shared, tier_merges=incoming-shared, rows=l0+l1+shared)


def replay(records, label):
    """One (document, layer, KV group). Never use release-flush tokens to complete the early segment."""
    cold = records[0]["counts"]
    owner = max(range(SLOTS-1), key=cold.__getitem__)  # first ID wins ties
    hist = [0]*SLOTS
    sealed = moved = tier_merges = 0
    free = CAP
    release = margin = None
    full = {"G": None, "J": None}
    for f, r in enumerate(records):
        if SLOTS-1 in r["opened"]:
            release, moved = f, sealed
            margin = free - moved
            require(margin >= 0, f"J transfer cannot fit {label} f={f}: {moved} rows, {free} free")

        hist = [a+b for a, b in zip(hist, r["counts"])]
        g = snapshot(hist)
        tier_merges += sum(r["merges"]["tier"])
        require([g["l0"], g["l1"]] == r["levels"] and g["shared"] == r["shared"]
                and g["tier_merges"] == tier_merges, f"G occupancy or tier merge mismatch {label} f={f}")

        # Before release P24 holds only the oldest segment. Afterwards it holds only G's new center.
        physical = hist.copy()
        if release is None:
            sealed = min(WIDTH, hist[owner])
            physical[-1] = sealed
        physical[owner] -= sealed
        j = snapshot(physical, moved)
        free = CAP - j["shared"]
        saved = g["beta_rows"] - j["beta_rows"]
        extra = j["tier_merges"] - g["tier_merges"]
        gain = j["rows"] - g["rows"]
        require(sum(physical) + moved == (f+1)*FLUSH and min(physical) >= 0
                and 0 <= saved <= WIDTH//2 and gain == saved-extra, f"J accounting mismatch {label} f={f}")
        row = dict(flush=f, d=f-8, owner=owner, owner_count=hist[owner], sealed=sealed,
                   release_f=release, moved=moved, move_margin=margin,
                   saved_beta_rows=saved, extra_tier_merges=extra, gain=gain)
        for arm, state in (("G", g), ("J", j)):
            if full[arm] is None and state["shared"] == CAP:
                full[arm] = f
            row[arm+"_full_f"] = full[arm]
            row.update({arm+"_"+key: value for key, value in state.items()})
        yield row


def aggregate(rows, layer):
    first = rows[0]
    out = dict(order=first["order"], layer=layer, flush=first["flush"], d=first["d"], lanes=len(rows))
    counts = [k for k in first if k.startswith(("G_", "J_")) and not k.endswith("_full_f")]
    for key in ("B_rows", "sealed", "moved", "saved_beta_rows", "extra_tier_merges", "gain", *counts):
        out[key] = sum(r[key] for r in rows)
    margins = [r["move_margin"] for r in rows if r["release_f"] is not None]
    out.update(released=len(margins), min_move_margin=min(margins, default=None),
               more=sum(r["gain"] > 0 for r in rows), fewer=sum(r["gain"] < 0 for r in rows))
    # Compute saturation at group capacity, never on the sum of several groups' free slots.
    for arm in ("G", "J"):
        out[arm+"_full"] = sum(r[arm+"_full_f"] is not None for r in rows)
    leads = [r["G_full_f"] - r["J_full_f"] for r in rows
             if r["G_full_f"] is not None and r["J_full_f"] is not None]
    out.update(earlier=sum(n > 0 for n in leads), max_lead=max([0, *leads]),
               J_only=out["J_full"]-len(leads), G_only=out["G_full"]-len(leads))
    return out


def reference(root):
    meta = p1.read(root / "boundaries.json")
    require(meta.get("phase") == 3.3, "expected merged Phase 3.3 Pair 1 logs")
    cfg = arm_configs(meta["config"], root / "winner.json")["B"]
    require(meta["eval_prefill_chunk"] == LENGTH and meta["config_overrides"]["block_size"] == 33792
            and cfg["log_kv_B_prime"] == 370 and not cfg.get("log_kv_alpha_exact_tokens")
            and cfg.get("log_kv_seg_gap_max") is None, "expected unsegmented Phase 3.3 K24/P1024")
    return phase33.validate(root)


def analyze(root):
    return replay_all(reference(root))


def replay_all(data):
    """Reuse the same reference arithmetic when checking the real Phase 3.4b ladder."""
    _, prod, delayed, _ = data
    lanes, totals = [], []
    for s, doc in enumerate(ORDERS):
        by_flush = [[] for _ in range(15)]
        for layer in p1.LAYERS:
            # Reuse Phase 3.3 schedule, mass, energy and tier checks on all three recorded arms.
            list(phase33.paired(*data, s, layer))
            groups = []
            for group in range(8):
                records = [delayed[s, layer, group, f] for f in range(15)]
                groups.append(replay(records, (doc, layer, group)))
            for f, batch in enumerate(zip(*groups)):
                for group, row in enumerate(batch):
                    b = prod[s, layer, group, f]
                    row.update(order=doc, layer=layer, g=group, B_rows=b["private"]+b["shared"])
                lanes.extend(batch)
                by_flush[f].extend(batch)
                totals.append(aggregate(batch, layer))
        totals.extend(aggregate(batch, "ALL5") for batch in by_flush)
    return lanes, totals


def summary(totals):
    lines = ["Phase 3.4a | Pair 1 | Phase 3.3 B/G/H checked | J on G counts, first 356 of f0 leader",
             "5 layers x 8 groups | rows exclude copies | gain = saved Beta rows - extra tier merges",
             "doc  f | rows B G J | saved extra gain | +/- groups | full G->J"]
    ends = []
    for r in totals:
        if r["layer"] != "ALL5" or r["flush"] not in (0, 7, 8, 14):
            continue
        if r["flush"] < 8 and r["order"] in ("AB", "BA"):
            continue  # matched prefixes
        lines.append(f"{r['order']:3} {r['flush']:2} | {r['B_rows']} {r['G_rows']} {r['J_rows']} | "
                     f"{r['saved_beta_rows']} {r['extra_tier_merges']:+d} {r['gain']:+d} | "
                     f"{r['more']}/{r['fewer']} | {r['G_full']}->{r['J_full']}")
        if r["flush"] == 14:
            ends.append(r)
    lines.append("doc | released/40 moved min_free_after_move | J earlier (both full) max_lead_flushes J_only G_only")
    for r in ends:
        slack = r["min_move_margin"] if r["released"] else "NA"
        lines.append(f"{r['order']} | {r['released']}/40 {r['moved']} {slack} | "
                     f"{r['earlier']} {r['max_lead']} {r['J_only']} {r['G_only']}")
    lines.append("Rows only. Beta rows include singleton outputs. J non-singleton Beta merges and K/V NMSE unknown.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="merged Phase 3.3 directory")
    parser.add_argument("--out", type=Path, help="new directory for CSVs and report (default stdout only)")
    args = parser.parse_args()
    if args.out:
        require(not args.out.exists() and not args.out.resolve().is_relative_to(args.root.resolve()),
                "choose a new output directory outside the Phase 3.3 input")
    lanes, totals = analyze(args.root)
    report = summary(totals)
    if args.out:
        args.out.mkdir(parents=True)
        gate.save(args.out, "phase34a_lanes.csv", lanes)
        gate.save(args.out, "phase34a_paired.csv", totals)
        (args.out / "phase34a_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
