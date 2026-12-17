"""Phase 3.6a. Replay B+ storage on both Phase 3 pairs using B assignments only (standard library)."""
import argparse
from pathlib import Path

from logkv_phase2 import FLUSH, LENGTH, ORDERS, arm_configs, gate, p1, require
from logkv_phase3 import validate_b
from phase34a import CAP, SLOTS, WIDTH, snapshot


def replay(batches, label):
    """One sequence, layer and group. The boundary is a reporting label only."""
    hist = [0]*SLOTS
    full = {"B": None, "BP": None}
    sent = 0
    for f, counts in enumerate(batches):
        require(len(counts) == SLOTS and all(type(n) is int and n >= 0 for n in counts)
                and sum(counts) == FLUSH, f"invalid B counts {label} f={f}")
        if f == 0:
            require(all(counts), f"B did not open all 24 centres {label}")
            owner = counts.index(max(counts))  # the lowest ID wins ties across all 24
        hist = [n+x for n, x in zip(hist, counts)]
        direct = min(counts[owner], WIDTH-sent)
        sent += direct
        private = hist.copy()
        private[owner] -= sent
        # Direct singletons enter the ordinary shared tier immediately. They may
        # subsequently merge. 'sent' counts admissions, not surviving singletons.
        b, bp = snapshot(hist), snapshot(private, sent)
        saved = b["beta_rows"] - bp["beta_rows"]
        extra = bp["tier_merges"] - b["tier_merges"]
        gain = bp["rows"] - b["rows"]
        require(sent == min(hist[owner], WIDTH) and sum(private)+sent == (f+1)*FLUSH
                and 0 <= saved <= WIDTH//2 and extra >= 0 and gain == saved-extra,
                f"B+ accounting mismatch {label} f={f}")
        row = dict(flush=f, d=f-8, owner=owner, owner_count=hist[owner], direct=direct, sent=sent,
                   saved_beta_rows=saved, extra_tier_merges=extra, gain=gain)
        for arm, state in (("B", b), ("BP", bp)):
            if full[arm] is None and state["shared"] == CAP:
                full[arm] = f
            row[arm+"_full_f"] = full[arm]
            row.update({arm+"_"+k: v for k, v in state.items()})
        yield row


def aggregate(rows, layer):
    first = rows[0]
    out = {k: first[k] for k in ("pair", "order", "flush", "d")}
    out.update(layer=layer, lanes=len(rows))
    fields = [k for k in first if k.startswith(("B_", "BP_")) and not k.endswith("_full_f")]
    for k in ("direct", "sent", "saved_beta_rows", "extra_tier_merges", "gain", *fields):
        out[k] = sum(r[k] for r in rows)
    out.update(complete=sum(r["sent"] == WIDTH for r in rows),
               more=sum(r["gain"] > 0 for r in rows), fewer=sum(r["gain"] < 0 for r in rows))
    # Saturation is local to each KV group. A B+ only fill has no finite lead over B yet.
    for arm in ("B", "BP"):
        out[arm+"_full"] = sum(r[arm+"_full_f"] is not None for r in rows)
    leads = [r["B_full_f"]-r["BP_full_f"] for r in rows if r["B_full_f"] is not None]
    out.update(earlier=sum(n > 0 for n in leads), max_lead=max(leads, default=0),
               BP_only=out["BP_full"]-out["B_full"])
    return out


def analyze(root):
    meta = p1.read(root / "boundaries.json")
    require(meta.get("phase") == 3, "expected the original merged Phase 3 directory for both pairs")
    cfg = arm_configs(meta["config"], root / "winner.json")["B"]
    require(meta["eval_prefill_chunk"] == LENGTH and meta["config_overrides"]["block_size"] == 33792
            and cfg["log_kv_B_prime"] == 370 and not cfg.get("log_kv_alpha_exact_tokens")
            and cfg.get("log_kv_seg_gap_max") is None, "expected unsegmented Phase 3 K24/P1024")
    return replay_all(*validate_b(root))


def replay_all(events, prod, *, local_pair=None):
    """Use the merged Phase 3 order or four locally numbered sequences from one pair."""
    lanes, totals = [], []
    sizes = {}
    for s in range(8 if local_pair is None else 4):
        pair, doc = 1+s//4 if local_pair is None else local_pair, ORDERS[s%4]
        by_flush = [[] for _ in range(15)]
        for layer in p1.LAYERS:
            loads = [e["loads"] for e in events[layer][s*15:(s+1)*15]]
            require(all(len(batch) == 8 for batch in loads), f"incomplete B loads L{layer} seq={s}")
            groups = []
            for g in range(8):
                label = (pair, doc, layer, g)
                counts = [batch[g]["counts"] for batch in loads]
                if s % 2:
                    control = events[layer][(s-1)*15:(s-1)*15+8]
                    require(counts[:8] == [e["loads"][g]["counts"] for e in control],
                            f"B prefix load mismatch {label}")
                group = []
                merges = 0
                for f, row in enumerate(replay(counts, label)):
                    load = loads[f][g]
                    require(len(load["direct"]) == len(load["orphan"]) == SLOTS
                            and [a+b for a, b in zip(load["direct"], load["orphan"])] == counts[f],
                            f"B admission counts mismatch {label} f={f}")
                    b = prod[s, layer, g, f]
                    tier = b["merges"]["tier"]
                    require(len(tier) == SLOTS and min(tier) >= 0, f"invalid B tier counts {label} f={f}")
                    merges += sum(tier)
                    require(0 < sizes.setdefault(layer, b["cache_bytes"]) == b["cache_bytes"]
                            and b["width"] == WIDTH and b["levels"] == [row["B_l0"], row["B_l1"]]
                            and b["private"] == row["B_private"] and b["shared"] == row["B_shared"]
                            and merges == row["B_tier_merges"], f"B ladder mismatch {label} f={f}")
                    row.update(pair=pair, order=doc, layer=layer, g=g)
                    group.append(row)
                groups.append(group)
            for f, batch in enumerate(zip(*groups)):
                lanes.extend(batch)
                by_flush[f].extend(batch)
                totals.append(aggregate(batch, layer))
        totals.extend(aggregate(batch, "ALL5") for batch in by_flush)
    return lanes, totals


def summary(totals):
    lines = ["Phase 3.6a | B+ on Phase 3 B counts | K24, first 356 of f0 leader straight to shared",
             "5 layers x 8 groups | gain = saved Beta rows - extra tier merges | rows exclude copies",
             "pair doc f | sent done/40 | rows B B+ | saved extra gain | +/- groups | full B->B+ early/max B+only"]
    for r in totals:
        if r["layer"] != "ALL5" or r["flush"] not in (0, 7, 14):
            continue
        if r["flush"] < 8 and r["order"] in ("AB", "BA"):
            continue  # identical prefix already shown
        lines.append(f"{r['pair']} {r['order']} {r['flush']:2} | {r['sent']:5} {r['complete']:2} | "
                     f"{r['B_rows']} {r['BP_rows']} | {r['saved_beta_rows']} {r['extra_tier_merges']} "
                     f"{r['gain']:+d} | {r['more']}/{r['fewer']} | {r['B_full']}->{r['BP_full']} "
                     f"{r['earlier']}/{r['max_lead']} {r['BP_only']}")
    lines.append("early/max: earlier fills and max lead in flushes among groups full in both arms.")
    lines.append("Sent counts admissions. Surviving singletons and K/V reconstruction errors are unknown.")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="merged Phase 3 directory")
    parser.add_argument("--out", type=Path, help="new directory for CSVs and report (default stdout only)")
    args = parser.parse_args()
    if args.out:
        require(not args.out.exists() and not args.out.resolve().is_relative_to(args.root.resolve()),
                "choose a new directory outside the Phase 3 input")
    lanes, totals = analyze(args.root)
    report = summary(totals)
    if args.out:
        args.out.mkdir(parents=True)
        gate.save(args.out, "phase36a_lanes.csv", lanes)
        gate.save(args.out, "phase36a_paired.csv", totals)
        (args.out / "phase36a_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
