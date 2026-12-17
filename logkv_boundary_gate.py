"""B-only crossed 32K gate. Run at the repository root with diag.sh. Report needs only Python."""

import argparse
import inspect
import json
import math
import os
import struct
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

import analyze_boundary_gate as gate
import logkv_p1 as p1
from logkv_8k_smoke import BASE, require

FLUSH = 2048
CUT = 16384
LENGTH = 2 * CUT
ORDERS = ("AA", "AB", "BB", "BA")
BPLUS_PHASE = {1: 3.7, 2: "3.6b"}
BUCKETS = ("winner_unchanged", "changed_direct", "lost_admission", "changed_orphan")
RATES = (
    "orphan_frac",
    "admission_rate",
    "semantic_admission",
    *BUCKETS,
    "threshold_band",
    "novel_frac",
    "nn_zero_frac",
    "mixed_frac",
    "mix_k_share",
    "mix_v_share",
)
DIFF = ("mean_excess", "conditional_excess")


def digest(ids):
    return sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def select_books(candidates):
    """Lexical proxy only. Downweight common tokens and pair disjoint sources."""
    require(len(candidates) >= 4, "need four distinct documents with at least 32768 tokens")
    counts = [Counter(ids) for _, ids in candidates]
    freq = Counter(k for c in counts for k in c)
    vectors = []
    for c in counts:
        v = {k: math.log1p(n) * math.log1p(len(counts) / freq[k]) for k, n in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values()))
        vectors.append({k: x / norm for k, x in v.items()})
    sims = {
        (i, j): sum(vectors[j].get(k, 0) * x for k, x in vectors[i].items())
        for i, j in combinations(range(len(counts)), 2)
    }
    far = min(sims, key=sims.get)
    close = max((ij for ij in sims if set(ij).isdisjoint(far)), key=sims.get)
    print(f"Token cosine (selection proxy) pair1={sims[far]:.3f} pair2={sims[close]:.3f}")
    return [candidates[i] for i in (*far, *close)]


def documents(tokenizer, paths, source):
    def encode(text):
        return tokenizer.encode(text, bos=False, eos=False, max_length=LENGTH).tolist()

    if paths:
        return [(str(p.resolve()), encode(p.read_text(encoding="utf-8"))) for p in paths]
    from eval_tasks.long_ppl.long_ppl_utils import _files, _texts

    require(source, "set LONG_PPL_BOOKS or supply --texts A.txt B.txt C.txt D.txt")
    candidates, seen = [], set()
    for path in _files(source):
        for i, text in enumerate(_texts(path), 1):
            ids = encode(text)
            if len(ids) < LENGTH:
                continue
            spans = {digest(ids[:CUT]), digest(ids[CUT:])}
            if len(spans) != 2 or seen.intersection(spans):
                continue
            candidates.append((f"{path.resolve()}#text={i}", ids))
            seen.update(spans)
            if len(candidates) == 8:
                return select_books(candidates)
    return select_books(candidates)


def crossed_inputs(docs):
    require(len(docs) == 4, "expected two document pairs")
    halves, sources, prompts, sequences = {}, {}, [], []
    for i, (name, ids) in enumerate(docs):
        require(len(ids) >= LENGTH, f"{name} has only {len(ids)} tokens, need {LENGTH}")
        key = f"{i // 2 + 1}{'AB'[i % 2]}"
        halves[key] = ids[:CUT], ids[CUT:LENGTH]
        sources[key] = {"source": name, "hashes": list(map(digest, halves[key]))}
    require(len({h for doc in sources.values() for h in doc["hashes"]}) == 8, "duplicate 16K span")
    for pair in (1, 2):
        for order in ORDERS:
            a, b = (f"{pair}{letter}" for letter in order)
            ids = halves[a][0] + halves[b][1]
            sequences.append(
                {
                    "seq": len(prompts),
                    "label": f"pair{pair}_{order}",
                    "pair": pair,
                    "order": order,
                    "boundaries": [CUT],
                    "sha256": digest(ids),
                    "documents": [{"id": a, "start": 0}, {"id": b, "start": CUT}],
                }
            )
            prompts.append(ids)
    return prompts, {"flush_tokens": FLUSH, "sources": sources, "sequences": sequences}


def clear_diagnostics():
    for key in list(os.environ):
        if key.startswith(
            ("LOGKV_P1_", "LOGKV_ROUTING_DIAG_", "LOGKV_CALIB_", "LOGKV_ROUTE_EQUIV_", "LOGKV_DUAL_ROUTE_")
        ):
            del os.environ[key]


def collect(args):
    import torch

    import eval as ev
    from unused.niah_needle_trace import _probe_model_paths

    root = args.out.resolve()
    require(not root.exists(), f"{root} exists; use report or choose a new --out")
    require(int(os.getenv("WORLD_SIZE", "1")) == 1, "launch once with diag.sh, without torchrun")
    if args.gpus == 8:
        require(torch.cuda.device_count() >= 8, "--gpus 8 requires eight visible CUDA devices")
    table = p1.read(args.table)
    p1.validate(table["s_h"])
    p1.restore_checkpoint(args.table.parent)
    cfg = ev._coerce_yaml_sci_floats(ev.expand_env_vars(ev._load_yaml_config(str(BASE), "")))
    checkpoint, tok_dir = _probe_model_paths(ev, cfg, os.getenv("EVAL_CHECKPOINT_DIR"))
    tok_dir = str(ev._find_tokenizer_dir(checkpoint, tok_dir))
    tokenizer = ev.Tokenizer(tok_dir)
    books = os.getenv("LONG_PPL_BOOKS") or cfg.get("long_ppl_books")
    prompts, meta = crossed_inputs(documents(tokenizer, args.texts, books))
    kwargs = {
        k: cfg[k]
        for k in inspect.signature(ev.LogKVLM).parameters
        if k.startswith("log_kv_") and cfg.get(k) is not None
    }
    kwargs.update(
        log_kv_semantic_s_h_path=str(root / "winner.json"),
        log_kv_cluster_lambda_rel=1.0,
        log_kv_semantic_lambda_attach=1.0,
        log_kv_semantic_seed_stop=False,
        log_kv_semantic_seed_mode="legacy",
        log_kv_semantic_novelty_dispatch=False,
    )
    clear_diagnostics()
    root.mkdir(parents=True)
    p1.write(root / "winner.json", table)
    p1.write(
        root / "boundaries.json", dict(meta, checkpoint=checkpoint, tokenizer=tok_dir, config=kwargs, gpus=args.gpus)
    )
    model_args = dict(
        checkpoint_dir=checkpoint,
        tokenizer_dir=tok_dir,
        arch_name=cfg["arch_name"],
        config_overrides=cfg["config_overrides"],
        eval_prefill_chunk=LENGTH,
        **kwargs,
    )
    if args.gpus == 1:
        prefill(root, enumerate(prompts), model_args)
        return

    # Independent model replicas. No distributed process group or cross-device reductions.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    torch.multiprocessing.spawn(worker, args=(root, prompts, model_args), nprocs=8)
    merge_workers(root)


def worker(seq, root, prompts, model_args):
    import torch

    torch.cuda.set_device(seq)
    folder = root / f"gpu{seq}"
    folder.mkdir()
    prefill(folder, [(seq, prompts[seq])], model_args)


def merge_workers(root, *, phase26=False, phase3=False, phase33=False, phase34b=False, phase36b=False):
    """Concatenate in prompt order. Each private collector saw only local sequence zero."""
    (root / "stage1").mkdir()
    files = [
        ("prompts", 1),
        ("dispatch", 36 * 15),
        ("shadow", len(p1.LAYERS) * 8 * 15),
        ("stage1/routing_diag_rank0", 36 * 8 * 15),
    ]
    if phase26:
        files.append(("lb", len(p1.LAYERS) * 8 * 7))
    if phase3 or phase33:
        files.append(("held" if phase33 else "delayed", len(p1.LAYERS) * 8 * 15))
    if phase34b:
        files.append(("split", len(p1.LAYERS) * 8 * 15))
    if phase36b:
        files.append(("bplus", len(p1.LAYERS) * 8 * 15))
    for name, count in files:
        with (root / f"{name}.jsonl").open("x") as out:
            for seq in range(4 if phase26 or phase33 or phase34b or phase36b else 8):
                folder = root / f"gpu{seq}"
                rows = p1.records(folder, name)
                require(len(rows) == count, f"incomplete {name} in {folder}")
                for row in rows:
                    if name in ("shadow", "lb", "delayed", "held", "split", "bplus", "stage1/routing_diag_rank0"):
                        require(row["seq"] == 0, f"unexpected local sequence in {folder}")
                        row["seq"] = seq
                    print(json.dumps(row, allow_nan=False), file=out)


def prefill(root, jobs, model_args):
    import torch

    import eval as ev
    from litgpt.log_kv_p1 import record_prompt

    os.environ.update(
        LOGKV_P1_DIR=str(root),
        LOGKV_P1_SHADOW_LAYERS=",".join(map(str, p1.LAYERS)),
        LOGKV_ROUTING_DIAG_DIR=str(root / "stage1"),
        LOGKV_ROUTING_DIAG_NN_STRIDE="1",
        LOGKV_GATE_BOUNDARY=str(CUT),
    )
    lm = ev.LogKVLM(**model_args)
    require(
        (
            lm.config.n_layer,
            lm.config.n_query_groups,
            lm.log_kv_cluster_k_max,
            lm.log_kv_recent_size,
            lm.log_kv_semantic_flush_granularity,
        )
        == (36, 8, 24, FLUSH, FLUSH)
        and not lm.log_kv_semantic_capacity_beta
        and not lm.log_kv_semantic_capacity_hard_cap_mult,
        "expected uncapped Qwen8B K24, 2048 recent and flush",
    )
    with torch.inference_mode():
        for seq, ids in jobs:
            label = f"pair{seq // 4 + 1}"
            if os.getenv("LOGKV_P1_PHASE36B") == "1":
                label = f"pair{os.getenv('LOGKV_P1_BP_PAIR', '2')}_B+Bplus"
            elif os.getenv("LOGKV_P1_PHASE34B") == "1":
                label = f"pair{os.getenv('LOGKV_P1_J_PAIR', '1')}_B+J"
            elif os.getenv("LOGKV_P1_PHASE33") == "1":
                label += "_B+H"
            elif os.getenv("LOGKV_P1_PHASE3") == "1":
                label += "_B+G"
            elif os.getenv("LOGKV_P1_PHASE2") == "1":
                label = "pair1_B" if seq < 4 else "pair1_E"
            total = 4 if any(os.getenv("LOGKV_P1_PHASE"+p) == "1" for p in ("26", "33", "34B", "36B")) else 8
            print(f"[{seq + 1}/{total}] {label}_{ORDERS[seq % 4]} -> {root}", flush=True)
            lm._set_eval_cache()
            tokens = torch.tensor(ids, device=lm.device, dtype=torch.long)
            record_prompt(tokens)
            logits = lm._forward(tokens, 0, LENGTH - 1)
            require(torch.isfinite(logits).all().item(), f"nonfinite logits seq={seq}")


def pressure(r):
    metrics = gate.lane_metrics(r)
    del metrics["attach_gap_p50"], metrics["nn_p50_n"]
    for name in ("semantic_min_p50", "semantic_min_p90", "semantic_min_p99", "nn_nonzero_p50"):
        value = r[name]
        metrics[name + "_n"] = value / r["r2"] if value is not None else None
    for name in (
        "semantic_admission",
        *BUCKETS,
        "threshold_band",
        "novel_frac",
        "nn_zero_frac",
        "semantic_max_n",
        *DIFF,
    ):
        metrics[name] = r[name]
    nn = metrics["nn_nonzero_p50_n"]
    metrics["winner_over_nn"] = metrics["sw_p50_n"] / nn if nn else None
    return metrics


def storage(r):
    result = {"mixed_frac": r["mixed_mass"] / r["mass"]}
    for key in ("k", "v"):
        total = r[key + "_realized"]
        ideal = r[key + "_ideal"]
        require(
            math.isclose(r["prefix_" + key] + r["suffix_" + key], total, abs_tol=1e-8)
            and 0 <= r["mix_" + key] <= ideal * (1 + 1e-9) + 1e-8,
            "invalid source SSE",
        )
        result["mix_" + key + "_share"] = r["mix_" + key] / ideal if ideal else None
        for source in ("prefix", "suffix"):
            count = r[source + "_mass"]
            name = source + "_" + key
            result[name + "_per_token"] = r[name] / count if count else None
    return result


def load(root, *, phase2=False, phase26=False, phase3=False, phase33=False, phase34b=False, phase35=False,
         bplus_pair=None):
    meta = p1.read(root / "boundaries.json")
    nseq = 4 if phase26 or phase33 or phase34b or phase35 or bplus_pair else 8
    expected = 3.3 if phase33 else 3 if phase3 else 2.6 if phase26 else 2 if phase2 else None
    if phase34b or phase35:
        expected = 3.5 if phase35 else "3.4b"
    if bplus_pair is not None:
        expected = BPLUS_PHASE[bplus_pair]
    require(meta.get("phase") == expected, "wrong report entry point")
    phase2 = phase2 or phase26
    phase3 = phase3 or phase33 or phase34b or phase35 or bplus_pair is not None
    seqs = meta["sequences"]
    require(len(seqs) == nseq and meta["flush_tokens"] == FLUSH, "invalid crossed sequences")
    require(
        p1.records(root, "prompts") == [{"tokens": LENGTH, "sha256": s["sha256"]} for s in seqs],
        "prompt hash or order mismatch",
    )
    for i, s in enumerate(seqs):
        pair = bplus_pair or (2 if phase35 else 1 if phase2 else 1 + i // 4)
        require(
            (s["seq"], s["pair"], s["order"], s["boundaries"]) == (i, pair, ORDERS[i % 4], [CUT]),
            f"invalid boundary/order seq={i}",
        )
    scales = p1.read(root / "winner.json")["s_h"]
    p1.validate(scales)
    events = defaultdict(list)
    for event in p1.records(root, "dispatch"):
        events[event["layer"]].append(event)
    rows = p1.smoke.table(root / "stage1", "routing_diag")
    table, states = {}, {}
    for layer in range(36):
        require(len(events[layer]) == nseq * 15, f"incomplete dispatch L{layer}")
        for i, e in enumerate(events[layer]):
            seq, f = divmod(i, 15)
            historical = phase2 and seq >= 4
            require(
                e["start"] == f * FLUSH and e["valid"] == FLUSH * 8
                and (historical or e["active_after"] == [[24] * 8]),
                f"incomplete or unsaturated B dispatch L{layer} seq={seq} flush={f}",
            )
            if seq % 2 and f < 8:
                require(
                    e["assignment_sha256"] == events[layer][i - 15]["assignment_sha256"],
                    f"prefix assignment mismatch L{layer} seq={seq} flush={f}",
                )
            for g in range(8):
                k = layer, g, seq, f
                r = rows.pop(k, None)
                require(
                    r
                    and r["n_tokens"] == FLUSH
                    and r["min_pos"] == f * FLUSH
                    and r["max_pos"] == (f + 1) * FLUSH - 1
                    and r["K_max"] == 24
                    and r["seed_stop"] == historical
                    and r["historical"] == historical
                    and r["active_before"] == (events[layer][i - 1]["active_after"][0][g] if f else 0)
                    and (not historical or r["seed_r2"] == p1.fp32(3 * r["r2"]))
                    and r["r2"] == p1.fp32(scales[layer][g]),
                    f"missing or invalid gate record {k}",
                )
                if not f:
                    continue
                if f == 8:
                    ref = states.setdefault((layer, seq // 2), r["routing_state_sha256"])
                    require(r["routing_state_sha256"] == ref, f"boundary routing state mismatch {k}")
                require(
                    sum(r[b] for b in BUCKETS) == 1
                    and r["semantic_admission"] - r["admission_rate"] == r["lost_admission"]
                    and r["lost_admission"] <= r["threshold_band"],
                    f"temporal partition {k}",
                )
                table[k] = pressure(r)
                if seq % 2 and f < 8:
                    require(table[k] == table[layer, g, seq - 1, f], f"prefix geometry mismatch {k}")
    require(not rows and len(events) == 36, "unexpected routing rows")

    ladder = p1.records(root, "shadow")
    seen = set()
    prefix = {}
    for r in ladder:
        layer, g, s, f = k = tuple(r[x] for x in ("layer", "g", "seq", "flush"))
        mass = (f + 1) * FLUSH
        require(
            k not in seen
            and layer in p1.LAYERS
            and g in range(8)
            and s in range(nseq)
            and f in range(15)
            and r["match"]
            and r["mass"] == mass
            and r["prefix_mass"] == min(mass, CUT)
            and r["suffix_mass"] == max(0, mass - CUT),
            f"invalid shadow row {k}",
        )
        seen.add(k)
        values = storage(r)
        if phase2 or phase3:
            values.update({n: r[n] for n in ("merges", "private", "shared", "copies", "cache_bytes",
                                             "prefix_k_energy", "prefix_v_energy")})
        if f >= 8:
            table[k].update(values)
        else:
            ref = prefix.setdefault((layer, g, s // 2, f), values)
            require(ref == values, f"prefix ladder mismatch {k}")
        r.update(
            values,
            label=seqs[s]["label"],
            prefix=seqs[s]["documents"][0]["id"],
            suffix=seqs[s]["documents"][1]["id"],
            d=f - 8,
        )
    require(len(seen) == len(p1.LAYERS) * 8 * nseq * 15, "incomplete shadow coverage")
    if phase2 or phase3:
        return events, ladder
    gate.save(root, "ladder_by_source.csv", ladder)
    return table


def contrast(name, aa, ab, bb, ba):
    """Compute within-lane effects first. Compare new-token SSE on the SAME suffix."""
    if name.startswith("suffix_"):
        aa, bb = bb, aa
    unit = "pp" if name in RATES else "delta" if name in DIFF else "%"

    def difference(x, base):
        if x is None or base is None:
            return None
        if unit == "%":
            return math.log(x / base) if min(x, base) > 0 else None
        return (x - base) * (100 if unit == "pp" else 1)

    a, b = difference(ab, aa), difference(ba, bb)
    both = (a + b) / 2 if a is not None and b is not None else None

    def display(x):
        return 100 * math.expm1(x) if unit == "%" and x is not None else x

    return unit, display(a), display(b), display(both)


def report(root):
    table = load(root)
    by_layer = defaultdict(list)
    lanes = []
    for (layer, g, s, f), aa in table.items():
        if s % 4 or f < 8:
            continue
        pair, d = s // 4 + 1, f - 8
        for name in aa:
            raw = [table[layer, g, s + i, f][name] for i in range(4)]
            unit, a, b, effect = contrast(name, *raw)
            row = dict(
                pair=pair,
                layer=layer,
                g=g,
                d=d,
                metric=name,
                unit=unit,
                **dict(zip(ORDERS, raw)),
                AB_effect=a,
                BA_effect=b,
                crossed=effect,
            )
            # Same-doc control profiles relative to the clean, non-cold prefix.
            if f == 8 and name in table[layer, g, s, 1]:
                for i in (0, 2):
                    pre = [table[layer, g, s + i, j][name] for j in range(1, 8)]
                    valid = [x for x in pre if x is not None]
                    baseline = median(valid) if valid else None
                    row[ORDERS[i] + "_vs_pre"] = contrast(name, baseline, raw[i], None, None)[1]
            lanes.append(row)
            for scope in (layer, "all"):
                by_layer[pair, scope, d, name, unit].append(row)
    gate.save(root, "crossed_lane.csv", lanes)
    summary = []
    lines = [
        "B-only 32K | 2 pairs x 4 prompts | 15 archived flushes | matched prefix assignments",
        "Medians of within-lane crossed effects. % geometric change, pp percentage points, delta normalized difference.",
        "d=0 first new flush, d=1..6 subsequent updates. Layer 0 is a lexical control.",
        "Prefix SSE compares identical prefixes. Suffix SSE compares identical suffix tokens under different histories.",
        "Routing uses Torch pre-RoPE geometry. Ladder audits actual post-RoPE K and V, layers 0/8/16/24/32.",
    ]
    for (pair, layer, d, name, unit), rows in by_layer.items():
        valid = [r["crossed"] for r in rows if r["crossed"] is not None]
        item = {
            "pair": pair,
            "layer": layer,
            "d": d,
            "metric": name,
            "unit": unit,
            "n": len(valid),
            "total": len(rows),
            "frac_up": sum(x > 0 for x in valid) / len(valid) if valid else None,
        }
        for key in ("AB_effect", "BA_effect", "crossed", "AA_vs_pre", "BB_vs_pre"):
            item[key] = gate.quantile([r.get(key) for r in rows], 0.5)
        summary.append(item)
    gate.save(root, "crossed.csv", summary)
    for pair in (1, 2):
        lines.append(
            f"\nPair {pair}                           d=0     d=1     d=2     d=3     d=4     d=5     d=6    AA/BB d0 vs pre"
        )
        profile = defaultdict(list)
        for r in summary:
            if r["pair"] == pair and r["layer"] == "all":
                profile[r["metric"], r["unit"]].append(r)
        for (name, unit), points in profile.items():
            first = points[0]
            lines.append(
                f"{name:>25} {unit:5} "
                + " ".join(f"{gate.fmt(r['crossed'], 4):>7}" for r in points)
                + f"    {gate.fmt(first['AA_vs_pre'], 4)}/{gate.fmt(first['BB_vs_pre'], 4)}"
            )
    text = "\n".join(lines) + "\n"
    (root / "gate_report.txt").write_text(text, encoding="utf-8")
    print(text, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument(
        "--gpus", type=int, choices=(1, 8), default=1, help="one GPU per prompt with 8, serial by default"
    )
    run.add_argument("--table", type=Path, required=True, help="P1 winner.json")
    run.add_argument("--texts", nargs=4, type=Path, help="ordered UTF-8 sources instead of LONG_PPL_BOOKS")
    run.add_argument("--out", type=Path, required=True, help="new directory")
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.cmd == "run":
        collect(args)
    report(args.out)


if __name__ == "__main__":
    main()
