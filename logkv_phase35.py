"""Pair 2 cross-document check of the unchanged 356-row J policy on Phase 3 B inputs."""
import argparse
import os
from pathlib import Path

import logkv_phase3 as phase3
import logkv_phase33 as phase33
import logkv_phase34b as shadow
import phase34a
from logkv_phase2 import ORDERS, bg, gate, p1, require


def prepare(ref, root, tokenizer):
    prompts, model_args, meta, data = phase33.read_pair(ref, root, tokenizer, pair=2)
    # Replay all 15 flushes before creating the output or launching any model.
    # The shared tier must fit every migration without a forced merge or truncation.
    lanes, totals = phase34a.replay_all((*data, None))
    phase33.save_pair(root, dict(meta, phase=3.5), data)
    gate.save(root, "phase35_replay_lanes.csv", lanes)
    gate.save(root, "phase35_replay_paired.csv", totals)
    print("Pair 2 | Phase 3 B/G verified | 356-row replay | released/40 moved min_free_after_move d6_gain",
          flush=True)
    for row in totals:
        if row["layer"] == "ALL5" and row["d"] == 6:
            print(f"{row['order']} {row['released']}/40 {row['moved']} {row['min_move_margin']} {row['gain']:+d}",
                  flush=True)
    return prompts, model_args


def worker(seq, root, prompts, model_args):
    os.environ["LOGKV_P1_J_PAIR"] = "2"
    shadow.worker(seq, root, prompts, model_args)


def collect(args):
    import torch
    import eval as ev

    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need four visible GPUs")
    ref, root = args.reference.resolve(), args.out.resolve()
    old = p1.read(ref / "boundaries.json")
    require(old.get("phase") == 3, "expected the merged eight-sequence Phase 3 directory")
    require((Path(old["checkpoint_dir"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    bg.clear_diagnostics()
    prompts, model_args = prepare(ref, root, ev.Tokenizer(old["tokenizer_dir"]))
    print(f"Pair 2 | B + J | {' '.join(ORDERS)}", flush=True)
    torch.multiprocessing.spawn(worker, args=(root, prompts, model_args), nprocs=args.gpus)
    bg.merge_workers(root, phase34b=True)


def report(root):
    events, prod, delayed = phase3.validate(root, phase35=True)
    phase33.check_reference(root, prod, delayed)
    data = events, prod, delayed, None
    replay = shadow.check_replay(root, data, prefix="phase35_replay")
    shadow.write_report(root, data, replay, pair=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gpus", type=int, choices=[4], default=4)
    run.add_argument("--reference", type=Path, required=True, help="Phase 3 merged logs for both pairs")
    run.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        collect(args)
    report(args.out)


if __name__ == "__main__":
    main()
