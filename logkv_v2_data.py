"""Inspect packed blocks or generate the Base-model surprisal table for a CPT YAML."""
import argparse
import inspect
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from utils import expand_env_vars
from demo import _coerce_yaml_sci_floats, _load_yaml_config, block_hash, build_train_dataset, indexed_insertion, surprisal_settings
from litgpt.synthetic_retrieval import KINDS, RetrievalKit
from litgpt.tokenizer import Tokenizer


def evaluation_titles(tokenizer_dir):
    from eval_tasks.long_ppl import long_ppl_utils as books
    from eval_tasks.long_ppl.input_files import open_parquet, resolve_input
    source = os.environ["LONG_PPL_BOOKS"]
    if os.environ.get("LONG_PPL_CONCAT") == "1":
        raise ValueError("title matching requires single-book evaluation rows")
    kwargs = {"tokenizer": tokenizer_dir}
    _, tokenizer = books._tokenizer(kwargs)
    wanted = {length: {block_hash(row) for row in books._documents(kwargs, length, "LONG_PPL_BOOKS")}
              for length in (books.LONGEST_256K, books.LONGEST_1M)}
    titles = set()
    def inspect_row(row):
        text = next((row.get(k) for k in books.COLUMNS if row.get(k)), "")
        lengths = [n for n, pending in wanted.items() if pending and len(text) >= n]
        if not lengths:
            return
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        for n in lengths:
            if len(ids) >= n and (digest := block_hash(ids[:n])) in wanted[n]:
                title = row.get("title") or row.get("short_book_title") or row.get("book_title")
                if not title:
                    raise ValueError("an evaluation book has no title; supply its source title manifest")
                titles.add(" ".join(title.split()))
                wanted[n].remove(digest)

    for path in books._files(source):
        if path.suffix == ".parquet":
            with open_parquet(path) as pf:
                for batch in pf.iter_batches(batch_size=8):
                    for row in batch.to_pylist():
                        inspect_row(row)
        else:
            with open(resolve_input(path), encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        inspect_row(json.loads(line))
        if not any(wanted.values()):
            return sorted(titles)
    raise ValueError("evaluation token selections could not all be matched to book titles")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["titles", "prepare", "packing", "precompute"])
    parser.add_argument("config")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--gpus", type=int, help="number of local visible GPUs for precomputation")
    parser.add_argument("--local-dir", type=Path, help="local scratch directory for the table before copying to OBS")
    args = parser.parse_args()
    cfg = _coerce_yaml_sci_floats(expand_env_vars(_load_yaml_config(args.config, "")))
    length = cfg["context_length"]
    seed = cfg.get("data_shuffle_seed", 42)
    tok_dir = cfg.get("tokenizer_dir") or cfg["ckpt_dir"]
    titles = Path(cfg["data_dir"]).parent / "eval_book_titles.txt"
    if args.action == "prepare":
        from data import prepare_tokenized_data
        raw = cfg["raw_prolong_dir"]
        if not Path(raw).is_dir():
            raise FileNotFoundError(raw)
        smoke = cfg.get("prepare_smoke_data", cfg.get("max_steps") == 1 and not cfg.get("long_ppl_books"))
        prepare_tokenized_data(cfg.get("dataset_dir", "data"), "prolong", tok_dir, raw, length,
                               output_root=cfg["data_dir"], exclude_titles_file=None if smoke else str(titles),
                               smoke_tokens=(length + 1) * cfg["global_batch_size"] * cfg["max_steps"] if smoke else 0)
        return
    if args.output is None:
        if args.action == "precompute":
            args.output = Path(cfg["log_kv_surprisal_precomputed"])
        else:
            args.output = titles if args.action == "titles" else titles.with_name("packing.json")
    args.gpus = args.gpus if args.gpus is not None else cfg.get("precompute_gpus", 1)
    args.local_dir = args.local_dir or cfg.get("precompute_local_dir")
    if args.action == "titles":
        if cfg.get("long_ppl_books"):
            os.environ.setdefault("LONG_PPL_BOOKS", cfg["long_ppl_books"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(evaluation_titles(tok_dir)) + "\n")
        return
    tokenizer = Tokenizer(tok_dir)
    dataset = build_train_dataset(context_length=length, seed=seed, tok_dir=tok_dir, data_dir=cfg["data_dir"],
                                  dataset_dir=cfg.get("dataset_dir", "data"), data_mix_yaml=cfg.get("data_mix_yaml"))
    n = len(dataset)
    if not n or cfg.get("data_mix_yaml"):
        raise ValueError("expected a nonempty single-source block dataset")
    if args.action == "packing":
        if tokenizer.eos_id is None:
            raise ValueError("packing inspection requires an EOS token")
        sample = np.random.default_rng(seed).choice(n, min(200, n), replace=False)
        records = []
        for i in sample:
            ids = np.asarray(dataset[int(i)])
            ends = np.flatnonzero(ids == tokenizer.eos_id)
            longest = int(np.diff(np.r_[-1, ends, len(ids)]).max() - 1)
            records.append({"block": int(i), "longest_document_tokens": longest})
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    size = cfg["max_steps"] * cfg["global_batch_size"]
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.gpus <= min(size, torch.cuda.device_count()):
        raise ValueError("--gpus must fit the visible GPUs and selected block count")
    if size > n:
        raise ValueError(f"CPT requests {size} distinct blocks but the dataset has {n}")
    ids = np.random.default_rng(seed).choice(n, size=size, replace=False)
    with tempfile.TemporaryDirectory(dir=args.local_dir) as tmp:
        staging = Path(tmp)
        np.save(staging / "block_ids.npy", ids)
        for name, dtype, shape in (("bits", np.float16, (size, length + 1)), ("hashes", "S64", (size,))):
            table = np.lib.format.open_memmap(staging / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
            del table
        torch.multiprocessing.spawn(precompute_shard, (args.gpus, cfg, staging), nprocs=args.gpus, join=True)
        # OBS supports copying regular files. Publish the completion marker last.
        args.output.mkdir()
        for name in ("block_ids.npy", "bits.npy", "hashes.npy"):
            shutil.copyfile(staging / name, args.output / name)
        settings = dict(surprisal_settings(cfg), block_ids_sha256=block_hash(ids))
        (staging / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        shutil.copyfile(staging / "settings.json", args.output / "settings.json")


@torch.inference_mode()
def precompute_shard(rank, workers, cfg, staging):
    from eval import LogKVLM

    torch.cuda.set_device(rank)
    length = cfg["context_length"]
    seed = cfg.get("data_shuffle_seed", 42)
    tok_dir = cfg.get("tokenizer_dir") or cfg["ckpt_dir"]
    tokenizer = Tokenizer(tok_dir)
    dataset = build_train_dataset(context_length=length, seed=seed, tok_dir=tok_dir, data_dir=cfg["data_dir"],
                                  dataset_dir=cfg.get("dataset_dir", "data"), data_mix_yaml=None)
    if cfg.get("log_kv_gamma_surprisal") != "word_first":
        raise ValueError("precomputation requires word_first admission")
    opts = {k: v for k, v in cfg.items() if k.startswith("log_kv_") and k in inspect.signature(LogKVLM).parameters}
    lm = LogKVLM(cfg["ckpt_dir"], tokenizer_dir=tok_dir, arch_name=cfg["arch_name"],
                 config_overrides={"block_size": length + 1, "rope_adjustments": cfg["rope_adjustments"]}, **opts)
    prob = cfg.get("synthetic_retrieval_prob", 0)
    kinds = cfg.get("synthetic_kinds")
    kit = RetrievalKit.from_tokenizer(tokenizer, tuple(kinds.split(",")) if kinds else KINDS) if prob else None
    block_ids = np.load(staging / "block_ids.npy", mmap_mode="r")
    bits = np.load(staging / "bits.npy", mmap_mode="r+")
    hashes = np.load(staging / "hashes.npy", mmap_mode="r+")
    for slot in range(rank, len(block_ids), workers):
        i = int(block_ids[slot])
        row = torch.as_tensor(dataset[i]).reshape(1, -1)
        row = indexed_insertion(row, [i], kit, prob, seed, cfg.get("synthetic_facts", "2,8"),
                                cfg.get("synthetic_questions", "1,3"))
        hashes[slot] = block_hash(row.numpy())
        lm._set_eval_cache()
        chunk = lm.model.log_kv_surprisal_chunk
        for start in range(0, length + 1, chunk):
            x = row[:, start:start + chunk].to(lm._device, dtype=torch.long)
            pos = torch.arange(start, start + x.size(1), device=x.device)
            lm.model(x, input_pos=pos, lm_head_start=x.size(1) - 1)
        bits[slot] = lm.model.log_kv_surprisal_stream._rows[0]
    bits.flush()
    hashes.flush()


if __name__ == "__main__":
    main()
