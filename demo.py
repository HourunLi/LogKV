"""
logKV adaptation CPT: continue pre-training under simulated compressed-KV
(log-structured) streaming attention, so the model learns to read merged slots.
Run on already-pretrained base weights. Set log_kv_dense_mode=true for ordinary
full causal attention throughout CPT; LogKV remains the default.

Usage:
    # Single GPU debug
    python demo.py --config exp/qwen0.6b-4k/debug.yaml

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=8 demo.py --config exp/qwen0.6b-32k/cpt-base.yaml

Architecture:
    - Training: model(idx) routes through the logKV streaming simulation
      by default; dense mode uses ordinary causal attention without a KV cache.
    - Inference (eval): log-structured KV cache with O(recent + B*log N) memory
      by default; dense mode uses the standard full KV cache with O(N) memory.
"""

import os
import sys
import re
import inspect
import shutil
import glob
import json
import tempfile
import time
from pathlib import Path
import yaml
from dataclasses import asdict
import torch
import lightning as L
from datetime import datetime
from litgpt import Config
from litgpt.model import GPT
from litgpt.log_kv_checkpoint import enable_logkv_checkpoint_replay
from litgpt.utils import get_log_kv_second_order_scale, load_checkpoint
from litgpt.log_kv_timing import (
    CACHE_STAGES, CACHE_PROFILE_STAGES, STEP_STAGES, logkv_begin_step, logkv_take_host_stats, logkv_timed,
)
import random
import numpy as np
from lightning.fabric.loggers import TensorBoardLogger
from litgpt.model import Block
import math
from lightning.fabric.strategies import DDPStrategy, FSDPStrategy
from datetime import timedelta
from litdata.streaming import (
    CombinedStreamingDataset,
    StreamingDataLoader,
    StreamingDataset,
    TokensLoader,
)

from data import litdata_chunks_dir, tokenizer_cache_key
from utils import *

torch.set_float32_matmul_precision("high")
torch.set_default_dtype(torch.bfloat16)


def _unique_save_dir(save_path: str) -> str:
    p = Path(os.path.expandvars(os.path.expanduser(save_path)))
    try:
        p = p.resolve()
    except OSError:
        p = Path(os.path.abspath(p))
    parent = p.parent
    base = p.name
    cand = p
    n = 2
    # Only bump when the candidate already holds a checkpoint, so a pre-existing
    # but checkpoint-less directory (TensorBoard logs, a failed run, a manually
    # created dir) is reused. This keeps the saved path equal to the YAML
    # `save_path` that the pipeline (majob.sh) later evaluates, instead of
    # silently diverging to `_v2` and leaving the eval pointed at an empty dir.
    while (cand / "lit_model.pth").exists():
        cand = parent / f"{base}_v{n}"
        n += 1
    return str(cand)


_STEP_CHECKPOINT_RE = re.compile(r"^step[_-](\d+)(?:_v\d+)?$")
_CHECKPOINT_META_FILENAME = "checkpoint_meta.yaml"


def _normal_path(path: str | os.PathLike) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(path))))
    try:
        return p.resolve()
    except OSError:
        return Path(os.path.abspath(p))


def _training_speed_metrics(fabric, *, elapsed_s: float, tokens: int, samples: int, dense=False, monitor=None) -> dict:
    """Sum actual work, use the slowest rank's step time and largest device peak."""
    counts = torch.tensor([tokens, samples], dtype=torch.int64, device=fabric.device)
    is_cuda = fabric.device.type == "cuda"
    values = [
        elapsed_s,
        torch.cuda.max_memory_allocated(fabric.device) if is_cuda else 0,
        torch.cuda.max_memory_reserved(fabric.device) if is_cuda else 0,
    ]
    if dense and is_cuda:
        free, _ = torch.cuda.mem_get_info(fabric.device)
        # Discount memory returned to the driver since this step's peak. Negate for the MAX reduction.
        headroom = free - (values[2] - torch.cuda.memory_reserved(fabric.device))
        values.extend([-headroom, monitor.run_high if monitor is not None else 0])
    spans = torch.tensor(values, dtype=torch.float64, device=fabric.device)
    if fabric.world_size > 1:
        counts = fabric.all_reduce(counts, reduce_op="sum")
        spans = fabric.all_reduce(spans, reduce_op="max")
    total_tokens, total_samples = counts.tolist()
    step_time, peak_allocated, peak_reserved, *extra = spans.tolist()
    metrics = {
        "train/step_time_s": step_time,
        "train/tokens": total_tokens,
        "train/samples": total_samples,
        "train/tokens_per_sec": total_tokens / step_time,
        "train/tokens_per_sec_per_device": total_tokens / step_time / fabric.world_size,
        "train/samples_per_sec": total_samples / step_time,
    }
    if is_cuda:
        metrics["train/peak_memory_allocated_bytes"] = int(peak_allocated)
        metrics["train/peak_memory_reserved_bytes"] = int(peak_reserved)
    if extra:
        metrics["train/min_estimated_cuda_headroom_bytes"] = int(-extra[0])
        if extra[1]:
            metrics["train/max_host_sampled_run_peak_bytes"] = int(extra[1])
    return metrics


def _probe_dense_flash(fabric, model, optimizer, config, monitor, forward_backward):
    """Measure both passes on one 8-way batch. Only the last backward feeds AdamW."""
    from litgpt.dense_checkpoint import enable_flash_reuse, flash_result_bytes

    cuda = fabric.device.type == "cuda"
    data_stats = logkv_take_host_stats()
    fabric.print("Dense smoke: warming up one forward/backward without an optimizer update.", flush=True)
    forward_backward()
    logkv_take_host_stats()
    results = {}
    counts = dict(saved=0, reused=0)
    cost = flash_result_bytes(config, 1, fabric.world_size)
    layers = 0
    for phase in ("baseline", "reuse"):
        optimizer.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize(fabric.device)
            torch.cuda.reset_peak_memory_stats(fabric.device)
        if monitor:
            monitor.sample(reset_window=True)
        logkv_begin_step(profile_cuda=cuda, device=fabric.device)
        fabric.barrier()
        started = time.perf_counter()
        loss = forward_backward()
        if cuda:
            torch.cuda.synchronize(fabric.device)
        elapsed = time.perf_counter() - started
        host = monitor.sample() if monitor else None
        stats = _training_speed_metrics(
            fabric, elapsed_s=elapsed, tokens=config.block_size // fabric.world_size,
            samples=int(fabric.global_rank == 0), dense=True,
        )
        # FULL_SHARD gradients are disjoint after backward. Reduce their norm without gathering them.
        squares = torch.zeros((), device=fabric.device, dtype=torch.float32)
        for p in model.parameters():
            if p.grad is not None:
                squares += torch.linalg.vector_norm(p.grad, dtype=torch.float32).square()
        norm = fabric.all_reduce(squares, reduce_op="sum").sqrt().item()
        if not math.isfinite(norm):
            raise FloatingPointError(f"Non-finite Dense smoke gradient norm in {phase}")
        report = results[phase] = dict(
            forward_backward_s=stats["train/step_time_s"], tokens_per_sec=stats["train/tokens_per_sec"],
            peak_allocated_bytes=stats.get("train/peak_memory_allocated_bytes"),
            peak_reserved_bytes=stats.get("train/peak_memory_reserved_bytes"),
            host_sampled_peak_bytes=host, loss=loss, grad_norm=norm,
        )
        if phase == "reuse":
            hits = torch.tensor([counts["saved"], counts["reused"]], device=fabric.device)
            valid = fabric.all_reduce((hits == config.n_layer).all().int(), reduce_op="min")
            if not valid.item():
                raise RuntimeError(f"Expected {config.n_layer} Flash saves and reuses on every rank, local {counts}")
            report.update(counts)
            if not math.isclose(results["baseline"]["loss"], loss, rel_tol=1e-5, abs_tol=1e-6):
                raise RuntimeError(f"Dense smoke loss changed with Flash reuse: {results}")
            results["speedup"] = results["baseline"]["forward_backward_s"] / report["forward_backward_s"]
        fabric.print(f"Dense smoke {phase}: {json.dumps(report)}", flush=True)
        if phase == "baseline":
            # The only AdamW update comes later, so reserve room for both BF16 moments here.
            moments = 2 * sum(p.numel() * p.element_size() for p in model.parameters())
            room = stats["train/min_estimated_cuda_headroom_bytes"] - moments if cuda else 2 * cost
            layers = enable_flash_reuse(model, Block, cost, room, probe=counts)
            enabled = torch.tensor(int(layers == config.n_layer), device=fabric.device)
            if not fabric.all_reduce(enabled, reduce_op="min").item():
                layers = 0
                results["skipped"] = "insufficient headroom" if room < 2 * cost else "incompatible checkpoint wrappers"
                fabric.print(f"WARNING: Dense smoke Flash reuse skipped ({results['skipped']}). Using baseline gradients.")
                break
            logkv_take_host_stats()
    if "speedup" in results:
        fabric.print(f"Dense smoke forward/backward speedup: {results['speedup']:.3f}x")
    return loss, layers, results, data_stats, elapsed


def _checkpoint_exists(path: Path) -> bool:
    # FSDP/DCP checkpoints may be directories named lit_model.pth; non-FSDP
    # checkpoints are regular files.
    try:
        if path.is_file():
            return path.stat().st_size > 0
        if path.is_dir():
            return any(path.iterdir())
    except OSError:
        return False
    return False


def _read_checkpoint_metadata(checkpoint_dir: Path) -> dict:
    metadata_path = checkpoint_dir / _CHECKPOINT_META_FILENAME
    if not metadata_path.is_file():
        return {}
    try:
        with open(metadata_path, encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _write_checkpoint_metadata(
    checkpoint_dir: Path | str,
    *,
    global_step: int,
    max_steps: int,
    data_epoch: int,
    num_epochs: int,
    finished: bool,
    kind: str,
    in_progress: bool = False,
    dense_ulysses: dict | None = None,
) -> None:
    checkpoint_dir = _normal_path(checkpoint_dir)
    completed_epochs = max(0, min(int(num_epochs), int(data_epoch) - 1))
    metadata = {
        "global_step": int(global_step),
        "max_steps": int(max_steps),
        "data_epoch": int(data_epoch),
        "completed_epochs": completed_epochs,
        "num_epochs": int(num_epochs),
        "finished": bool(finished),
        "kind": kind,
        "in_progress": bool(in_progress),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if dense_ulysses is not None:
        metadata["dense_ulysses"] = dense_ulysses
    with open(checkpoint_dir / _CHECKPOINT_META_FILENAME, "w", encoding="utf-8") as f:
        yaml.safe_dump(metadata, f, sort_keys=False)


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _replace_path(src: Path, dst: Path) -> None:
    if dst.is_dir():
        shutil.rmtree(dst)
    elif dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))


def _checkpoint_is_ready(checkpoint_path: Path) -> bool:
    if not _checkpoint_exists(checkpoint_path) or (checkpoint_path.parent / ".dense_checkpoint_in_progress").exists():
        return False
    metadata = _read_checkpoint_metadata(checkpoint_path.parent)
    return not bool(metadata.get("in_progress", False))


def _checkpoint_step(checkpoint_path: Path) -> int:
    metadata = _read_checkpoint_metadata(checkpoint_path.parent)
    step = metadata.get("global_step")
    if step is not None:
        try:
            return int(step)
        except (TypeError, ValueError):
            pass
    match = _STEP_CHECKPOINT_RE.fullmatch(checkpoint_path.parent.name)
    if match:
        return int(match.group(1))
    # Legacy direct checkpoints predate checkpoint_meta.yaml; treat them as
    # final so existing completed runs keep the old "do not retrain" behavior.
    return 10**18


def _checkpoint_sort_key(checkpoint_path: Path) -> tuple[int, float]:
    step = _checkpoint_step(checkpoint_path)
    try:
        mtime = checkpoint_path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return step, mtime


def _latest_training_checkpoint(save_path: str) -> Path | None:
    root = _normal_path(save_path)
    candidates: list[Path] = []
    final_checkpoint = root / "lit_model.pth"
    if _checkpoint_is_ready(final_checkpoint):
        candidates.append(final_checkpoint)
    if root.is_dir():
        for child in root.iterdir():
            if not child.is_dir() or _STEP_CHECKPOINT_RE.fullmatch(child.name) is None:
                continue
            checkpoint = child / "lit_model.pth"
            if _checkpoint_is_ready(checkpoint):
                candidates.append(checkpoint)
    if not candidates:
        return None
    return max(candidates, key=_checkpoint_sort_key)


def _copy_tokenizer_and_configs(src_dirs: list[str], dst: str) -> None:
    """Copy *.json / *.model (tokenizer + HF configs) into the save dir so it is
    self-contained for eval (eval.py builds its Tokenizer from the save dir).
    Later dirs take precedence on filename clashes, so pass the tokenizer_dir
    last — it may differ from the weights checkpoint_dir."""
    files: dict[str, str] = {}
    searched: list[str] = []
    for d in src_dirs:
        searched.append(str(d))
        for p in glob.glob(f"{d}/*.json") + glob.glob(f"{d}/*.model"):
            files[os.path.basename(p)] = p
    if "tokenizer.json" not in files and "tokenizer.model" not in files:
        raise FileNotFoundError(
            "No tokenizer.json / tokenizer.model found while saving checkpoint. "
            f"Searched: {searched}. Set tokenizer_dir in the YAML to the base model "
            "directory that contains the tokenizer files."
        )
    for p in files.values():
        target = Path(dst) / os.path.basename(p)
        if not target.exists() or not target.samefile(p):
            shutil.copy(p, target)


def _distributed_looks_multi_node() -> bool:
    try:
        ws = int(os.environ.get("WORLD_SIZE", "1"))
        lws = int(os.environ.get("LOCAL_WORLD_SIZE", str(ws)))
    except ValueError:
        return False
    return ws > lws


def _nvidia_smi_field(query: str) -> str | None:
    """Return a single `nvidia-smi --query-gpu` field for GPU 0, or None if the
    tool is missing / errors. Used only for diagnostics, so failures are silent."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    first = out.stdout.strip().splitlines()
    return first[0].strip() if first else None


def cuda_preflight() -> None:
    """Fail fast with a readable message when the CUDA runtime cannot initialize.

    ``torch._C._cuda_init`` is lazy: the first GPU touch (here, ``fabric.launch()``)
    is where a driver/runtime mismatch surfaces, as an opaque traceback. This
    prints a torch/CUDA/driver fingerprint up front and, if the device is
    unreachable, raises a RuntimeError that names the likely cause (NVIDIA driver
    too old for the CUDA version baked into the installed torch wheel) instead of
    letting the raw ``_cuda_init`` error propagate.
    """
    driver = _nvidia_smi_field("driver_version")
    print("[cuda-preflight] "
          f"torch={torch.__version__} "
          f"torch.version.cuda={torch.version.cuda} "
          f"driver={driver or 'n/a'} "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}",
          flush=True)

    # Try to actually reach the device. torch.cuda.is_available() swallows the
    # underlying error, so provoke it directly to capture the real message.
    err: BaseException | None = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() returned False")
        if "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.zeros(1, device="cuda")  # forces torch._C._cuda_init
    except BaseException as e:  # noqa: BLE001 - want the raw reason for the report
        err = e

    if err is None:
        print(f"[cuda-preflight] OK: {torch.cuda.device_count()} device(s) visible, "
              f"compiled for CUDA {torch.version.cuda}", flush=True)
        return

    if torch.version.cuda is None:
        hint = ("This torch build is CPU-only (torch.version.cuda is None). Install a "
                "CUDA build of torch that matches the node's driver.")
    else:
        hint = (
            f"torch was built for CUDA {torch.version.cuda}; the NVIDIA driver "
            f"({driver or 'unknown'}) must support at least that CUDA version. "
            "Run `nvidia-smi` and compare its top-right 'CUDA Version' with "
            f"torch.version.cuda={torch.version.cuda}. If the driver's max is lower, "
            "either install a torch wheel built for an older CUDA (e.g. a +cu118 "
            "build) or upgrade the node's driver. Also verify CUDA_VISIBLE_DEVICES "
            "points at a real GPU and that this node actually has one."
        )
    raise RuntimeError(
        f"CUDA is not usable on this node: {type(err).__name__}: {err}\n"
        f"[cuda-preflight] {hint}"
    ) from err


def get_lr(current_step, total_steps, warmup_steps, max_lr, min_lr):
    """Cosine LR schedule with linear warmup."""
    if current_step < warmup_steps:
        return max_lr * (current_step + 1) / max(warmup_steps, 1)
    if current_step > total_steps:
        return min_lr
    decay_ratio = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def _with_synthetic_facts(train_data, kit, prob, seed, facts, questions):
    """Insert synthetic facts and questions into some rows of a training batch (same shape)."""
    from litgpt.synthetic_retrieval import insert_facts

    rng = np.random.default_rng(seed)
    pick = rng.random(train_data.size(0)) < prob
    if not pick.any():
        return train_data
    rows = train_data.cpu().numpy().copy()
    low, high = (int(x) for x in facts.split(","))
    q_low, q_high = (int(x) for x in questions.split(","))
    for b in np.flatnonzero(pick):
        rows[b], _ = insert_facts(rows[b], rng, kit, facts=(low, high), questions=(q_low, q_high))
    return torch.as_tensor(rows, dtype=train_data.dtype, device=train_data.device)


class IndexedBlocks(StreamingDataset):
    """Keep LitData's physical block identity across shuffling and worker assignment."""
    def __getitem__(self, index):
        block = super().__getitem__(index)
        return (index if isinstance(index, int) else index.index), block

    def select_cpt_blocks(self, size: int, requested: int) -> np.ndarray:
        from litdata.utilities.env import _WorkerEnv

        # The reader counts global blocks. StreamingDataset.__len__ counts this rank's share.
        total = len(self._create_cache(worker_env=_WorkerEnv.detect()))
        if not requested <= size <= total:
            raise ValueError(f"Ulysses needs {requested} samples, selection has {size}, dataset has {total}")
        return np.random.default_rng(self.seed).choice(total, size=size, replace=False)


def indexed_insertion(rows, indices, kit, prob, seed, facts, questions):
    if kit is None:
        return rows
    return torch.cat([_with_synthetic_facts(row[None], kit, prob, [seed, int(index)], facts, questions)
                      for index, row in zip(indices, rows)])


def _next_dense_batch(loader_iter, ulysses, device, batch_size, context_length):
    """Share one CPU-prepared LitData block per sequence group, including its final target."""
    rows = torch.empty((batch_size, context_length + 1), dtype=torch.int32, device=device)
    status = torch.zeros((), dtype=torch.int32, device=device)
    error = None
    if ulysses.rank == 0:
        try:
            tokens = next(loader_iter)
            if tokens.shape != rows.shape:
                raise ValueError(f"Expected Dense Ulysses batch {tuple(rows.shape)}, got {tuple(tokens.shape)}")
            if tokens.dtype != torch.int32 and not torch.equal(tokens, tokens.int()):
                raise ValueError("Dense Ulysses token IDs must fit in int32")
            rows.copy_(tokens, non_blocking=True)
        except Exception as exc:
            error = exc
            status.fill_(1 if isinstance(exc, StopIteration) else 2)

    # A failed reader must stop *all* groups before any rank enters FSDP forward.
    torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    result = status.item()
    if result == 1:
        raise StopIteration
    if result:
        raise RuntimeError("Dense Ulysses data preparation failed on a group leader") from error

    ulysses.broadcast(rows)
    denominator = (rows[:, 1:] != -100).sum().clamp_min(1) / ulysses.size
    width = context_length // ulysses.size
    start = ulysses.rank * width
    local = rows[:, start:start + width + 1].long()
    return local[:, :-1].contiguous(), local[:, 1:].contiguous(), denominator


def surprisal_settings(cfg):
    import hashlib
    selected = {k: v for k, v in cfg.items() if k.startswith("log_kv_")
                and k not in ("log_kv_surprisal_precomputed", "log_kv_profile_steps")}
    for key in ("ckpt_dir", "arch_name", "context_length", "rope_adjustments", "synthetic_retrieval_prob",
                "synthetic_facts", "synthetic_questions", "synthetic_kinds", "data_shuffle_seed"):
        if key in cfg:
            selected[key] = cfg[key]
    key = "log_kv_group_budgets_path"
    if selected.get(key):
        selected[key] = hashlib.sha256(Path(selected[key]).read_bytes()).hexdigest()
    return selected


def block_hash(tokens):
    import hashlib
    return hashlib.sha256(np.asarray(tokens, dtype="<i8").tobytes()).hexdigest()


def build_train_dataset(
    *,
    context_length: int,
    seed: int,
    tok_dir: str,
    data_dir: str,
    dataset_dir: str,
    data_mix_yaml: str | None,
    indexed: bool = False,
) -> StreamingDataset | CombinedStreamingDataset:
    """Single-source or multi-source (YAML-weighted) streaming dataset."""
    block = context_length + 1

    if indexed and data_mix_yaml:
        raise ValueError("precomputed surprisal requires a single indexed block dataset")
    dataset_cls = IndexedBlocks if indexed else StreamingDataset

    def _stream(path: str) -> StreamingDataset:
        return dataset_cls(
            input_dir=path,
            item_loader=TokensLoader(block_size=block),
            shuffle=True,
            seed=seed,
        )

    if not data_mix_yaml:
        chunks = litdata_chunks_dir(tok_dir, data_dir, dataset_dir, context_length)
        if not os.path.isdir(chunks) or not any(os.scandir(chunks)):
            raise FileNotFoundError(
                f"LitData cache not found: {chunks}\nRun: python data.py ... --context_length {context_length}"
            )
        return _stream(chunks)

    yml = os.path.normpath(os.path.expanduser(data_mix_yaml))
    with open(yml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Data mix YAML must be a dict: {yml}")
    try:
        raw_paths, raw_w = cfg["paths"], cfg["weights"]
    except KeyError as e:
        raise ValueError(f"Data mix YAML must contain paths and weights: {yml}") from e
    if len(raw_paths) != len(raw_w):
        raise ValueError("paths and weights must have same length")
    base = cfg.get("base_dir")
    base = os.path.abspath(os.path.expanduser(str(base))) if base else ""

    def _resolve_yaml_path(p: str) -> str:
        p_exp = os.path.expanduser(str(p).strip())
        full = os.path.join(base, p_exp) if base else p_exp
        full = os.path.abspath(os.path.normpath(full))
        if not os.path.isdir(full):
            raise FileNotFoundError(f"paths entry is not a directory: {full!r}")
        key = tokenizer_cache_key(tok_dir)
        exact = os.path.join(full, f"litdata_{key}_ctx{context_length}")
        if os.path.isdir(exact) and any(os.scandir(exact)):
            return os.path.abspath(exact)
        raise FileNotFoundError(
            f"Not found: {exact!r} (run data.py with matching tokenizer and context_length first)"
        )

    dirs: list[str] = []
    for p in raw_paths:
        full = _resolve_yaml_path(str(p))
        if not os.path.isdir(full) or not any(os.scandir(full)):
            raise FileNotFoundError(f"Invalid LitData dir: {full}")
        dirs.append(full)

    s = float(sum(raw_w))
    if s <= 0:
        raise ValueError("weights sum must be positive")
    weights = tuple(float(w) / s for w in raw_w)
    iterate = bool(cfg.get("iterate_over_all", False))

    if len(dirs) == 1:
        return _stream(dirs[0])
    return CombinedStreamingDataset(
        datasets=[_stream(d) for d in dirs],
        seed=seed,
        weights=weights,
        iterate_over_all=iterate,
    )


def _load_yaml_config(yaml_path: str, model_dir: str) -> dict:
    """Load a YAML config file that may refer to another YAML via 'config:' key.

    Supports nesting: if the YAML has a 'config:' key pointing to another YAML,
    the base config is loaded and overridden with the current YAML's values.
    The 'config:' path is relative to the current YAML file.
    """
    yaml_path = os.path.normpath(os.path.expanduser(yaml_path))
    if not os.path.isfile(yaml_path):
        # A silent {} here used to mean every setting fell back to its
        # hardcoded default (0.6B arch, relative checkpoints/ path, ...)
        # with no warning that the config never loaded at all.
        raise FileNotFoundError(
            f"config file not found: {yaml_path!r} (resolved from cwd {os.getcwd()!r}); "
            "check the --config path and the working directory it's run from."
        )

    with open(yaml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        return {}

    if "config" in cfg:
        base_name = cfg.pop("config")
        # Resolve relative to the current YAML file's directory
        base_dir = os.path.dirname(yaml_path)
        base_path = os.path.join(base_dir, base_name)
        base_cfg = _load_yaml_config(base_path, model_dir)
        merged = {**base_cfg, **cfg}
        return merged

    return cfg


# PyYAML implements YAML 1.1: scientific notation WITHOUT a decimal point
# ("2e-5", "5e-6") does not match its float resolver and loads as *str*.
# Configs in exp/ use exactly that style, so numeric params (learning_rate,
# min_lr, ...) would arrive as strings and crash AdamW / the LR schedule.
_SCI_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d*)?[eE][-+]?\d+")


def _coerce_yaml_sci_floats(cfg: dict) -> dict:
    """Convert top-level str values that are scientific-notation numbers to float."""
    return {
        k: float(v) if isinstance(v, str) and _SCI_FLOAT_RE.fullmatch(v) else v
        for k, v in cfg.items()
    }


def dense_ulysses_recipe(settings, tok_dir, block_ids):
    """Identify a dense run from the effective training arguments or its inherited YAML."""
    import hashlib

    defaults = inspect.signature(main).parameters

    def arg(key):
        value = settings.get(key)
        return defaults[key].default if value is None else value

    chunks = Path(litdata_chunks_dir(tok_dir, arg("data_dir"), arg("dataset_dir"), arg("context_length")))
    keys = ("context_length", "rope_adjustments", "data_shuffle_seed", "synthetic_retrieval_prob",
            "synthetic_facts", "synthetic_questions", "synthetic_kinds", "global_batch_size", "max_steps",
            "warmup_steps", "learning_rate", "min_lr", "weight_decay")
    return {
        **{key: arg(key) for key in keys},
        "base": str(arg("resume_dir") or arg("ckpt_dir") or f"checkpoints/{arg('arch_name')}"),
        "litdata": str(chunks), "index_sha256": hashlib.sha256((chunks / "index.json").read_bytes()).hexdigest(),
        "selection_size": len(block_ids), "block_ids_sha256": block_hash(block_ids),
    }


@auto_expand_env_vars
def main(
    # ── Model ──
    arch_name: str = "Qwen/Qwen3-0.6B-Base",
    context_length: int = 4096,
    ckpt_dir: str | None = None,
    resume_dir: str | None = None,
    auto_resume: bool = False,
    # ── Training ──
    global_batch_size: int = 32,
    micro_batch_size: int = 4,
    num_epochs: int = 10,
    max_steps: int = 10,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.1,
    num_devices: int = 1,
    warmup_steps: int = 5,
    min_lr: float = 2e-6,
    entropy_chunk_size: int = 0,
    ulysses_size: int = 1,
    ulysses_selection_size: int | None = None,
    # ── Data ──
    dataset_name: str = "debug",
    dataset_dir: str = "data",
    data_dir: str = "data",
    tokenizer_dir: str | None = None,
    log_kv_gamma_surprisal: str | None = None,
    log_kv_surprisal_precomputed: str | None = None,
    rope_adjustments: dict | None = None,
    data_shuffle_seed: int = 42,
    data_mix_yaml: str | None = None,
    num_workers: int = 16,
    # ── IO ──
    save_ckpt: bool = False,
    save_path: str = "./ckpt/cpt",
    save_interval: int = 500,
    merged_state_staging_dir: str | None = None,
    enable_tensorboard: bool = True,
    tensorboard_root: str = "./tb",
    # ── Experiment ──
    expid: str = "debug",
    # ── Attention mode ──
    # Dense CPT uses ordinary causal attention, without a training KV cache.
    # The default LogKV route simulates compressed-KV streaming attention.
    log_kv_dense_mode: bool = False,
    log_kv_B: int = 512,
    log_kv_recent_size: int = 1024,
    # Training replay block size. 2 = strict 2-token streaming semantics but
    # extremely slow at 32K; 64/128/256 keep memory bounded and greatly reduce
    # tiny matmul/autograd replay launches.
    log_kv_train_block: int = 128,
    # Eval-time prefill block size, forwarded to eval.py by run_eval (inference
    # only, does not affect training). 2 = strict 2-token streaming semantics;
    # larger = faster prefill with a bounded, block-size-limited deviation.
    log_kv_prefill_block: int = 256,
    # Coupled gate for score-side Sigma and value-side Gamma corrections. The
    # CPT path warms this from 0 to the target value to avoid an immediate
    # attention-distribution jump at step 0. Set
    # log_kv_second_order_warmup_steps=0 to start at the target value.
    log_kv_second_order_scale: float = 1.0,
    log_kv_second_order_warmup_steps: int = 10,
    # Importance-weighted level pooling (training AND eval; a deterministic
    # function of k, no new learnable params, so both paths stay consistent
    # automatically). Independent of the token-count weight driving the
    # log(w) mass bias. See LogStructuredKVCache.
    log_kv_importance_pooling: bool = False,
    # Only consulted when log_kv_importance_pooling=True. Blends the
    # importance share toward the uniform/count share (1.0 = pure
    # importance, 0.0 = uniform). See LogStructuredKVCache.
    log_kv_importance_pooling_lambda: float = 1.0,
    # Only consulted when log_kv_importance_pooling=True, orthogonal to
    # lambda: exponent reshaping the raw importance heuristic before
    # normalization (1.0 = unchanged, < 1.0 dampens outlier tokens).
    # See LogStructuredKVCache.
    log_kv_importance_pooling_temperature: float = 1.0,
    log_kv_semantic_clusters: bool = False,
    log_kv_cluster_k_max: int = 1,
    log_kv_cluster_lambda_rel: float = 1.0,
    log_kv_seg_eta: float = 1.0,
    log_kv_seg_g0: float = 2048.0,
    log_kv_seg_gap_max: float | None = None,
    log_kv_seg_block_level: int = 0,
    log_kv_seg_forget: float = 0.5,
    log_kv_semantic_s_h_path: str | None = None,
    log_kv_semantic_flush_granularity: int = 2,
    log_kv_semantic_cluster_chunk_size: int = 0,
    log_kv_semantic_capacity_beta: float = 0.0,
    log_kv_semantic_capacity_hard_cap_mult: float = 0.0,
    # Opt in to the pre-batching router: one Ward merge per orphan and a
    # per-cluster ladder walk. Kept for A/B against the fast path only.
    log_kv_semantic_legacy_route: bool = False,
    log_kv_semantic_unified_route: bool = False,
    log_kv_semantic_seed_stop: bool = False,
    log_kv_semantic_merge_passes: int = 1,
    log_kv_semantic_anchor_mode: str = "multi",
    log_kv_semantic_pack_backend: str = "auto",
    log_kv_semantic_centroid_backend: str = "sequential",
    log_kv_semantic_replay_updates: bool = False,
    # Alpha exact spans + Beta scoring/merging are on by default for semantic
    # clusters; set log_kv_alpha_exact_tokens: 0 (or the beta flags false) to disable.
    log_kv_alpha_exact_tokens: int = 256,
    log_kv_alpha_span_max_tokens: int = 64,
    log_kv_beta_novelty: bool = True,
    log_kv_beta_adaptive_merge: bool = True,
    # Gamma (on by default): delayed Alpha evictions re-sort only ladder level 0 instead
    # of re-merging the whole cluster, and a saturated top level merges its lightest
    # adjacent pair instead of folding into slot 0. level_slack 2 keeps the classic
    # spare levels; fewer spends the same bytes on a wider B' (more live entries).
    log_kv_gamma_level0_reinsert: bool = True,
    log_kv_gamma_top_merge: str = "lightest",
    log_kv_gamma_level_slack: int = 2,
    log_kv_budget_mode: str = "classic",
    log_kv_B_prime: int = 0,
    log_kv_storage_bits: int = 0,
    log_kv_sink_tokens: int = 0,
    log_kv_shared_tier: bool = False,
    log_kv_copy_pool_tokens: int = 0,
    log_kv_copy_pool_policy: str = "per_token",
    log_kv_copy_pool_seed: int = 0,
    log_kv_private_cap: int = 64,
    log_kv_group_budgets_path: str | None = None,
    # Gamma cues (on by default): exact-pool selection also values spans that repeat
    # rare tokens of the stream's opening region (up to this many tokens, cut at its
    # last line end); 0 keeps the K/V-only span scores.
    log_kv_gamma_cue_tokens: int = 64,
    # Gamma literals (off by default): exact-pool selection also values spans holding the
    # first occurrence of a random-looking literal (digit strings, codes).
    log_kv_gamma_literals: bool = False,
    # Gamma cue guard (off by default): cues need an opening region that ends at a line end,
    # and a cue counted more than 16 times gives no evidence. Only with cues on.
    log_kv_gamma_cue_guard: bool = False,
    # Gamma query-aware cue (off by default): only evaluation prompts carry a question;
    # training accepts the switch so that majob.sh can pass one argument list to both.
    log_kv_gamma_query_cue: bool = False,
    # niahLogKV: frozen learned retention heads (train_retention.py output) score Alpha's exact
    # spans during CPT; None = off. They are not trained here and are not in the LM checkpoint.
    log_kv_retention_heads: str | None = None,
    # niahLogKV synthetic retrieval data: each training block gets facts and questions with
    # this probability (litgpt.synthetic_retrieval); 0 = off.
    synthetic_retrieval_prob: float = 0.0,
    synthetic_facts: str = "2,8",
    synthetic_questions: str = "1,3",
    synthetic_kinds: str | None = None,
    smoke_memory_log: bool = False,
    dense_flash_probe: bool = False,
    log_kv_profile_steps: list[int] | None = None,
    activation_checkpointing: bool = True,
    checkpoint_input_offload: bool = False,
    checkpoint_input_gpu_layers: int = 0,
    checkpoint_route_offload: bool | None = None,
    checkpoint_route_gpu_layers: int = 0,
    checkpoint_reuse_attention_output: bool = False,
    train_mlp_chunk_size: int = 0,
    # Reshard parameters/gradients promptly and avoid AdamW's tensor-list workspace.
    fsdp_low_memory: bool = False,
    # ── Eval ──
    run_eval: str = "",  # "before" | "after" | "both"
    eval_benchmark: str = "debug",
    # ── YAML config ──
    config: str | None = None,
):
    # ── Load YAML config if provided ──
    # NOTE: `locals()[k] = v` does NOT write back to a function's real locals in
    # CPython (locals() returns a snapshot), so YAML overrides must be applied by
    # explicit re-binding below. A YAML value overrides the CLI/default value
    # unless it is null (None), matching the previous `if v is not None` intent.
    _yaml: dict = {}
    if config is not None:
        # expand_env_vars：bash 风格 ${VAR} / ${VAR-default} 展开（含继承合并后的
        # 全部值）。必须与 majob.sh 的 bash 展开、eval.py 的装载一致，否则
        # save_path 会被写成字面 ${...} 目录、eval 却去展开后的路径找权重。
        _yaml = _coerce_yaml_sci_floats(
            expand_env_vars(_load_yaml_config(os.path.join(os.getcwd(), config), "") or {})
        )
        _banned = sorted(_k for _k in _yaml if _k.startswith("eval_log_kv_"))
        if _banned:
            raise ValueError(
                "eval_log_kv_* YAML keys are no longer supported; train and eval share the same LogKV config. "
                f"Remove: {', '.join(_banned)}"
            )
        _valid = set(inspect.signature(main).parameters) | {
            "config", "eval_lengths", "eval_suites", "expected_world_size", "post_train_eval_config",
        }
        for _k in _yaml:
            if _k not in _valid:
                print(f"[demo] WARNING: unknown YAML key ignored: {_k}")

    def _o(name, current):
        v = _yaml.get(name)
        return v if v is not None else current

    arch_name = _o("arch_name", arch_name)
    context_length = _o("context_length", context_length)
    ckpt_dir = _o("ckpt_dir", ckpt_dir)
    resume_dir = _o("resume_dir", resume_dir)
    auto_resume = _o("auto_resume", auto_resume)
    global_batch_size = _o("global_batch_size", global_batch_size)
    micro_batch_size = _o("micro_batch_size", micro_batch_size)
    num_epochs = _o("num_epochs", num_epochs)
    max_steps = _o("max_steps", max_steps)
    learning_rate = _o("learning_rate", learning_rate)
    weight_decay = _o("weight_decay", weight_decay)
    num_devices = _o("num_devices", num_devices)
    warmup_steps = _o("warmup_steps", warmup_steps)
    min_lr = _o("min_lr", min_lr)
    entropy_chunk_size = _o("entropy_chunk_size", entropy_chunk_size)
    dataset_name = _o("dataset_name", dataset_name)
    dataset_dir = _o("dataset_dir", dataset_dir)
    data_dir = _o("data_dir", data_dir)
    tokenizer_dir = _o("tokenizer_dir", tokenizer_dir)
    data_shuffle_seed = _o("data_shuffle_seed", data_shuffle_seed)
    log_kv_gamma_surprisal = _o("log_kv_gamma_surprisal", log_kv_gamma_surprisal)
    log_kv_surprisal_precomputed = _o("log_kv_surprisal_precomputed", log_kv_surprisal_precomputed)
    if bool(log_kv_gamma_surprisal) != bool(log_kv_surprisal_precomputed):
        raise ValueError("training surprisal needs both a score mode and precomputed bits")
    data_mix_yaml = _o("data_mix_yaml", data_mix_yaml)
    num_workers = _o("num_workers", num_workers)
    save_ckpt = _o("save_ckpt", save_ckpt)
    save_path = _o("save_path", save_path)
    save_interval = _o("save_interval", save_interval)
    merged_state_staging_dir = _o("merged_state_staging_dir", merged_state_staging_dir)
    enable_tensorboard = _o("enable_tensorboard", enable_tensorboard)
    tensorboard_root = _o("tensorboard_root", tensorboard_root)
    expid = _o("expid", expid)
    log_kv_dense_mode = bool(_o("log_kv_dense_mode", log_kv_dense_mode))
    log_kv_B = _o("log_kv_B", log_kv_B)
    log_kv_recent_size = _o("log_kv_recent_size", log_kv_recent_size)
    log_kv_train_block = _o("log_kv_train_block", log_kv_train_block)
    log_kv_prefill_block = _o("log_kv_prefill_block", log_kv_prefill_block)
    log_kv_second_order_scale = _o("log_kv_second_order_scale", log_kv_second_order_scale)
    log_kv_second_order_warmup_steps = _o(
        "log_kv_second_order_warmup_steps", log_kv_second_order_warmup_steps
    )
    log_kv_importance_pooling = bool(_o("log_kv_importance_pooling", log_kv_importance_pooling))
    log_kv_importance_pooling_lambda = float(
        _o("log_kv_importance_pooling_lambda", log_kv_importance_pooling_lambda)
    )
    log_kv_importance_pooling_temperature = float(
        _o("log_kv_importance_pooling_temperature", log_kv_importance_pooling_temperature)
    )
    log_kv_semantic_clusters = bool(_o("log_kv_semantic_clusters", log_kv_semantic_clusters))
    log_kv_semantic_anchor_mode = _o("log_kv_semantic_anchor_mode", log_kv_semantic_anchor_mode)
    log_kv_semantic_pack_backend = _o("log_kv_semantic_pack_backend", log_kv_semantic_pack_backend)
    log_kv_semantic_centroid_backend = _o("log_kv_semantic_centroid_backend", log_kv_semantic_centroid_backend)
    log_kv_semantic_replay_updates = bool(_o("log_kv_semantic_replay_updates", log_kv_semantic_replay_updates))
    log_kv_alpha_exact_tokens = int(_o("log_kv_alpha_exact_tokens", log_kv_alpha_exact_tokens))
    log_kv_alpha_span_max_tokens = int(_o("log_kv_alpha_span_max_tokens", log_kv_alpha_span_max_tokens))
    log_kv_beta_novelty = bool(_o("log_kv_beta_novelty", log_kv_beta_novelty))
    log_kv_beta_adaptive_merge = bool(_o("log_kv_beta_adaptive_merge", log_kv_beta_adaptive_merge))
    log_kv_gamma_level0_reinsert = bool(_o("log_kv_gamma_level0_reinsert", log_kv_gamma_level0_reinsert))
    log_kv_gamma_top_merge = str(_o("log_kv_gamma_top_merge", log_kv_gamma_top_merge))
    log_kv_gamma_level_slack = int(_o("log_kv_gamma_level_slack", log_kv_gamma_level_slack))
    log_kv_budget_mode = str(_o("log_kv_budget_mode", log_kv_budget_mode))
    log_kv_B_prime = int(_o("log_kv_B_prime", log_kv_B_prime))
    log_kv_storage_bits = int(_o("log_kv_storage_bits", log_kv_storage_bits))
    log_kv_sink_tokens = int(_o("log_kv_sink_tokens", log_kv_sink_tokens))
    log_kv_shared_tier = bool(_o("log_kv_shared_tier", log_kv_shared_tier))
    log_kv_copy_pool_tokens = int(_o("log_kv_copy_pool_tokens", log_kv_copy_pool_tokens))
    log_kv_copy_pool_policy = str(_o("log_kv_copy_pool_policy", log_kv_copy_pool_policy))
    log_kv_copy_pool_seed = int(_o("log_kv_copy_pool_seed", log_kv_copy_pool_seed))
    if log_kv_copy_pool_tokens and log_kv_dense_mode:
        raise ValueError("copy pool training requires LogKV")
    log_kv_private_cap = int(_o("log_kv_private_cap", log_kv_private_cap))
    log_kv_group_budgets_path = _o("log_kv_group_budgets_path", log_kv_group_budgets_path)
    log_kv_gamma_cue_tokens = int(_o("log_kv_gamma_cue_tokens", log_kv_gamma_cue_tokens))
    log_kv_gamma_literals = bool(_o("log_kv_gamma_literals", log_kv_gamma_literals))
    log_kv_gamma_cue_guard = bool(_o("log_kv_gamma_cue_guard", log_kv_gamma_cue_guard))
    log_kv_gamma_query_cue = bool(_o("log_kv_gamma_query_cue", log_kv_gamma_query_cue))
    log_kv_retention_heads = _o("log_kv_retention_heads", log_kv_retention_heads) or None
    synthetic_retrieval_prob = float(_o("synthetic_retrieval_prob", synthetic_retrieval_prob))
    synthetic_facts = str(_o("synthetic_facts", synthetic_facts))
    synthetic_questions = str(_o("synthetic_questions", synthetic_questions))
    synthetic_kinds = _o("synthetic_kinds", synthetic_kinds) or None
    if not 0.0 <= synthetic_retrieval_prob <= 1.0:
        raise ValueError("synthetic_retrieval_prob must be in [0, 1]")
    if not log_kv_semantic_clusters:
        log_kv_alpha_exact_tokens = 0  # exact spans live on semantic clusters only
    if not log_kv_alpha_exact_tokens:
        log_kv_beta_novelty = False
        # Preserve legacy pool-free behavior while allowing the V2 shared ladder.
        if not log_kv_shared_tier:
            log_kv_beta_adaptive_merge = False
        log_kv_gamma_cue_tokens = 0
        log_kv_gamma_literals = False
        log_kv_gamma_query_cue = False
        log_kv_retention_heads = None
    if not (log_kv_gamma_cue_tokens or log_kv_gamma_query_cue):
        log_kv_gamma_cue_guard = False  # the guard only acts on cues
    log_kv_profile_steps = _o("log_kv_profile_steps", log_kv_profile_steps)
    if log_kv_profile_steps is not None and (
        not isinstance(log_kv_profile_steps, (list, tuple))
        or any(type(step) is not int or step < 1 for step in log_kv_profile_steps)
    ):
        raise ValueError("log_kv_profile_steps must contain positive, one-based optimizer step numbers")
    profile_steps = set(log_kv_profile_steps or [])
    log_kv_cluster_k_max = int(_o("log_kv_cluster_k_max", log_kv_cluster_k_max))
    log_kv_cluster_lambda_rel = float(_o("log_kv_cluster_lambda_rel", log_kv_cluster_lambda_rel))
    log_kv_seg_eta = float(_o("log_kv_seg_eta", log_kv_seg_eta))
    log_kv_seg_g0 = float(_o("log_kv_seg_g0", log_kv_seg_g0))
    log_kv_seg_gap_max = _o("log_kv_seg_gap_max", log_kv_seg_gap_max)
    log_kv_seg_gap_max = None if log_kv_seg_gap_max is None else float(log_kv_seg_gap_max)
    log_kv_seg_block_level = int(_o("log_kv_seg_block_level", log_kv_seg_block_level))
    log_kv_seg_forget = float(_o("log_kv_seg_forget", log_kv_seg_forget))
    log_kv_semantic_s_h_path = _o("log_kv_semantic_s_h_path", log_kv_semantic_s_h_path)
    log_kv_semantic_flush_granularity = int(
        _o("log_kv_semantic_flush_granularity", log_kv_semantic_flush_granularity)
    )
    log_kv_semantic_cluster_chunk_size = int(
        _o("log_kv_semantic_cluster_chunk_size", log_kv_semantic_cluster_chunk_size)
    )
    log_kv_semantic_capacity_beta = float(
        _o("log_kv_semantic_capacity_beta", log_kv_semantic_capacity_beta)
    )
    log_kv_semantic_capacity_hard_cap_mult = float(
        _o("log_kv_semantic_capacity_hard_cap_mult", log_kv_semantic_capacity_hard_cap_mult)
    )
    log_kv_semantic_legacy_route = bool(
        _o("log_kv_semantic_legacy_route", log_kv_semantic_legacy_route)
    )
    log_kv_semantic_unified_route = bool(
        _o("log_kv_semantic_unified_route", log_kv_semantic_unified_route)
    )
    log_kv_semantic_seed_stop = bool(
        _o("log_kv_semantic_seed_stop", log_kv_semantic_seed_stop)
    )
    log_kv_semantic_merge_passes = int(_o("log_kv_semantic_merge_passes", log_kv_semantic_merge_passes))
    checkpoint_input_offload = bool(_o("checkpoint_input_offload", checkpoint_input_offload))
    checkpoint_input_gpu_layers = _o("checkpoint_input_gpu_layers", checkpoint_input_gpu_layers)
    checkpoint_route_offload = _o("checkpoint_route_offload", checkpoint_route_offload)
    checkpoint_route_gpu_layers = _o("checkpoint_route_gpu_layers", checkpoint_route_gpu_layers)
    checkpoint_reuse_attention_output = bool(_o("checkpoint_reuse_attention_output", checkpoint_reuse_attention_output))
    activation_checkpointing = bool(_o("activation_checkpointing", activation_checkpointing))
    fsdp_low_memory = bool(_o("fsdp_low_memory", fsdp_low_memory))
    run_eval = _o("run_eval", run_eval)
    eval_benchmark = _o("eval_benchmark", eval_benchmark)

    log_kv_second_order_scale = float(log_kv_second_order_scale)
    log_kv_second_order_warmup_steps = int(log_kv_second_order_warmup_steps)
    # Validate early, before launching a long distributed job.
    get_log_kv_second_order_scale(
        0, log_kv_second_order_warmup_steps, log_kv_second_order_scale
    )

    # Fail fast: run_eval="after"/"both" evaluates save_path, which is only
    # written when save_ckpt is true. Catch the contradiction here instead of
    # training for hours and then dying in eval on a missing tokenizer/weights.
    if run_eval in ("after", "both") and not save_ckpt:
        raise ValueError(
            f"run_eval={run_eval!r} evaluates the saved checkpoint, but save_ckpt is false — "
            "nothing would be written to save_path. Set save_ckpt: true in the YAML "
            "(or set run_eval: '' to skip the post-training eval)."
        )

    # 1. Set seeds
    set_random_seeds(42)
    print(f"Training Python: {sys.executable}")
    loggers = []
    if enable_tensorboard:
        try:
            loggers.append(TensorBoardLogger(root_dir=tensorboard_root, name=f"{expid}_{arch_name.replace('/', '-')}"))
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"TensorBoard logger initialization failed in {sys.executable}. "
                f"Install the backend with: {sys.executable} -m pip install 'tensorboard>=2.14', "
                "or explicitly set enable_tensorboard: false."
            ) from exc

    # 2. Fabric setup
    config_obj = Config.from_name(arch_name)
    config_obj.train_mlp_chunk_size = int(_o("train_mlp_chunk_size", train_mlp_chunk_size))
    config_obj.block_size = context_length
    rope_adjustments = _o("rope_adjustments", rope_adjustments)
    if rope_adjustments is not None:
        config_obj.rope_adjustments = rope_adjustments
    use_fsdp = context_length > 4096
    checkpoint_replay_enabled = (not log_kv_dense_mode and use_fsdp and activation_checkpointing
                                 and log_kv_semantic_clusters and log_kv_cluster_k_max > 1)
    if checkpoint_reuse_attention_output and not checkpoint_replay_enabled:
        raise ValueError("checkpoint_reuse_attention_output requires FSDP activation checkpointing with semantic LogKV and K > 1")
    print("Use FSDP:", use_fsdp)
    if not use_fsdp:
        strategy = DDPStrategy(timeout=timedelta(days=3650))
    else:
        strategy = FSDPStrategy(
            sharding_strategy="FULL_SHARD" if fsdp_low_memory else "SHARD_GRAD_OP",
            state_dict_type="full",
            auto_wrap_policy={Block},
            # Bound saved Q/K/V, norm and projection activations across layers
            # for both dense and streaming attention.
            activation_checkpointing_policy={Block} if activation_checkpointing else None,
            timeout=timedelta(days=3650),
        )
    # Surface a driver/runtime mismatch here, as a readable error, before the
    # opaque torch._C._cuda_init traceback inside fabric.launch().
    cuda_preflight()
    fabric = L.Fabric(
        accelerator="cuda",
        # torchrun has already chosen the per-node process count; YAML cannot resize it.
        devices=int(os.environ.get("LOCAL_WORLD_SIZE", num_devices)),
        num_nodes=int(os.environ.get("GROUP_WORLD_SIZE", 1)),
        strategy=strategy,
        precision="bf16-true",
        loggers=loggers,
    )
    fabric.launch()
    ulysses_size = int(_o("ulysses_size", ulysses_size))
    ulysses_selection_size = _o("ulysses_selection_size", ulysses_selection_size)
    if ulysses_size < 1:
        raise ValueError("ulysses_size must be positive")
    ulysses = None
    if ulysses_size != 1:
        from litgpt.ulysses import Ulysses

        if ((not log_kv_dense_mode and not log_kv_shared_tier) or log_kv_alpha_exact_tokens
                or log_kv_surprisal_precomputed or data_mix_yaml or context_length % ulysses_size):
            raise ValueError("Ulysses requires divisible shards, a single dataset, no Alpha spans or precomputed "
                             "surprisal, and either dense attention or shared-tier LogKV")
        ulysses = Ulysses(ulysses_size, config_obj.n_query_groups)
    if use_fsdp and fsdp_low_memory:
        fabric.print("FSDP low-memory mode: FULL_SHARD; gradients synchronized/sharded every micro-batch.")
    if any(type(size) is not int or size < 1 for size in (global_batch_size, micro_batch_size)):
        raise ValueError("global_batch_size and micro_batch_size must be positive integers")
    sample_groups = fabric.world_size if ulysses is None else ulysses.groups
    distributed_micro_batch = micro_batch_size * sample_groups
    if global_batch_size % distributed_micro_batch:
        raise ValueError(
            f"global_batch_size={global_batch_size} must be divisible by "
            f"micro_batch_size={micro_batch_size} * sample_groups={sample_groups} "
            f"({distributed_micro_batch}) to preserve the requested batch size"
        )
    gradient_accumulation_steps = global_batch_size // distributed_micro_batch
    fabric.print(
        f"Training batch: world_size={fabric.world_size}, micro_batch_size={micro_batch_size}, "
        f"global_batch_size={global_batch_size}, gradient_accumulation_steps={gradient_accumulation_steps}"
    )
    fabric.print("Tensorboard root:", tensorboard_root)
    dense_ulysses = ulysses is not None and log_kv_dense_mode
    dense_flash_probe = _o("dense_flash_probe", dense_flash_probe)
    if dense_flash_probe and not (
        dense_ulysses and use_fsdp and fsdp_low_memory and activation_checkpointing
        and max_steps == global_batch_size == 1 and not auto_resume and resume_dir is None
    ):
        raise ValueError("dense_flash_probe requires a fresh one-step Dense Ulysses FULL_SHARD run with one sample")
    container_memory = None
    memory_log = _o("smoke_memory_log", smoke_memory_log)
    if (fabric.global_rank == 0 and memory_log) or (dense_ulysses and fabric.local_rank == 0):
        from litgpt.cgroup_memory import ContainerMemory
        try:
            container_memory = ContainerMemory(periodic=memory_log)
        except OSError as exc:
            print(f"Host memory telemetry unavailable: {exc}", flush=True)

    def _report_dense_io(stage, started):
        if not dense_ulysses or fabric.device.type != "cuda":
            return
        # Checkpoint work is deliberately outside optimizer step timing and peak resets.
        peaks = torch.tensor([time.perf_counter() - started, torch.cuda.max_memory_allocated(fabric.device),
                              torch.cuda.max_memory_reserved(fabric.device), container_memory.run_high if container_memory else 0],
                             dtype=torch.float64, device=fabric.device)
        seconds, allocated, reserved, host = fabric.all_reduce(peaks, reduce_op="max").tolist()
        fabric.print(f"Dense {stage}: {seconds:.1f}s, peak CUDA allocated/reserved "
                     f"{allocated / 2**30:.2f}/{reserved / 2**30:.2f} GiB"
                     + (f", max sampled host since launch {host / 2**30:.2f} GiB" if host else ""))

    # Checkpoint 去向尽早入日志：save_path 为相对路径时跟随作业的 cwd，
    # 训练完“找不到 checkpoint”十有八九是在另一个目录里找。save_ckpt=False
    # 时这里就是唯一会明说“不会保存”的地方。
    fabric.print(
        f"save_ckpt={save_ckpt} | auto_resume={auto_resume} | save_path="
        f"{Path(os.path.expandvars(os.path.expanduser(save_path))).absolute()} "
        f"(cwd={os.getcwd()})"
        + ("" if save_ckpt else " | ⚠️ save_ckpt=False：本次训练不会写任何 checkpoint")
    )

    fabric.print(f"Model config initialized: {config_obj.name}")
    load_start = time.perf_counter()

    checkpoint_dir = f"checkpoints/{arch_name}"
    if ckpt_dir is not None:
        checkpoint_dir = ckpt_dir
    initial_load_dir = checkpoint_dir if resume_dir is None else resume_dir
    initial_ckpt_path = Path(initial_load_dir) / "lit_model.pth"
    resume_ckpt_path = None
    if resume_dir is None and auto_resume:
        resume_ckpt_path = _latest_training_checkpoint(save_path)
        if resume_ckpt_path is not None:
            fabric.print(f"Auto-resume checkpoint found: {resume_ckpt_path}")
        else:
            fabric.print("auto_resume=True, but no checkpoint was found under save_path; loading initial weights.")
    elif resume_dir is not None and auto_resume:
        fabric.print("auto_resume=True is ignored because resume_dir is set; loading resume_dir as the weight source.")

    selected_ckpt_path = resume_ckpt_path if resume_ckpt_path is not None else initial_ckpt_path
    source_kind = "auto_resume" if resume_ckpt_path is not None else ("resume_dir" if resume_dir is not None else "ckpt_dir/base")
    fabric.print(f"Training checkpoint source ({source_kind}): {selected_ckpt_path}")
    fabric.print(f"Training checkpoint output: {_normal_path(save_path)}")
    if not _checkpoint_exists(selected_ckpt_path):
        raise FileNotFoundError(
            f"Training input checkpoint ({source_kind}) does not exist or is empty: {selected_ckpt_path}. "
            "Check ckpt_dir/resume_dir. save_path is the output directory; it is only selected "
            "as an input when explicitly requested by resume_dir or when auto_resume finds a checkpoint."
        )

    with fabric.init_module(empty_init=True):
        model = GPT(config_obj)
    if ulysses is not None:
        model.set_ulysses(ulysses)
    model = fabric.setup_module(model)
    if checkpoint_replay_enabled:
        checkpoint_blocks = enable_logkv_checkpoint_replay(
            model, Block, offload_inputs=checkpoint_input_offload, offload_routes=checkpoint_route_offload,
            input_gpu_layers=checkpoint_input_gpu_layers, route_gpu_layers=checkpoint_route_gpu_layers,
            reuse_attention_output=checkpoint_reuse_attention_output,
        )
        fabric.print(f"LogKV checkpoint routing replay: enabled for {checkpoint_blocks} Blocks (strict, no rerouting fallback)")
        if checkpoint_reuse_attention_output:
            fabric.print("LogKV checkpoint attention output reuse: enabled on the forward device")
        if checkpoint_input_gpu_layers:
            fabric.print(f"LogKV checkpoint inputs: {checkpoint_blocks - checkpoint_input_gpu_layers} Blocks on CPU, "
                         f"{checkpoint_input_gpu_layers} Blocks on CUDA, spread from block 1", flush=True)
        if checkpoint_route_gpu_layers:
            fabric.print(f"LogKV replay records: {checkpoint_blocks - checkpoint_route_gpu_layers} Blocks on CPU, "
                         f"{checkpoint_route_gpu_layers} Blocks on CUDA, spread from block 1", flush=True)

    # ── Optimizer with weight decay groups ──
    decay_params = []
    no_decay_params = []
    no_decay_keywords = ["bias", "norm", "ln_"]

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name.lower() for nd in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    fabric.print(f"Weight decay params: {len(decay_params)} tensors")
    fabric.print(f"No weight decay params: {len(no_decay_params)} tensors")

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8
    )
    optimizer = fabric.setup_optimizers(optimizer)
    state = {"model": model, "optimizer": optimizer, "global_step": 0, "data_epoch": 1}

    load_dir = initial_load_dir
    if resume_ckpt_path is not None:
        fabric.print(f"Resuming full training state from {resume_ckpt_path}...")
        if dense_ulysses and use_fsdp and resume_ckpt_path.is_file():
            from litgpt.dense_resume import load_dense_resume

            load_dense_resume(fabric, resume_ckpt_path, state)
        else:
            fabric.load(resume_ckpt_path, state)
        load_dir = str(resume_ckpt_path.parent)
        loaded_global_step = state.get("global_step", 0) or 0
        if isinstance(loaded_global_step, torch.Tensor):
            loaded_global_step = loaded_global_step.item()
        fabric.print(f"Training state restored at global_step={int(loaded_global_step)}.")
    else:
        fabric.print(f"Loading checkpoint from {initial_ckpt_path}...")
        # Single load: load_checkpoint streams weights into the (FSDP-)wrapped model.
        # A prior torch.load() here only to peek at the state dict doubled peak CPU
        # memory for large checkpoints without being used.
        load_checkpoint(fabric, model, initial_ckpt_path, strict=True)
        fabric.print("Weights loaded successfully.")

    _report_dense_io("initialization and load", load_start)
    if fsdp_low_memory:
        # Apply after restore: checkpoint param groups can re-enable foreach.
        for group in optimizer.param_groups:
            group["foreach"] = False
        fabric.print("AdamW low-memory update: foreach=False (also applied to restored optimizer state).")

    # ── Evaluation helper ──
    # Same code path AND same semantics as a standalone `eval.py --config
    # exp/.../eval.yaml` run and as majob.sh: the checkpoint is evaluated under
    # same dense or LogKV attention mode it was trained with. LogKV uses the
    # training-time B/recent_size and the same prefill block. Results land in
    # {save_path}/evaluate (majob.sh's EVAL_OUTPUT_DIR) — also for the "before"
    # eval, whose base checkpoint dir may be read-only; each timestamped JSON
    # records its own checkpoint_dir. tokenizer_dir is forwarded for checkpoints
    # whose save dir lacks tokenizer files.
    def _run_eval(ckpt, benchmark):
        from eval import main as eval_main
        eval_main(
            checkpoint_dir=ckpt,
            benchmark=benchmark,
            output_path=f"{save_path}/evaluate",
            log_kv_dense_mode=log_kv_dense_mode,
            log_kv_B=log_kv_B,
            log_kv_recent_size=log_kv_recent_size,
            log_kv_prefill_block=log_kv_prefill_block,
            log_kv_second_order_scale=log_kv_second_order_scale,
            log_kv_importance_pooling=log_kv_importance_pooling,
            log_kv_importance_pooling_lambda=log_kv_importance_pooling_lambda,
            log_kv_importance_pooling_temperature=log_kv_importance_pooling_temperature,
            log_kv_semantic_clusters=log_kv_semantic_clusters,
            log_kv_cluster_k_max=log_kv_cluster_k_max,
            log_kv_cluster_lambda_rel=log_kv_cluster_lambda_rel,
            log_kv_seg_eta=log_kv_seg_eta,
            log_kv_seg_g0=log_kv_seg_g0,
            log_kv_seg_gap_max=log_kv_seg_gap_max,
            log_kv_seg_block_level=log_kv_seg_block_level,
            log_kv_seg_forget=log_kv_seg_forget,
            log_kv_semantic_s_h_path=log_kv_semantic_s_h_path,
            log_kv_semantic_flush_granularity=log_kv_semantic_flush_granularity,
            log_kv_semantic_cluster_chunk_size=log_kv_semantic_cluster_chunk_size,
            log_kv_semantic_capacity_beta=log_kv_semantic_capacity_beta,
            log_kv_semantic_capacity_hard_cap_mult=log_kv_semantic_capacity_hard_cap_mult,
            log_kv_semantic_legacy_route=log_kv_semantic_legacy_route,
            log_kv_semantic_unified_route=log_kv_semantic_unified_route,
            log_kv_semantic_seed_stop=log_kv_semantic_seed_stop,
            log_kv_semantic_merge_passes=log_kv_semantic_merge_passes,
            log_kv_semantic_anchor_mode=log_kv_semantic_anchor_mode,
            log_kv_semantic_pack_backend=log_kv_semantic_pack_backend,
            log_kv_semantic_centroid_backend=log_kv_semantic_centroid_backend,
            log_kv_semantic_replay_updates=log_kv_semantic_replay_updates,
            log_kv_alpha_exact_tokens=log_kv_alpha_exact_tokens,
            log_kv_alpha_span_max_tokens=log_kv_alpha_span_max_tokens,
            log_kv_beta_novelty=log_kv_beta_novelty,
            log_kv_beta_adaptive_merge=log_kv_beta_adaptive_merge,
            log_kv_gamma_level0_reinsert=log_kv_gamma_level0_reinsert,
            log_kv_gamma_top_merge=log_kv_gamma_top_merge,
            log_kv_gamma_level_slack=log_kv_gamma_level_slack,
            log_kv_budget_mode=log_kv_budget_mode,
            log_kv_B_prime=log_kv_B_prime,
            log_kv_storage_bits=log_kv_storage_bits,
            log_kv_sink_tokens=log_kv_sink_tokens,
            log_kv_shared_tier=log_kv_shared_tier,
            log_kv_copy_pool_tokens=log_kv_copy_pool_tokens,
            log_kv_copy_pool_policy=log_kv_copy_pool_policy,
            log_kv_copy_pool_seed=log_kv_copy_pool_seed,
            log_kv_private_cap=log_kv_private_cap,
            log_kv_group_budgets_path=log_kv_group_budgets_path,
            log_kv_gamma_surprisal=log_kv_gamma_surprisal,
            log_kv_gamma_cue_tokens=log_kv_gamma_cue_tokens,
            log_kv_gamma_literals=log_kv_gamma_literals,
            log_kv_gamma_cue_guard=log_kv_gamma_cue_guard,
            log_kv_gamma_query_cue=log_kv_gamma_query_cue,
            log_kv_retention_heads=log_kv_retention_heads,
            tokenizer_dir=tokenizer_dir,
        )

    if run_eval in ("before", "both"):
        _run_eval(load_dir, eval_benchmark)

    # ── Data loading ──
    tok_dir = tokenizer_dir if tokenizer_dir is not None else load_dir
    train_dataset = build_train_dataset(
        context_length=context_length,
        seed=data_shuffle_seed,
        tok_dir=tok_dir,
        data_dir=data_dir,
        dataset_dir=dataset_dir,
        data_mix_yaml=data_mix_yaml,
        indexed=bool(log_kv_surprisal_precomputed) or ulysses is not None,
    )
    if isinstance(train_dataset, CombinedStreamingDataset):
        fabric.print(f"[Rank {fabric.global_rank}] Training data: CombinedStreamingDataset (multi-source)")
    else:
        fabric.print(f"[Rank {fabric.global_rank}] Training data: StreamingDataset (single source)")
    fabric.barrier()
    loaded_global_step = state.get("global_step", 0) or 0
    if isinstance(loaded_global_step, torch.Tensor):
        loaded_global_step = loaded_global_step.item()
    global_step = int(loaded_global_step)
    dense_recipe = None
    subset_digest = None
    subset_slots = None
    if log_kv_surprisal_precomputed:
        root = Path(log_kv_surprisal_precomputed)
        settings = json.loads((root / "settings.json").read_text())
        subset_digest = settings.pop("block_ids_sha256", None)
        if settings != surprisal_settings(_yaml):
            raise ValueError("precomputed cache, calibration or insertion settings differ from the CPT YAML")
    if subset_digest is not None or ulysses is not None:
        from torch.utils.data import DataLoader, Subset

        requested = max_steps * global_batch_size
        if ulysses is not None:
            size = requested if ulysses_selection_size is None else int(ulysses_selection_size)
            block_ids = train_dataset.select_cpt_blocks(size, requested)
            selection_hash = block_hash(block_ids)
            fabric.print(f"Ulysses block selection: {size} blocks, sha256={selection_hash}")
            if log_kv_dense_mode:
                # A LogKV checkpoint has compatible parameter shapes. Bind resume to the
                # dense training recipe and to the same ordered LitData selection.
                dense_recipe = dense_ulysses_recipe(locals(), tok_dir, block_ids)
                if resume_ckpt_path is not None:
                    previous = _read_checkpoint_metadata(resume_ckpt_path.parent)
                    if previous.get("dense_ulysses") != dense_recipe or not 0 <= global_step <= max_steps:
                        raise ValueError(f"Dense Ulysses resume recipe or step mismatch: {resume_ckpt_path}")
        else:
            block_ids = np.load(root / "block_ids.npy", allow_pickle=False)
            if block_hash(block_ids) != subset_digest:
                raise ValueError("precomputed block selection differs from its settings manifest")
            subset_slots = {int(block): slot for slot, block in enumerate(block_ids)}
            if block_ids.ndim != 1 or len(subset_slots) != len(block_ids) or len(block_ids) < requested:
                raise ValueError("precomputed subset must cover every CPT sample with a distinct block")
        # Resume at the next optimizer step. The manifest order already is a seeded shuffle.
        remaining = block_ids[global_step * global_batch_size:max_steps * global_batch_size]
        sample_rank = fabric.global_rank if ulysses is None else ulysses.index
        local_ids = remaining[sample_rank::sample_groups].tolist()

        def _indexed_loader():
            return DataLoader(Subset(train_dataset, local_ids), batch_size=micro_batch_size,
                              pin_memory=True, num_workers=min(num_workers, len(local_ids)), drop_last=True)

        if not dense_ulysses:
            dataloader = fabric.setup_dataloaders(_indexed_loader(), use_distributed_sampler=False)
    else:
        dataloader = StreamingDataLoader(train_dataset, batch_size=micro_batch_size, pin_memory=True,
                                         num_workers=num_workers, drop_last=True)
        dataloader = fabric.setup_dataloaders(dataloader)

    def _save_training_checkpoint(
        checkpoint_dir_path: str | os.PathLike,
        *,
        global_step: int,
        data_epoch: int,
        finished: bool,
        kind: str,
        atomic_model: bool = False,
        interval_dir: str | None = None,
    ) -> str:
        if dense_recipe is not None and fabric.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(fabric.device)
            save_start = time.perf_counter()
        checkpoint_dir_path = _normal_path(checkpoint_dir_path)
        checkpoint_file = checkpoint_dir_path / "lit_model.pth"
        save_file = checkpoint_dir_path / "lit_model.pth.tmp" if atomic_model else checkpoint_file
        marker = checkpoint_dir_path / ".dense_checkpoint_in_progress"

        def write_metadata(*, in_progress: bool) -> None:
            # OBS may reject rename. Keep torn YAML and partial model copies out of auto-resume.
            if dense_recipe is not None and in_progress:
                marker.write_text(f"{global_step}\n", encoding="utf-8")
            _write_checkpoint_metadata(
                checkpoint_dir_path,
                global_step=global_step, max_steps=max_steps, data_epoch=data_epoch, num_epochs=num_epochs,
                finished=finished, kind=kind, in_progress=in_progress, dense_ulysses=dense_recipe,
            )
            if dense_recipe is not None and not in_progress:
                marker.unlink()

        if fabric.global_rank == 0:
            os.makedirs(checkpoint_dir_path, exist_ok=True)
            if atomic_model:
                _remove_path(save_file)
            else:
                write_metadata(in_progress=True)
        fabric.barrier()

        state["global_step"] = global_step
        state["data_epoch"] = data_epoch
        fabric.print(f"Saving {kind} checkpoint to {checkpoint_file} ...")
        # Reuse the full Dense FSDP snapshot without gathering the model and Adam state again.
        source = None
        if dense_recipe is not None and interval_dir is not None:
            interval_file = Path(interval_dir) / "lit_model.pth"
            source = fabric.broadcast(interval_file if fabric.global_rank == 0 and interval_file.is_file() else None)
        if source is None:
            # A fresh smoke never resumes. Its evaluation only needs weights, not the two AdamW moments.
            fabric.save(str(save_file), {"model": model} if dense_flash_probe else state)
        elif fabric.global_rank == 0:
            shutil.copyfile(source, save_file)
            if save_file.stat().st_size != source.stat().st_size:
                raise RuntimeError(f"Incomplete checkpoint copy from {source} to {save_file}")
        fabric.barrier()

        if fabric.global_rank == 0:
            if not _checkpoint_exists(save_file):
                raise RuntimeError(
                    f"fabric.save 已返回，但 {save_file} 不存在或为空——"
                    "检查磁盘配额 / 共享文件系统同步状态。"
                )
            if atomic_model:
                if dense_recipe is not None:
                    write_metadata(in_progress=True)
                if dense_recipe is not None and save_file.is_file() and not checkpoint_file.is_dir():
                    try:
                        os.replace(save_file, checkpoint_file)
                    except OSError:
                        checkpoint_file.unlink(missing_ok=True)
                        shutil.copyfile(save_file, checkpoint_file)
                        if checkpoint_file.stat().st_size != save_file.stat().st_size:
                            raise RuntimeError(f"Incomplete checkpoint copy from {save_file} to {checkpoint_file}")
                        save_file.unlink()
                else:
                    _replace_path(save_file, checkpoint_file)
            if not _checkpoint_exists(checkpoint_file):
                raise RuntimeError(
                    f"fabric.save 已返回，但 {checkpoint_file} 不存在或为空——"
                    "检查磁盘配额 / 共享文件系统同步状态。"
                )
            _copy_tokenizer_and_configs([checkpoint_dir, tok_dir], str(checkpoint_dir_path))
            with open(checkpoint_dir_path / "model_config.yaml", "w", encoding="utf-8") as f:
                yaml.dump(asdict(config_obj), f)
            write_metadata(in_progress=False)
        fabric.barrier()
        if dense_recipe is not None and fabric.device.type == "cuda":
            _report_dense_io(f"{kind} save at step {global_step}", save_start)
        return str(checkpoint_dir_path)

    fabric.print("Starting Continue Pretraining...")
    model.train()

    if log_kv_dense_mode:
        model.disable_log_kv_training()
        fabric.print("Dense CPT ENABLED: full causal attention; no LogKV compression or training KV cache.")
    else:
        initial_second_order_scale = get_log_kv_second_order_scale(
            global_step, log_kv_second_order_warmup_steps, log_kv_second_order_scale
        )
        semantic_s_h = (
            load_log_kv_semantic_s_h(
                log_kv_semantic_s_h_path,
                n_layer=config_obj.n_layer,
                n_groups=config_obj.n_query_groups,
            )
            if log_kv_semantic_clusters
            else None
        )

        # Simulate compressed-KV streaming attention only on the LogKV route.
        if log_kv_alpha_exact_tokens:
            from litgpt.tokenizer import Tokenizer
            boundary_tokenizer = Tokenizer(tok_dir)
            model.set_alpha_span_boundary_ids(
                boundary_tokenizer.alpha_span_boundary_ids,
                boundary_tokenizer.alpha_line_end_ids if log_kv_gamma_cue_tokens else None,
                boundary_tokenizer.gamma_literal_texts if log_kv_gamma_literals or log_kv_gamma_surprisal else None,
            )
        retention_heads = None
        if log_kv_retention_heads:
            from litgpt.retention import RetentionHeads
            retention_heads = RetentionHeads.load(log_kv_retention_heads, device=fabric.device)
            model.set_retention_heads(retention_heads)
            if fabric.global_rank == 0 and save_path:
                # The checkpoint is only meaningful with these heads; keep a copy beside it.
                os.makedirs(save_path, exist_ok=True)
                shutil.copy2(log_kv_retention_heads, os.path.join(save_path, "retention_heads.pth"))
        model.enable_log_kv_training(
            batch_size=micro_batch_size,
            max_seq_length=context_length,
            device=fabric.device,
            # Allocate cache buffers in the activation dtype instead of relying on
            # the process default; keeps them aligned with the bf16-true params.
            dtype=next(model.parameters()).dtype,
            B=log_kv_B,
            recent_size=log_kv_recent_size,
            train_block=log_kv_train_block,
            second_order_scale=initial_second_order_scale,
            allocate_second_order=log_kv_second_order_scale != 0.0,
            importance_pooling=log_kv_importance_pooling,
            importance_pooling_lambda=log_kv_importance_pooling_lambda,
            importance_pooling_temperature=log_kv_importance_pooling_temperature,
            semantic_clusters=log_kv_semantic_clusters,
            cluster_k_max=log_kv_cluster_k_max,
            cluster_lambda_rel=log_kv_cluster_lambda_rel,
            seg_eta=log_kv_seg_eta,
            seg_g0=log_kv_seg_g0,
            seg_gap_max=log_kv_seg_gap_max,
            seg_block_level=log_kv_seg_block_level,
            seg_forget=log_kv_seg_forget,
            semantic_s_h=semantic_s_h,
            semantic_flush_granularity=log_kv_semantic_flush_granularity,
            semantic_cluster_chunk_size=log_kv_semantic_cluster_chunk_size,
            semantic_capacity_beta=log_kv_semantic_capacity_beta,
            semantic_capacity_hard_cap_mult=log_kv_semantic_capacity_hard_cap_mult,
            semantic_legacy_route=log_kv_semantic_legacy_route,
            semantic_unified_route=log_kv_semantic_unified_route,
            semantic_seed_stop=log_kv_semantic_seed_stop,
            semantic_merge_passes=log_kv_semantic_merge_passes,
            semantic_anchor_mode=log_kv_semantic_anchor_mode,
            semantic_pack_backend=log_kv_semantic_pack_backend,
            semantic_centroid_backend=log_kv_semantic_centroid_backend,
            semantic_replay_updates=log_kv_semantic_replay_updates,
            alpha_exact_tokens=log_kv_alpha_exact_tokens,
            alpha_span_max_tokens=log_kv_alpha_span_max_tokens,
            beta_novelty=log_kv_beta_novelty,
            beta_adaptive_merge=log_kv_beta_adaptive_merge,
            gamma_level0_reinsert=log_kv_gamma_level0_reinsert,
            gamma_top_merge=log_kv_gamma_top_merge,
            gamma_level_slack=log_kv_gamma_level_slack,
            budget_mode=log_kv_budget_mode,
            B_prime=log_kv_B_prime,
            storage_bits=log_kv_storage_bits,
            sink_tokens=log_kv_sink_tokens,
            shared_tier=log_kv_shared_tier,
            copy_pool_tokens=log_kv_copy_pool_tokens,
            copy_pool_policy=log_kv_copy_pool_policy,
            copy_pool_seed=log_kv_copy_pool_seed,
            private_cap=log_kv_private_cap,
            group_budgets_path=log_kv_group_budgets_path,
            gamma_cue_tokens=log_kv_gamma_cue_tokens,
            gamma_literals=log_kv_gamma_literals,
            gamma_cue_guard=log_kv_gamma_cue_guard,
            gamma_query_cue=log_kv_gamma_query_cue,
            retention_head=retention_heads is not None,
            precomputed_surprisal_score=log_kv_gamma_surprisal,
        )
        effective_log_kv_train_block = max(2, min(int(log_kv_train_block), int(log_kv_recent_size)))
        if log_kv_copy_pool_tokens:
            cache = model.transformer.h[0].attn.kv_cache
            fabric.print(f"LogKV copy pool: {log_kv_copy_pool_tokens} slots/group, policy={log_kv_copy_pool_policy}, "
                         f"seed={log_kv_copy_pool_seed}, effective B_prime={cache.B_prime}, levels={cache.L_alloc}")
        fabric.print(
            f"logKV training ENABLED: B={log_kv_B}, "
            f"recent_size={log_kv_recent_size}, "
            f"train_block={log_kv_train_block} "
            f"(effective={effective_log_kv_train_block}), "
            f"second_order_scale={initial_second_order_scale:.4f} "
            f"(target={log_kv_second_order_scale:.4f}, "
            f"warmup_steps={log_kv_second_order_warmup_steps}), "
            f"blocks/seq={math.ceil(context_length / effective_log_kv_train_block)}, "
            f"importance_pooling={log_kv_importance_pooling} "
            f"(lambda={log_kv_importance_pooling_lambda}, temperature={log_kv_importance_pooling_temperature}), "
            f"semantic={log_kv_semantic_clusters} "
            f"(K={log_kv_cluster_k_max}, lambda_rel={log_kv_cluster_lambda_rel}, "
            f"g_max={log_kv_seg_gap_max}, l_block={log_kv_seg_block_level}, "
            f"flush={log_kv_semantic_flush_granularity}, tree_chunk={log_kv_semantic_cluster_chunk_size}, "
            f"s_h={log_kv_semantic_s_h_path}, "
            f"capacity_beta={log_kv_semantic_capacity_beta}, "
            f"hard_cap_mult={log_kv_semantic_capacity_hard_cap_mult}, "
            f"legacy_route={log_kv_semantic_legacy_route}, "
            f"unified_route={log_kv_semantic_unified_route}, "
            f"seed_stop={log_kv_semantic_seed_stop}, "
            f"merge_passes={log_kv_semantic_merge_passes}, "
            f"anchors={log_kv_semantic_anchor_mode}, pack={log_kv_semantic_pack_backend}, "
            f"centroid={log_kv_semantic_centroid_backend}, "
            f"replay_updates={log_kv_semantic_replay_updates}, "
            f"alpha_exact={log_kv_alpha_exact_tokens}, alpha_span_max={log_kv_alpha_span_max_tokens}, "
            f"beta_novelty={log_kv_beta_novelty}, beta_adaptive_merge={log_kv_beta_adaptive_merge}, "
            f"gamma_level0_reinsert={log_kv_gamma_level0_reinsert}, gamma_top_merge={log_kv_gamma_top_merge}, "
            f"gamma_level_slack={log_kv_gamma_level_slack}, gamma_cue_tokens={log_kv_gamma_cue_tokens}, "
            f"gamma_literals={log_kv_gamma_literals}, gamma_cue_guard={log_kv_gamma_cue_guard}, "
            f"gamma_query_cue={log_kv_gamma_query_cue}, "
            f"retention_heads={log_kv_retention_heads}"
            f"{'' if retention_heads is None else ' (tag ' + retention_heads.tag() + ')'}, "
            f"synthetic_retrieval_prob={synthetic_retrieval_prob}, "
            f"effective_B={model.transformer.h[0].attn.kv_cache.B}, levels={model.transformer.h[0].attn.kv_cache.L_alloc})"
        )

    optimizer.zero_grad(set_to_none=True)
    step_active = False
    if dense_ulysses and fabric.device.type == "cuda":
        profile_steps.update(range(global_step + 1, min(global_step + 3, max_steps) + 1))
    fabric.print(
        f"Training timing: host counters every optimizer step; CUDA profile steps={sorted(profile_steps)}. "
        "Stage breakdowns are rank 0 only; throughput uses all ranks and synchronized step boundaries. "
        "CUDA spans include stream waits; forward/backward totals contain the LogKV breakdown."
    )
    step_stats = MicroStepMeanStats()
    if global_step > 0:
        fabric.print(f"Continuing from global_step={global_step}; target max_steps={max_steps}.")
    total_steps = max_steps
    training_finished = False
    micro_batch_idx = 0
    loaded_data_epoch = state.get("data_epoch", 1) or 1
    if isinstance(loaded_data_epoch, torch.Tensor):
        loaded_data_epoch = loaded_data_epoch.item()
    data_epoch = int(loaded_data_epoch)
    run_start_step = global_step
    flash_reuse_layers = 0
    run_time_s = 0.0
    run_tokens = 0
    speed_log_path = _normal_path(save_path) / "training_metrics.jsonl"
    if fabric.global_rank == 0:
        speed_log_path.parent.mkdir(parents=True, exist_ok=True)
    fabric.print(f"Training speed metrics: {speed_log_path} (appended; cumulative values cover this run only)")

    def _make_synthetic_kit():
        if synthetic_retrieval_prob == 0:
            return None
        from litgpt.synthetic_retrieval import KINDS, RetrievalKit
        from litgpt.tokenizer import Tokenizer
        return RetrievalKit.from_tokenizer(
            Tokenizer(tok_dir), tuple(synthetic_kinds.split(",")) if synthetic_kinds else KINDS)

    if dense_ulysses:
        # Defer tokenizer and worker startup so readers report failures through the same collective.
        def _dense_rows():
            batches = iter(_indexed_loader())
            kit = _make_synthetic_kit()
            for indices, rows in batches:
                yield indexed_insertion(rows, indices.tolist(), kit, synthetic_retrieval_prob,
                                        data_shuffle_seed, synthetic_facts, synthetic_questions)

        loader_iter = _dense_rows() if ulysses.rank == 0 else None
    else:
        loader_iter = iter(dataloader)
        synthetic_kit = _make_synthetic_kit()

    if log_kv_surprisal_precomputed:
        bits = np.load(root / "bits.npy", mmap_mode="r", allow_pickle=False)
        hashes = np.load(root / "hashes.npy", mmap_mode="r", allow_pickle=False)
        if bits.dtype != np.float16 or bits.shape[1:] != (context_length + 1,) or hashes.shape != bits.shape[:1]:
            raise ValueError("invalid precomputed block bits or hash table")
        if subset_slots is not None and len(bits) != len(subset_slots):
            raise ValueError("surprisal rows do not match block_ids.npy")
        stream = model.log_kv_surprisal_stream

    while global_step < max_steps and not training_finished:
        if not step_active:
            if fabric.device.type == "cuda":
                torch.cuda.synchronize(fabric.device)
                torch.cuda.reset_peak_memory_stats(fabric.device)
            if fabric.world_size > 1:
                fabric.barrier()  # Keep rank-0 logging and checkpoint I/O outside the next measured step.
            step_tokens = step_samples = 0
            step_start_time = time.perf_counter()
            logkv_begin_step(profile_cuda=global_step + 1 in profile_steps, device=fabric.device)
            step_active = True
        try:
            with logkv_timed("data", cuda=False):
                loss_kwargs = {}
                if dense_ulysses:
                    inputs, targets, loss_kwargs["loss_denominator"] = _next_dense_batch(
                        loader_iter, ulysses, fabric.device, micro_batch_size, context_length)
                else:
                    train_data = next(loader_iter)
                    if log_kv_surprisal_precomputed or ulysses is not None:
                        indices, train_data = train_data
                        train_data = indexed_insertion(train_data, indices.tolist(), synthetic_kit, synthetic_retrieval_prob,
                                                      data_shuffle_seed, synthetic_facts, synthetic_questions)
                        if log_kv_surprisal_precomputed:
                            for row, (index, ids) in enumerate(zip(indices.tolist(), train_data.cpu().numpy())):
                                slot = subset_slots[index] if subset_slots is not None else index
                                if block_hash(ids) != hashes[slot].decode():
                                    raise ValueError(f"precomputed token hash mismatch for block {index}")
                                stream.add(row, 0, bits[slot, :-1], ids[:-1])
                    elif synthetic_kit is not None:
                        train_data = _with_synthetic_facts(train_data, synthetic_kit, synthetic_retrieval_prob,
                                                           [data_shuffle_seed, fabric.global_rank, data_epoch,
                                                            micro_batch_idx], synthetic_facts, synthetic_questions)
                    inputs = train_data[:, 0:context_length].contiguous().long()
                    targets = train_data[:, 1:context_length + 1].contiguous().long()
                    if ulysses is not None:
                        local_length = context_length // ulysses.size
                        local = slice(ulysses.rank * local_length, (ulysses.rank + 1) * local_length)
                        loss_kwargs["loss_denominator"] = (targets != -100).sum().clamp_min(1) / ulysses.size
                        inputs, targets = inputs[:, local].contiguous(), targets[:, local].contiguous()
        except StopIteration:
            if dense_ulysses:
                raise RuntimeError(f"Dense Ulysses data exhausted at step {global_step}/{max_steps}")
            data_epoch += 1
            if data_epoch > num_epochs:
                fabric.print(f"Data exhausted after {num_epochs} epochs, step={global_step}/{max_steps}. Stopping.")
                break
            loader_iter = iter(dataloader)
            continue

        is_accumulating = (micro_batch_idx + 1) % gradient_accumulation_steps != 0
        micro_batch_idx += 1
        step_tokens += inputs.numel()
        if ulysses is None or ulysses.rank == 0:
            step_samples += inputs.size(0)
        current_second_order_scale = 0.0
        if not log_kv_dense_mode:
            current_second_order_scale = get_log_kv_second_order_scale(
                global_step, log_kv_second_order_warmup_steps, log_kv_second_order_scale
            )
            model.set_log_kv_second_order_scale(current_second_order_scale)

        # FSDP no_sync retains full gradients; synchronized shards still accumulate until optimizer.step().
        with fabric.no_backward_sync(model, enabled=is_accumulating and not (use_fsdp and fsdp_low_memory)):
            def forward_backward():
                # Dense uses ordinary causal attention; LogKV uses streaming replay.
                # Both reuse the chunked LM-head loss to avoid full-sequence logits.
                with logkv_timed("forward"):
                    loss = model(inputs, targets=targets, loss_chunk_size=entropy_chunk_size, **loss_kwargs)
                    mean_loss = loss.detach()
                    if ulysses is not None:
                        mean_loss = mean_loss.clone()
                        if log_kv_dense_mode:
                            torch.distributed.all_reduce(mean_loss)
                            mean_loss /= fabric.world_size
                            if not math.isfinite(mean_loss.item()):
                                raise FloatingPointError(f"Non-finite Dense Ulysses loss at step {global_step + 1}")
                        else:
                            torch.distributed.all_reduce(mean_loss, group=ulysses.group)
                            mean_loss /= ulysses.size
                    value = mean_loss.item()

                loss = loss / gradient_accumulation_steps
                with logkv_timed("backward"):
                    fabric.backward(loss)
                return value

            if dense_flash_probe:
                data_elapsed = time.perf_counter() - step_start_time
                value, flash_reuse_layers, probe_results, data_stats, elapsed = _probe_dense_flash(
                    fabric, model, optimizer, config_obj, container_memory, forward_backward,
                )
                # Count data, the backward that supplies gradients, and the optimizer exactly once.
                step_start_time = time.perf_counter() - data_elapsed - elapsed
            else:
                value = forward_backward()
            step_stats.accumulate(loss=value)

        if not is_accumulating:
            current_lr = get_lr(global_step, total_steps, warmup_steps, learning_rate, min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            with logkv_timed("optimizer"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            kv = logkv_take_host_stats()
            if dense_flash_probe:
                kv["data_s"], kv["data_n"] = data_stats["data_s"], data_stats["data_n"]
            if fabric.device.type == "cuda" and not kv["cuda_profiled"]:
                torch.cuda.synchronize(fabric.device)
            step_time = time.perf_counter() - step_start_time
            speed_metrics = _training_speed_metrics(
                fabric, elapsed_s=step_time, tokens=step_tokens, samples=step_samples,
                dense=dense_ulysses, monitor=container_memory,
            )
            run_time_s += speed_metrics["train/step_time_s"]
            run_tokens += speed_metrics["train/tokens"]
            speed_metrics.update({
                "train/run_time_s": run_time_s,
                "train/run_tokens": run_tokens,
                "train/run_tokens_per_sec": run_tokens / run_time_s,
            })
            now = datetime.now()
            avgs = step_stats.averages()
            if dense_ulysses:
                if (speed_metrics["train/samples"] != global_batch_size
                        or speed_metrics["train/tokens"] != global_batch_size * context_length):
                    raise RuntimeError("Dense Ulysses step did not consume the configured sample and token budget")
                speed_metrics.update({"train/loss": avgs["loss"], "train/learning_rate": current_lr})
                speed_metrics["train/flash_reuse_layers"] = flash_reuse_layers
                # The first backward precedes Adam state allocation. Size reuse from a full steady-state step.
                if (fabric.device.type == "cuda" and use_fsdp and activation_checkpointing
                        and global_step == run_start_step + 1 and global_step + 1 < max_steps):
                    from litgpt.dense_checkpoint import enable_flash_reuse, flash_result_bytes

                    cost = flash_result_bytes(config_obj, micro_batch_size, ulysses.size)
                    room = speed_metrics["train/min_estimated_cuda_headroom_bytes"]
                    flash_reuse_layers = enable_flash_reuse(model, Block, cost, room)
                    fabric.print(f"Dense Ulysses next step: reusing {flash_reuse_layers} Flash outputs, "
                                 f"estimated headroom {room / 2**30:.2f} GiB, all-layer cost {cost / 2**30:.2f} GiB")
            metrics_txt = " | ".join(f"{k}: {v:.4f}" for k, v in sorted(avgs.items()))
            if metrics_txt:
                metrics_txt = metrics_txt + " | "
            cache_stages = CACHE_STAGES + (CACHE_PROFILE_STAGES if kv["cuda_profiled"] else ())
            kv_txt = "logKV_host: " + " + ".join(
                f"{stage} {kv[stage + '_s']:.3f}s/{kv[stage + '_n']}" for stage in cache_stages
            ) + " | "
            fabric.print(
                f"[{now.strftime('%H:%M:%S')}] "
                f"Epoch {data_epoch} | Step {global_step + 1} | "
                f"{metrics_txt}"
                f"2nd_scale: {current_second_order_scale:.4f} | "
                f"{kv_txt}"
                f"Time (slowest rank): {speed_metrics['train/step_time_s']:.2f}s | "
                f"tokens/s: {speed_metrics['train/tokens_per_sec']:.1f} global, "
                f"{speed_metrics['train/tokens_per_sec_per_device']:.1f}/device | "
                f"run: {run_time_s:.1f}s, {speed_metrics['train/run_tokens_per_sec']:.1f} tokens/s"
            )
            if "train/peak_memory_allocated_bytes" in speed_metrics:
                fabric.print(
                    f"Peak CUDA memory (largest rank): "
                    f"{speed_metrics['train/peak_memory_allocated_bytes'] / 2**30:.2f} GiB allocated, "
                    f"{speed_metrics['train/peak_memory_reserved_bytes'] / 2**30:.2f} GiB reserved"
                )
            fabric.print("step_host (inclusive): " + " | ".join(
                f"{stage} {kv[stage + '_s']:.3f}s" for stage in STEP_STAGES
            ))
            if kv["cuda_profiled"]:
                fabric.print("logKV_cuda: " + " | ".join(
                    f"{stage} {kv[stage + '_cuda_s']:.3f}s" for stage in cache_stages
                ))
                fabric.print("step_cuda (inclusive): " + " | ".join(
                    f"{stage} {kv[stage + '_cuda_s']:.3f}s" for stage in STEP_STAGES if stage != "data"
                ))
            timing_metrics = {"train/step_host_s": step_time, "train/logkv_cuda_profiled": int(kv["cuda_profiled"])}
            for stage in cache_stages + STEP_STAGES:
                prefix = "logkv" if stage in cache_stages else "step"
                timing_metrics[f"train/{prefix}_host_{stage}_s"] = kv[f"{stage}_s"]
                timing_metrics[f"train/{prefix}_{stage}_calls"] = kv[f"{stage}_n"]
                if kv["cuda_profiled"] and stage != "data":
                    timing_metrics[f"train/{prefix}_cuda_{stage}_s"] = kv[f"{stage}_cuda_s"]
            timing_metrics["train/logkv_host_attn_state_s"] = kv["attn_s"]
            timing_metrics.update(speed_metrics)
            if fabric.global_rank == 0:
                fabric.log_dict(timing_metrics, step=global_step + 1)
                cache_diagnostics = {}
                if "cache_diagnostics" in kv:
                    cache_diagnostics["logkv_cache_diagnostics"] = kv["cache_diagnostics"]
                    print(f"LogKV cache diagnostics: {json.dumps(kv['cache_diagnostics'])}", flush=True)
                host_metrics = {}
                if container_memory is not None and global_step + 1 == max_steps and not (dense_ulysses and save_ckpt):
                    host_metrics = container_memory.finish()
                    print(f"Host memory at step completion: {host_metrics}", flush=True)
                with speed_log_path.open("a", encoding="utf-8") as speed_log:
                    speed_log.write(json.dumps({
                        "step": global_step + 1, "run_start_step": run_start_step,
                        "timestamp": now.isoformat(), "world_size": fabric.world_size,
                        **timing_metrics, **host_metrics, **cache_diagnostics,
                        **({"dense_flash_probe": probe_results} if dense_flash_probe else {}),
                    }) + "\n")
            for name, val in avgs.items():
                fabric.log(f"train/{name}", val, step=global_step + 1)
            fabric.log("train/learning_rate", current_lr, step=global_step + 1)
            fabric.log("train/log_kv_second_order_scale", current_second_order_scale, step=global_step + 1)

            step_stats.reset()
            global_step += 1
            step_active = False

            if global_step >= max_steps:
                fabric.print(f"Reached max_steps={max_steps}. Training complete.")
                training_finished = True

            if save_ckpt and save_interval > 0 and global_step % save_interval == 0 and not training_finished:
                step_save_path = f"{save_path}/step_{global_step}"
                step_save_path = _unique_save_dir(step_save_path)
                step_save_path = _save_training_checkpoint(
                    step_save_path,
                    global_step=global_step,
                    data_epoch=data_epoch,
                    finished=False,
                    kind="interval",
                )
                fabric.print(f"Checkpoint saved to {step_save_path}")
                latest_save_path = _save_training_checkpoint(
                    save_path,
                    global_step=global_step,
                    data_epoch=data_epoch,
                    finished=False,
                    kind="latest",
                    atomic_model=True,
                    interval_dir=step_save_path,
                )
                fabric.print(f"Latest checkpoint updated at {latest_save_path}")

    # Discard an incomplete accumulation window before any final save/evaluation.
    if step_active:
        logkv_take_host_stats()

    # ── Final save ──
    if save_ckpt:
        save_path = _save_training_checkpoint(
            save_path,
            global_step=global_step,
            data_epoch=data_epoch,
            finished=True,
            kind="final",
            atomic_model=True,
        )
        if fabric.global_rank == 0:
            fabric.print(f"Tokenizer and model_config written to {save_path}")
            fabric.print("Done.")

    if dense_ulysses and save_ckpt and container_memory is not None:
        print(f"[rank {fabric.global_rank}] Host memory including final save: {container_memory.finish()}", flush=True)

    if run_eval in ("after", "both"):
        _run_eval(save_path, eval_benchmark)

    fabric.print("Training finished!")
    try:
        fabric.barrier()
    except Exception as e:  # noqa: BLE001
        fabric.print(f"Final training barrier failed before teardown; continuing shutdown: {e}")
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank_before_destroy = torch.distributed.get_rank()
            torch.distributed.destroy_process_group()
            if rank_before_destroy == 0:
                print("Distributed process group destroyed after training.", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"Distributed process group teardown after training failed; ignoring during shutdown: {e}", flush=True)


if __name__ == "__main__":
    run_cli(main)
