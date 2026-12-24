"""One-step, dense Qwen3-8B diagnostic on the original BABILong 32K QA1/QA2 prompts.

Run from the repo root: bash diag.sh --torchrun --standalone --nproc-per-node=gpu -m unused.babilong_prefix
Defaults to Base. Append --model Qwen3-8B to change weights without adding a chat template.
"""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
import yaml

from long_eval_plan import LENGTHS, MARGIN

CONFIG = Path(__file__).resolve().parents[1] / "exp/qwen8b-32k/dense_niah_base.yaml"
BASE = "Qwen3-8B-Base"
POSTTRAINED = "Qwen3-8B"
TASKS = ("babilong_qa1_32k", "babilong_qa2_32k")
COUNT = 100
LOCATIONS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")


def answer_prefix(task, question):
    """Match the two-shot examples, including the leading space, without revealing the location."""
    if task == TASKS[0] and (match := re.fullmatch(r"Where is (\w+)\?", question)):
        return f" The most recent location of {match[1]} is"
    if task == TASKS[1] and (match := re.fullmatch(r"Where is the (.+)\?", question)):
        return f" The {match[1]} is in the"
    raise ValueError(f"Unexpected {task} question: {question!r}")


def load_requests():
    from lm_eval.tasks import get_task_dict

    from eval import _task_manager

    tasks = get_task_dict(list(TASKS), task_manager=_task_manager({}))
    requests = []
    for name in TASKS:
        task = tasks[name]
        task.set_fewshot_seed(1234)
        task.build_all_requests(limit=COUNT)
        if [req.doc_id for req in task.instances] != list(range(COUNT)):
            raise ValueError(f"Expected {name} doc IDs 0..{COUNT - 1}")
        requests.extend(task.instances)
    return requests


def location_ids(tokenizer):
    ids = {}
    for name in LOCATIONS:
        tokens = tokenizer.encode(" " + name).tolist()
        if len(tokens) != 1 or tokens[0] in ids.values():
            raise ValueError(f"Expected a distinct single token for ' {name}', got {tokens}")
        ids[name] = tokens[0]
    return ids


def score(logits, ids, gold):
    """Keep the full LM head for greedy and probability mass. Break ties by lowest token ID."""
    logits = logits.float()
    free_id = int(logits.argmax())
    positions = list(ids.values())
    probs = logits.softmax(dim=-1)[positions].tolist()
    scores = dict(zip(ids, logits[positions].tolist()))
    ranking = sorted(ids, key=lambda word: (-scores[word], ids[word]))
    return {
        "free_token_id": free_id,
        "free_correct": free_id == ids[gold],
        "p_location": sum(probs),
        "location_probs": dict(zip(ids, probs)),
        "candidate_prediction": ranking[0],
        "gold_rank": ranking.index(gold) + 1,
    }


@torch.no_grad()
def evaluate_one(lm, req, ids, reference=None):
    prompt = req.args[0]
    question = req.doc["question"].strip()
    gold = req.doc["target"].strip()
    prefix = answer_prefix(req.task_name, question)
    if not prompt.endswith(question) or gold not in ids:
        raise ValueError(f"{req.task_name} #{req.doc_id}: unexpected question suffix or target {gold!r}")
    text = prompt + prefix
    tokens = lm.tokenizer.encode(text, device=lm.device)
    if len(tokens) + 1 > lm.max_length:
        raise ValueError(f"{req.task_name} #{req.doc_id}: refusing to truncate {len(tokens)} input tokens")
    sample = {
        "task": req.task_name,
        "doc_id": req.doc_id,
        "question": question,
        "gold": gold,
        "prefix": prefix,
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
        "prefixed_prompt_hash": hashlib.sha256(text.encode()).hexdigest(),
        "input_tokens": len(tokens),
    }
    if reference is not None:
        for key, value in sample.items():
            if reference[key] != value:
                raise ValueError(f"{req.task_name} #{req.doc_id}: {key} differs from the Base report")
    lm._set_eval_cache()  # Reuses and resets dense KV before each request, as in eval.py.
    logits = lm._forward(tokens, 0, len(tokens) - 1)[0, -1]
    result = score(logits, ids, gold)
    return {
        **sample,
        "free_token": lm.tokenizer.decode(torch.tensor([result["free_token_id"]])),
        **result,
    }


def check_sample_ids(rows):
    if [(r["task"], r["doc_id"]) for r in rows] != [(t, i) for t in TASKS for i in range(COUNT)]:
        raise ValueError("Missing, duplicated or out-of-order BABILong samples")


def summarize(rows):
    def metrics(items):
        ranks = [r["gold_rank"] for r in items]
        return {
            "n": len(items),
            "free_acc": mean(r["free_correct"] for r in items),
            "p_location": mean(r["p_location"] for r in items),
            "candidate_acc": ranks.count(1) / len(items),
            "mean_gold_rank": mean(ranks),
            "rank_counts": [ranks.count(i) for i in range(1, len(LOCATIONS) + 1)],
        }

    check_sample_ids(rows)
    by_task = {task: metrics([r for r in rows if r["task"] == task]) for task in TASKS}
    return {**by_task, "overall": metrics(rows)}


def fingerprint(rows, field):
    pairs = [[r["task"], r["doc_id"], r[field], r["gold"]] for r in rows]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:20]


def diagnostic_paths(cfg, model):
    base = Path(cfg["checkpoint_dir"])
    if base.name != BASE or Path(cfg["tokenizer_dir"]) != base:
        raise ValueError(f"Expected the original Qwen3-8B-Base checkpoint and tokenizer in {CONFIG}")
    root = Path(cfg["output_path"])
    if model == POSTTRAINED:
        root = root.with_name("qwen3_8b_posttrained_dense_eval")
    return base.with_name(model), root / "diagnostics" / "babilong_prefix_32k"


def paired_summary(before, after):
    """Call after evaluate_one has matched each input with the corresponding Base sample."""
    metrics = {"free_acc": lambda r: r["free_correct"], "candidate_acc": lambda r: r["gold_rank"] == 1}
    result = {}
    for task in (*TASKS, "overall"):
        pairs = [(a, b) for a, b in zip(before, after, strict=True) if task == "overall" or a["task"] == task]
        changes = {}
        for metric, correct in metrics.items():
            gained = [a["doc_id"] for a, b in pairs if not correct(a) and correct(b)]
            lost = [a["doc_id"] for a, b in pairs if correct(a) and not correct(b)]
            changes[metric] = {"gained": len(gained), "lost": len(lost), "net": len(gained) - len(lost)}
            if task != "overall":
                changes[metric].update(gained_ids=gained, lost_ids=lost)
        changes["p_location_delta"] = mean(b["p_location"] - a["p_location"] for a, b in pairs)
        result[task] = changes
    return result


def run(device, model=BASE, compare_base=None):
    import eval as ev

    cfg = yaml.safe_load(CONFIG.read_text())
    checkpoint, out = diagnostic_paths(cfg, model)
    base, base_out = diagnostic_paths(cfg, BASE)
    if not (checkpoint / "tokenizer.json").is_file():
        raise FileNotFoundError(checkpoint / "tokenizer.json")
    if model == POSTTRAINED:
        weights = ev._checkpoint_file_for_loading(checkpoint / "lit_model.pth")
        base_weights = base / "lit_model.pth"
        if base_weights.is_file() and weights.samefile(ev._checkpoint_file_for_loading(base_weights)):
            raise ValueError("Qwen3-8B resolves to the same checkpoint as Qwen3-8B-Base")
    reference = None
    if compare_base:
        base_path = base_out / compare_base
        reference = json.loads(base_path.read_text(encoding="utf-8"))
        if Path(reference["checkpoint_dir"]) != base or not reference["log_kv_dense_mode"]:
            raise ValueError(f"Expected a dense {BASE} report: {base_path}")
        check_sample_ids(reference["samples"])
    ev._eval_print(f"BABILong 32K model: {checkpoint} (plain text, no chat template)")
    with ev._harness_logging():
        requests = load_requests()
    lm = ev.LogKVLM(
        str(checkpoint), device=device, tokenizer_dir=str(checkpoint), log_kv_dense_mode=True,
        config_overrides={"block_size": LENGTHS["32k"] + MARGIN}, process_group=dist.group.WORLD,
    )
    ids = location_ids(lm.tokenizer)
    if reference is not None and reference["location_token_ids"] != ids:
        raise ValueError("Location token IDs differ from the Base report")
    rank, world = lm._request_shard()
    local = ev._eval_progress(range(rank, len(requests), world), "BABILong prefix")
    results = [evaluate_one(lm, requests[i], ids, reference["samples"][i] if reference else None) for i in local]
    rows = lm._gather_requests(results, tag="BABILong prefix")
    if rank:
        return

    summary = summarize(rows)
    report = {
        **ev._code_version(),
        "checkpoint_dir": str(checkpoint),
        "log_kv_dense_mode": True,
        "location_token_ids": ids,
        "input_fingerprint": fingerprint(rows, "prompt_hash"),
        "prefixed_fingerprint": fingerprint(rows, "prefixed_prompt_hash"),
        "summary": summary,
        "samples": rows,
    }
    if reference is not None:
        report["base_report"] = str(base_path)
        report["paired_vs_base"] = paired_summary(reference["samples"], rows)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"prefix_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"QA1+QA2 fingerprint: {report['input_fingerprint']} -> {report['prefixed_fingerprint']}")
    for name, metrics in summary.items():
        print(f"{name}: {json.dumps(metrics)}")
    if reference is not None:
        print(f"Paired vs Base: {json.dumps(report['paired_vs_base']['overall'])}")
    print(f"BABILong prefix report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(BASE, POSTTRAINED), default=BASE)
    parser.add_argument("--compare-base", type=Path, help="Base report filename in its diagnostic dir or absolute path")
    args = parser.parse_args()
    if args.compare_base and args.model != POSTTRAINED:
        parser.error("--compare-base requires --model Qwen3-8B")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        run(f"cuda:{local_rank}", args.model, args.compare_base)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
