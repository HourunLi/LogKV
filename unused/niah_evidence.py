"""Evidence labels for the paired 32K copy-pool diagnostic."""

from collections import defaultdict
from pathlib import Path

import torch


QA2 = "babilong_qa2_32k"


def qa2_labels(lines):
    labels = defaultdict(list)
    facts = {}
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        number, text = line.rstrip().split(" ", 1)
        if number == "1":
            facts.clear()
        if "\t" not in text:
            facts[number] = text
            continue
        question, answer, support = text.split("\t")
        indices = {i for i, number in enumerate(facts) if number in support.split()}
        if len(indices) != 2:
            raise ValueError("QA2 requires exactly two supporting facts")
        labels[question.strip(), answer.strip()].append((tuple(facts.values()), sorted(indices)))
    return labels


def qa2_evidence(prompt, doc, labels):
    context = doc["input"].strip()
    start = prompt.rfind(context)
    if start < 0:
        raise ValueError("QA2 prompt is missing the dataset context")
    # Earlier questions from the same bAbI story can match a prefix. Match the
    # longest complete story and require unique positions for both references.
    candidates = labels.get((doc["question"].strip(), doc["target"].strip()), ())
    matches = []
    for facts, support in candidates:
        first, cursor = [], 0
        for fact in facts:
            pos = context.find(fact, cursor)
            if pos < 0:
                break
            first.append(pos)
            cursor = pos + len(fact)
        if len(first) != len(facts):
            continue
        last, cursor = [], len(context)
        for fact in reversed(facts):
            cursor = context.rfind(fact, 0, cursor)
            last.append(cursor)
        last.reverse()
        spans = tuple((start + first[i], start + first[i] + len(facts[i])) for i in support)
        matches.append((len(facts), spans if all(first[i] == last[i] for i in support) else None))
    if not matches:
        return []
    longest = max(count for count, _ in matches)
    spans = {spans for count, spans in matches if count == longest}
    if len(spans) != 1 or None in spans:
        return []
    return [dict(kind="supporting_fact", text=prompt[lo:hi], start=lo, end=hi)
            for lo, hi in next(iter(spans))]


def qa2_samples(count):
    from eval import _task_manager
    from lm_eval.tasks import get_task_dict

    task = get_task_dict([QA2], task_manager=_task_manager({}))[QA2]
    task.set_fewshot_seed(1234)
    task.build_all_requests(limit=count)
    with Path(__file__).with_name("babi_qa2_test.txt").open(encoding="utf-8") as source:
        labels = qa2_labels(source)
    return [dict(index=req.doc_id, input=req.args[0], outputs=[req.doc["target"]],
                 generation=req.args[1], evidence=qa2_evidence(req.args[0], req.doc, labels))
            for req in task.instances]


def boost_copy_candidates(cache, positions):
    for chunks in cache._copy_candidates.values():
        for candidate_pos, _, scores, _, _ in chunks:
            scores.masked_fill_(torch.isin(candidate_pos, positions), torch.inf)
