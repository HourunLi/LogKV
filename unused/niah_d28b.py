"""D28-B: observe D26's anchored search. Archive references enter the analysis only after decoding."""

from __future__ import annotations

import re
from collections import Counter
from functools import partial
from statistics import mean, median

import torch

from unused.niah_d19 import score_generation
from unused.niah_d21 import SETTINGS, load_p3_archive
from unused.niah_d22b import beam2, run_arm

COHORTS = {"improved": 10, "regressed": 6, "control": 2}
ANCHORED = "anchored_beam2"


def select_prompts(path):
    selected = []
    for r in load_p3_archive(path, "D26", ("beam2", ANCHORED)):
        a, b = r["P3"]["beam2"], r["P3"][ANCHORED]
        key = r["task"], r["index"]
        if not a["matches_d23"] or not b["matches_d23_greedy"]:
            raise ValueError(f"{key}: D26 reference mismatch")
        steps = b["forced_steps"]
        if steps != sorted(set(steps)) or any(not 1 <= s <= len(b["greedy_token_ids"]) for s in steps):
            raise ValueError(f"{key}: invalid D26 forced steps")
        delta = len(b["hits"]) - len(a["hits"])
        if delta:
            cohort = "improved" if delta > 0 else "regressed"
        elif key[0] == "niah_multivalue" and key[1] in (12, 30):
            cohort = "control"
        else:
            continue
        selected.append(dict(r, cohort=cohort))
    counts = Counter(r["cohort"] for r in selected)
    if counts != COHORTS:
        raise ValueError(f"Expected D26 cohorts {COHORTS}, found {dict(counts)}")
    return sorted(selected, key=lambda r: (r["task"], r["index"]))


class BeamTrace:
    """Keep only Python prefixes and scores. No model state or reference answers in the observer."""

    def __init__(self):
        self.steps = []
        self.events = []

    def proposed(self, continuing, finished):
        # Ordinary top two on this state, before any protected EOS is submitted.
        best = sorted(finished, key=lambda o: o["mean_logprob"], reverse=True)[:2]
        self.steps.append(
            dict(normal_live=[ids for ids, _ in continuing], normal_finished=[o["token_ids"] for o in best])
        )

    def forced(self, kind, live, logp, scores, protected, other):
        def branch(child):
            parent, token = child
            prefix, score = live[parent]
            return dict(
                parent=parent,
                token=token,
                token_ids=prefix + [token],
                parent_logprob=score,
                token_logprob=logp[child].item(),
                logprob=scores[child].item(),
            )

        greedy, competitor = branch(protected), branch(other)
        gap = competitor["logprob"] - greedy["logprob"]
        # EOS submits a completed candidate. Its gap to rank two is not a live displacement cost.
        self.events.append(
            dict(
                step=len(self.steps),
                kind=kind,
                protected=greedy,
                displaced=competitor if kind == "live" else None,
                cost=gap if kind == "live" else None,
                eos_cutoff=competitor if kind == "eos" else None,
                eos_cutoff_gap=gap if kind == "eos" else None,
            )
        )

    def selected(self, continuing, finished):
        self.steps[-1].update(live=[ids for ids, _ in continuing], finished=[o["token_ids"] for o in finished])

    def reference_path(self, ids):
        """Follow the archived winner through live slots and the final shortlist, including early stop."""
        for step, state in enumerate(self.steps, 1):
            prefix = ids[:step]
            if prefix in state["live"] or prefix in state["finished"]:
                continue
            if prefix in state["normal_live"]:
                reason = "direct_swap" if state["live"] else "early_stop"
            elif prefix in state["normal_finished"]:
                reason = "forced_eos"
            elif step > len(ids):
                reason = "finished_pruned"
            else:
                reason = "ordinary_prune"
            before = [e["step"] for e in self.events if e["step"] < step]
            return dict(
                first_missing_step=step,
                reason=reason,
                last_prior_intervention=before[-1] if before else None,
                intervention_at_loss=any(e["step"] == step for e in self.events),
                available_before_force=prefix in state["normal_live"] + state["normal_finished"],
            )
        rank = self.steps[-1]["finished"].index(ids)
        return dict(first_missing_step=None, reason="runner_up" if rank else "winner")

    def annotate(self, reference, winner, runner):
        for event in self.events:
            step = event["step"]
            ids = event["protected"]["token_ids"]
            event["winner_ancestor"] = winner[:step] == ids
            event["runner_up_ancestor"] = runner[:step] == ids
            event["displaced_reference"] = (
                event["kind"] == "live" and reference[:step] == event["displaced"]["token_ids"]
            )
            event["first_absent_step"] = next(
                (
                    i
                    for i, state in enumerate(self.steps[step - 1 :], step)
                    if not any(p[:step] == ids for p in state["live"] + state["finished"])
                ),
                None,
            )


def candidate(tokenizer, out, targets):
    ids = torch.tensor(out["token_ids"], dtype=torch.long)
    text = tokenizer.decode(ids)
    if text != out["generated"]:
        raise ValueError("D28-B tokenizer does not reproduce candidate text")
    result = score_generation(text, targets)
    wrong = [m for m in re.finditer(r"\d+", text) if len(m.group()) == 7 and m.group() not in targets]
    # Use the final digit boundaries: an intermediate 7-digit prefix of a longer number is not an error.
    ends = {v: text.index(v) + len(v) for v in result["hits"]}
    for m in wrong:
        ends.setdefault(m.group(), m.end())
    first = {}
    for i in range(1, len(ids) + 1):
        if len(first) == len(ends):
            break
        prefix = tokenizer.decode(ids[:i])
        for value, end in ends.items():
            if prefix.startswith(text[:end]):
                first.setdefault(value, i)
    result.update(
        token_ids=out["token_ids"],
        mean_logprob=out["mean_logprob"],
        wrong7=[m.group() for m in wrong],
        first_hit_step={v: first[v] for v in result["hits"]},
        first_wrong7_step={m.group(): first[m.group()] for m in wrong},
    )
    return result


def related_steps(hit, events, flag):
    steps = [e["step"] for e in events if e[flag] and e["step"] <= hit] if hit else []
    return dict(
        hit_step=hit,
        first_intervention=steps[0] if steps else None,
        last_intervention=steps[-1] if steps else None,
        interventions=len(steps),
    )


def contributions(targets, a, b, runner, events):
    """Each target counts once. A later intervention cannot explain a hit already present in its prefix."""
    rows = []
    for value in targets:
        before, after = value in a["hits"], value in b["hits"]
        status = {(False, True): "rescued", (True, False): "regressed", (True, True): "kept", (False, False): "missed"}[
            before, after
        ]
        rows.append(
            dict(
                value=value,
                status=status,
                standard_hit_step=a["first_hit_step"].get(value),
                winner=related_steps(b["first_hit_step"].get(value), events, "winner_ancestor"),
                runner_up=related_steps(runner["first_hit_step"].get(value), events, "runner_up_ancestor"),
            )
        )
    return rows


@torch.inference_mode()
def replay(lm, source, rank):
    ids = lm.tokenizer.encode(source["prompt"]).to(lm._device)
    if len(ids) != source["tokens"] or len(ids) + source["max_new"] > lm.model.max_seq_length:
        raise ValueError(f"Token count mismatch or prompt would be truncated: {source['prompt_hash']}")
    trace = BeamTrace()
    decoder = partial(beam2, keep_greedy=True, observer=trace)
    arm = run_arm(lm, ids, source, "P3", [ANCHORED], {ANCHORED: decoder})
    out = arm[ANCHORED]
    if [e["step"] for e in trace.events] != out["forced_steps"]:
        raise RuntimeError("D28-B did not capture all forced steps")

    ref, expected = source["P3"]["beam2"], source["P3"][ANCHORED]
    mismatch = [
        k
        for k in ("token_ids", "generated", "greedy_token_ids", "greedy_complete", "forced_steps", "forwards")
        if out[k] != expected[k]
    ]
    if any(out["runner_up"][k] != expected["runner_up"][k] for k in ("token_ids", "generated")):
        mismatch.append("runner_up")
    if mismatch:
        print(f"WARNING: {source['task']} #{source['index']} differs from D26: {mismatch}", flush=True)
    a, b, runner = [candidate(lm.tokenizer, o, source["target"]) for o in (ref, out, out["runner_up"])]
    trace.annotate(a["token_ids"], b["token_ids"], runner["token_ids"])
    path = trace.reference_path(a["token_ids"])
    row = {k: source[k] for k in (*SETTINGS, "task", "index", "seed", "prompt_hash", "tokens", "cohort", "target")}
    row.update(
        rank=rank,
        checkpoint=str(lm.checkpoint_dir),
        beam_width=2,
        length_penalty=1.0,
        swap_policy=arm["swap_policy"],
        matches_d26=not mismatch,
        mismatches=mismatch,
        prefill_runs=len(arm["prefills"]),
        forwards=out["forwards"],
        standard=a,
        winner=b,
        runner_up=runner,
        reference_path=path,
        interventions=trace.events,
        targets=contributions(source["target"], a, b, runner, trace.events),
        new_wrong7=[
            dict(value=v, occurrences=n, **related_steps(b["first_wrong7_step"][v], trace.events, "winner_ancestor"))
            for v, n in Counter(b["wrong7"]).items()
            if v not in a["wrong7"]
        ],
    )
    return row


def summarize(rows):
    summary = {"mismatches": [[r["task"], r["index"], r["mismatches"]] for r in rows if not r["matches_d26"]]}
    for cohort in (*COHORTS, "all"):
        selected = [r for r in rows if cohort == "all" or r["cohort"] == cohort]
        part = [r for r in selected if r["matches_d26"]]
        events = [e for r in part for e in r["interventions"]]
        costs = [e["cost"] for e in events if e["kind"] == "live"]
        targets = [t for r in part for t in r["targets"]]
        wrong = [w for r in part for w in r["new_wrong7"]]
        stats = dict(
            prompts=len(selected),
            matched=len(part),
            live_swaps=len(costs),
            forced_eos=len(events) - len(costs),
            mean_cost=mean(costs) if costs else None,
            median_cost=median(costs) if costs else None,
            winner_ancestors=sum(e["winner_ancestor"] for e in events),
            runner_up_ancestors=sum(e["runner_up_ancestor"] for e in events),
            neither=sum(not e["winner_ancestor"] and not e["runner_up_ancestor"] for e in events),
            reference_paths=dict(Counter(r["reference_path"]["reason"] for r in part)),
            targets=dict(Counter(t["status"] for t in targets)),
            linked_rescues=sum(t["status"] == "rescued" and bool(t["winner"]["interventions"]) for t in targets),
            regressed_in_runner=sum(
                t["status"] == "regressed" and t["runner_up"]["hit_step"] is not None for t in targets
            ),
            new_wrong7_unique=len(wrong),
            linked_new_wrong7=sum(bool(w["interventions"]) for w in wrong),
        )
        summary[cohort] = stats
        print(f"D28-B {cohort} {stats}", flush=True)
    return summary
