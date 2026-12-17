"""Small live pools with hand-computable room, density and age."""

import pytest

from litgpt import alpha_log_kv as al
from unused import niah_pool_dynamics as dynamics


def flush(history, arm, old, lengths, scores, budget=10, *, sink=0, pending=False):
    start = history[-1]["flush_end"] + 1 if history else 0
    new = list(range(start, start + sum(lengths)))
    ends = [flag for n in lengths for flag in [False] * (n - 1) + [True]]
    ends[-1] = not pending
    old_pos, old_spans = (old.positions, old.spans) if old else ([[]], [[]])
    cut = al.cut_spans(old_spans, old_pos, [new], [ends], len(old_pos[0]), 32, sink)
    return dynamics.select(history, arm, cut, scores, budget, sink, new, cold=not any(scores))


@pytest.mark.parametrize("arm,num_trials", [("novelty_tok", 3), ("p3", 1), ("p3_guard", 1)])
def test_f_state_only_and_no_shadow_writeback(monkeypatch, arm, num_trials):
    history = []
    first = flush(history, arm, None, [10], [0.])
    assert history[0]["refill"]["refilled_tokens"] == 0
    calls = []
    choose = al.choose_spans

    def record(cut, scores, *args, **kwargs):
        calls.append((id(cut), id(scores), kwargs["swap_policy"]))
        return choose(cut, scores, *args, **kwargs)

    monkeypatch.setattr(al, "choose_spans", record)
    live = flush(history, arm, first, [6, 4], [1., 1.15, .8])
    assert len(calls) == num_trials and len({c[:2] for c in calls}) == 1
    stats = dynamics.summary([dict(flushes=history)], 10)
    assert stats["cold_flushes"] == 1
    if arm == "novelty_tok":
        assert live.positions == [list(range(10))]
        assert stats["final_age_tokens"] == [0, 10]
        assert stats["first_retention"] == 1
        for trial in ("p3", "p3_guard"):
            # The live rule retains 10 * (1 * 1.1), the trials obtain 6 * 1.15 + 4 * .8.
            assert stats["same_state"][trial]["delta"] == pytest.approx(-.9)
        assert stats["refill"]["fill_rate"] is None
    else:
        assert "same_state" not in stats
        assert live.positions == [list(range(10, 20))]
        assert stats["final_age_tokens"] == [10, 0]
        assert stats["first_retention"] == 0
        assert stats["discount_only"]["refill_value"] == pytest.approx(3.2)
        assert stats["discount_only"]["marginal_value"] == pytest.approx(4.4)


def test_refill_stops_at_next_accepted_eviction_and_flush_end():
    history = []
    first = flush(history, "p3", None, [10], [0.])
    # 5 replaces 10. A rejected oversized candidate does not interrupt the window.
    # 2 fits. The next 4 evicts that 2 with 3 empty slots. Only 1 remains to be filled.
    second = flush(history, "p3", first, [5, 11, 2, 4, 1], [1., 1.5, 1.4, 1.2, 1., .8])
    totals = history[-1]["refill"]
    assert totals["swaps"] == 2
    assert totals["surplus_tokens"] == 6 and totals["refilled_tokens"] == 3
    assert totals["room_at_next_eviction"] == 3 and totals["room_at_end"] == 0
    assert totals["refill_value"] == pytest.approx(3.2)
    assert totals["marginal_value"] == pytest.approx(6.7)
    assert history[-1]["discount_only"]["swaps"] == 1
    assert history[-1]["discount_only"]["refill_value"] == pytest.approx(2.4)
    third = flush(history, "p3", second, [2], [1., .2, .3, 2.])
    assert history[-1]["refill"]["room_at_end"] == 2
    flush(history, "p3", third, [2], [1., 1., 1., 1.])
    assert history[-1]["refill"]["refilled_tokens"] == 0
    stats = dynamics.summary([dict(flushes=history[:2])], 10)
    assert stats["refill"]["fill_rate"] == .5
    assert stats["refill"]["realized_density"] == pytest.approx(3.2 / 6)
    assert stats["refill"]["filled_density"] == pytest.approx(3.2 / 3)


def test_age_uses_source_tokens_across_pending_boundary_and_excludes_sink():
    history = []
    first = flush(history, "novelty_tok", None, [4], [0., 0.], sink=2, pending=True)
    second = flush(history, "novelty_tok", first, [2, 2], [0., 0., 0.], sink=2)
    assert history[-1]["age_tokens"] == [4, 4]
    assert history[-1]["age_spans"] == [2, 1]
    flush(history, "novelty_tok", second, [6], [1., .1, .8, 2.], sink=2)
    stats = dynamics.summary([dict(flushes=history)], 10)
    assert stats["final_age_tokens"] == [6, 2, 2]
    assert stats["first_retention"] == .5 and stats["first_non_sink_retention"] == 0
    assert stats["mean_age_flushes"] == .6
