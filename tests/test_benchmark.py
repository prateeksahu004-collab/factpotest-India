import numpy as np

from factprotest.ml.benchmark import markov_summary, stance_mix_posterior, stance_transitions
from factprotest.ml.stance import LABELS


def test_posterior_mean_interval_and_probabilities():
    post = stance_mix_posterior({"Support": 8, "Oppose": 1, "Neutral": 1}, prior=1.0)
    assert post["n"] == 10
    assert post["shares"]["Support"]["mean"] == round(9 / 13, 4)
    lo, hi = post["shares"]["Support"]["ci95"]
    assert 0 < lo < 9 / 13 < hi < 1
    assert post["p_support_gt_oppose"] > 0.95
    assert 0.8 < post["p_support_majority"] < 1


def test_transitions_follow_time_and_stay_within_a_protest():
    rows = [("Support", "2026-11-01T10:00:00+00:00"), ("Oppose", "2026-11-01T09:00:00+00:00"),
            ("Support", "2026-11-01T11:00:00+00:00")]
    records = [{"protest_id": 1, "stance": s, "created_at": t} for s, t in rows]
    records.append({"protest_id": 2, "stance": "Neutral", "created_at": "2026-11-01T09:30:00+00:00"})
    counts = stance_transitions(records)
    oppose, support = LABELS.index("Oppose"), LABELS.index("Support")
    assert counts.sum() == 2  # Oppose -> Support -> Support; the lone protest-2 post adds nothing
    assert counts[oppose, support] == 1 and counts[support, support] == 1


def test_markov_summary_returns_probability_rows_and_stationary_distribution():
    summary = markov_summary(np.array([[6, 1, 1], [1, 6, 1], [1, 1, 6]]))
    for row in summary["transition_matrix"].values():
        assert abs(sum(row.values()) - 1) < 1e-3
    assert abs(sum(summary["stationary"].values()) - 1) < 1e-3
    assert all(lift > 1 for lift in summary["persistence_lift"].values())
    assert summary["independence_test"]["p_value"] < 0.05
