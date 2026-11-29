import numpy as np
import pandas as pd
import pytest

import study_threshold
from market_making.baselines import InventoryThresholdBaseline


@pytest.mark.parametrize("threshold", [1, 4, 20])
def test_threshold_quotes_on_both_boundaries_and_between_them(threshold):
    policy = InventoryThresholdBaseline(threshold)
    for t in (0, 199):
        for q in range(-20, 21):
            quote = policy.act(q, 20, t, 200)
            if abs(q) < threshold:
                assert quote == (2, 2)
            elif q > 0:
                assert quote == (3, 1)
            else:
                assert quote == (1, 3)


@pytest.mark.parametrize("threshold", [0, 21, -1, 1.5, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        InventoryThresholdBaseline(threshold)


def test_selector_uses_mean_return_on_common_development_panel_and_breaks_exact_ties(monkeypatch):
    calls = []

    def evaluate(policy, params, seeds):
        calls.append(policy.threshold)
        assert params.zeta == 0.1
        assert seeds == range(5_000_000, 5_000_500)
        values = np.zeros(len(seeds))
        if policy.threshold in (3, 8):
            values[:] = 2.0
        elif policy.threshold == 1:
            values[0] = 600.0  # Largest single outcome, smaller mean.
        return pd.DataFrame({"penalized_return": values})

    monkeypatch.setattr(study_threshold, "evaluate_policy", evaluate)
    threshold, scores = study_threshold.select_threshold()
    assert calls == list(range(1, 21))
    assert threshold == 3
    assert scores.loc[scores["selected"], "threshold"].tolist() == [3]
    assert scores["n_eval_seeds"].eq(500).all()
