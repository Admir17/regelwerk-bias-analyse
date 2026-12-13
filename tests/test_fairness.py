import numpy as np
import pandas as pd

from src.fairness import disparities, group_metrics
from src.models import select_top_k


def test_group_metrics_known_values():
    y = [1, 1, 0, 0, 1, 0, 0, 0]
    f = [1, 0, 1, 0, 1, 1, 0, 0]
    g = ["A", "A", "A", "A", "B", "B", "B", "B"]
    gm = group_metrics(y, f, g, n_boot=10)
    assert gm.loc["A", "selection_rate"] == 0.5
    assert gm.loc["A", "tpr"] == 0.5
    assert gm.loc["A", "fpr"] == 0.5
    assert gm.loc["B", "tpr"] == 1.0
    assert np.isclose(gm.loc["B", "fpr"], 1 / 3)


def test_disparities_reference_is_neutral():
    gm = group_metrics([1, 0, 1, 0], [1, 0, 1, 1], ["A", "A", "B", "B"], n_boot=10)
    d = disparities(gm, reference="A")
    assert d.loc["A", "selection_ratio"] == 1.0
    assert d.loc["A", "tpr_diff"] == 0.0


def test_select_top_k_picks_highest_scores():
    flagged = select_top_k([0.1, 0.9, 0.5, 0.7], k=2)
    assert flagged.tolist() == [False, True, False, True]
