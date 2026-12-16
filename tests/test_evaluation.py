import numpy as np
import pandas as pd

from evaluate import choose_rule, metrics


def test_unhelpful_network_can_be_excluded():
    y = np.array([0, 0, 1, 1])
    trees = np.array([0.1, 0.2, 0.6, 0.8])
    worse_transformer_scores = 1 - trees
    assert choose_rule(y, trees, worse_transformer_scores, [0, 0.5]) == (0, 0.5)


def test_metrics_use_fold_cutoffs_and_original_ranking():
    records = pd.DataFrame(
        {
            "repeat": [0, 0, 0, 0],
            "model": ["blend"] * 4,
            "actual": [0, 1, 0, 1],
            "score": [0.2, 0.3, 0.4, 0.6],
            "cutoff": [0.2, 0.2, 0.4, 0.4],
        }
    )
    result = metrics(records).iloc[0]
    assert result.F1 == 1
    assert result.AUC == 0.75
