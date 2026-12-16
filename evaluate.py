"""Run the Phase 1 and Phase 2 experiments and save the results."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

from student_project.student_project import (
    RandomForest,
    load_data,
    split_features_target,
    train_gb_pipeline,
)


FOLDS = 5


def score_fold(X_train, y_train, X_test, full):
    """Run the two baseline models and, on the full dataset, the Transformer."""
    boosting = train_gb_pipeline(X_train, y_train)

    # Share the preprocessing already fitted by boosting on this training fold.
    preprocessor = boosting.named_steps["preprocessor"]
    encoded_train = preprocessor.transform(X_train)
    encoded_test = preprocessor.transform(X_test)

    if full:
        forest = RandomForest(n_estimators=51, max_depth=4)
    else:
        forest = RandomForest(n_estimators=5, max_depth=4, sample_size=64)
    forest.fit(encoded_train, y_train)
    scores = {
        "Boosting": boosting.predict_proba(X_test)[:, 1],
        "Forest": forest.predict_proba(encoded_test)[:, 1],
    }

    if full:
        from transformer import TabularTransformer

        # A zero count can carry different information from a small positive count.
        # Let attention use that distinction while keeping the original counts.
        def add_zero_indicators(rows, encoded):
            counts = rows[["absences", "failures"]]
            return np.column_stack([encoded, counts.eq(0).to_numpy(dtype=float)])

        train_inputs = add_zero_indicators(X_train, encoded_train)
        test_inputs = add_zero_indicators(X_test, encoded_test)
        center = train_inputs.mean(axis=0)
        scale = train_inputs.std(axis=0).clip(min=0.1)

        transformer = TabularTransformer(train_inputs.shape[1])
        transformer.fit((train_inputs - center) / scale, y_train.to_numpy())
        scores["Transformer"] = transformer.predict_risk((test_inputs - center) / scale)
        scores["Two trees"] = (scores["Boosting"] + scores["Forest"]) / 2
    return scores


def choose_rule(y, trees, network, weights):
    """Use inner-fold predictions to select a blend and F1 cutoff."""
    best_f1 = -1
    for weight in weights:
        scores = (1 - weight) * trees + weight * network
        for cutoff in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20):
            flags = scores > cutoff
            true_positives = np.sum(flags & (y == 1))
            denominator = flags.sum() + y.sum()
            f1 = 2 * true_positives / denominator if denominator else 0.0
            if f1 > best_f1:
                best_f1 = f1
                rule = (weight, cutoff)
    return rule


def tune(X, y):
    """Tune both models using the same inner cross-validation predictions."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    trees = np.empty(len(y))
    network = np.empty(len(y))
    for train, valid in inner.split(X, y):
        scores = score_fold(X.iloc[train], y.iloc[train], X.iloc[valid], full=True)
        trees[valid] = scores["Two trees"]
        network[valid] = scores["Transformer"]
    return {
        "Tuned trees": choose_rule(y.to_numpy(), trees, network, [0]),
        "Tuned blend": choose_rule(y.to_numpy(), trees, network, [0, 0.15, 1 / 3, 0.5]),
    }


def evaluate(df, splits, full):
    """Fit on raw training rows and retain one score per held-out student and model."""
    X, y = split_features_target(df)
    records = []
    for fold, (train, test) in enumerate(splits):
        X_train, X_test = X.iloc[train], X.iloc[test]
        y_train = y.iloc[train]
        rules = {}
        if full:
            # Keep the original comparison separate from the tuning experiment.
            rules["Equal blend"] = (1 / 3, 0.5)
            rules.update(tune(X_train, y_train))
        scores = score_fold(X_train, y_train, X_test, full)
        for name, (weight, _) in rules.items():
            tree_scores = scores["Two trees"]
            transformer_scores = scores["Transformer"]
            scores[name] = (1 - weight) * tree_scores + weight * transformer_scores
        repeat, fold_number = divmod(fold, FOLDS)
        for name, model_scores in scores.items():
            default_weight = 1.0 if name == "Transformer" else 0.0
            weight, cutoff = rules.get(name, (default_weight, 0.5))
            for row, score in zip(test, model_scores):
                records.append(
                    (repeat, fold_number, row, name, y.iloc[row], score, weight, cutoff)
                )
    return pd.DataFrame(
        records,
        columns=[
            "repeat",
            "fold",
            "row",
            "model",
            "actual",
            "score",
            "weight",
            "cutoff",
        ],
    )


def metrics(data):
    """Pool the held-out folds before calculating each repeat’s metrics."""
    rows = []
    for (repeat, model), group in data.groupby(["repeat", "model"]):
        y = group.actual
        predicted = group.score > group.cutoff
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append(
            [
                repeat,
                model,
                f1_score(y, predicted),
                roc_auc_score(y, group.score),
                tn,
                fp,
                fn,
                tp,
            ]
        )
    return pd.DataFrame(
        rows, columns=["repeat", "model", "F1", "AUC", "TN", "FP", "FN", "TP"]
    )


if __name__ == "__main__":
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    mini = load_data()
    split = train_test_split(
        np.arange(len(mini)),
        stratify=split_features_target(mini)[1],
        random_state=42,
        test_size=0.3,
    )
    mini_metrics = metrics(evaluate(mini, [split], full=False))
    print(mini_metrics)
    mini_metrics.to_csv(results_dir / "mini.csv", index=False)
    df = load_data("datasets/student-mat.csv")
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=5, random_state=42)
    predictions = evaluate(df, cv.split(df, split_features_target(df)[1]), full=True)
    assert predictions.groupby(["repeat", "model"]).row.nunique().eq(len(df)).all()
    predictions.to_csv(results_dir / "predictions.csv", index=False)
    summary = metrics(predictions)
    summary.to_csv(results_dir / "metrics.csv", index=False)
    print(summary.groupby("model").mean())
