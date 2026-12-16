"""Data preprocessing, gradient boosting and a random forest implementation."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def load_data(path=None):
    """Use the mini dataset first unless a specific file was requested."""
    if path is None:
        root = Path(__file__).resolve().parents[1]
        for filename in [
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv",
        ]:
            if (root / filename).is_file():
                path = root / filename
                break
        else:
            raise FileNotFoundError("No student CSV in project root or datasets/")

    # Let pandas detect the separator. Only the full CSV uses semicolons.
    return pd.read_csv(path, sep=None, engine="python")


def summary_stats():
    """Report the average final grade and median number of absences."""
    df = load_data()
    return {"mean_G3": df.G3.mean(), "median_absences": df.absences.median()}


def compute_correlations():
    """Compute Pearson correlations between the numeric columns."""
    return load_data().corr(numeric_only=True)


def split_features_target(df):
    """Use G3 to label students, then leave all three grades out of the inputs."""
    if df.G3.isna().any():
        raise ValueError("Cannot assign risk without a final grade")
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    y = (df.G3 < 10).astype(int).rename("at_risk")
    return X, y


def build_preprocessor(X):
    """Fill in missing values, scale numbers and one-hot encode categories."""
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in X if column not in numeric_columns]

    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler(clip=True)),
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, categorical_columns),
    ])


def preprocess_data(df):
    """Return encoded features and the at-risk label."""
    X, y = split_features_target(df)
    preprocessor = build_preprocessor(X).set_output(transform="pandas")
    processed = preprocessor.fit_transform(X)
    processed["at_risk"] = y
    return processed


def train_gb_pipeline(X_train=None, y_train=None):
    """Fit the preprocessing steps and the boosting model together."""
    if X_train is None:
        X_train, y_train = split_features_target(load_data())
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                GradientBoostingClassifier(
                    max_depth=1, learning_rate=0.05, random_state=42
                ),
            ),
        ]
    ).fit(X_train, y_train)


class DecisionTree:
    """Each leaf stores the share of students there who scored below 10."""

    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None
        self._rng = None

    def fit(self, X, y):
        """Grow a tree using the training rows and their binary labels."""
        self.tree = self._grow(np.asarray(X, float), np.asarray(y, int), 0)
        return self

    def _grow(self, X, y, depth):
        risk_rate = y.mean()
        if risk_rate in (0, 1) or (
            self.max_depth is not None and depth >= self.max_depth
        ):
            return risk_rate
        split = self._best_split(X, y)
        if split is None:
            return risk_rate
        feature, threshold = split
        goes_left = X[:, feature] <= threshold
        left_child = self._grow(X[goes_left], y[goes_left], depth + 1)
        right_child = self._grow(X[~goes_left], y[~goes_left], depth + 1)
        return feature, threshold, left_child, right_child

    def _best_split(self, X, y):
        """Find the split that lowers Gini impurity the most."""
        num_students = len(y)
        risk_rate = y.mean()
        features = np.arange(X.shape[1])
        if self._rng is not None:
            # Trees in the forest only try a random subset of features at each split.
            features = self._rng.choice(
                features, max(1, int(np.sqrt(len(features)))), replace=False
            )

        # Sort students by each feature to find candidate split points.
        values = X[:, features]
        sorted_rows = values.argsort(axis=0)
        sorted_values = np.take_along_axis(values, sorted_rows, axis=0)
        # Keep a running count of at-risk students so we don't have to
        # count them again for every possible split.
        left_positive = y[sorted_rows].cumsum(axis=0)[:-1]
        right_positive = y.sum() - left_positive
        left_size = np.arange(1, num_students)[:, None]
        # Every split shares the 2 / num_students factor, so leave it out.
        split_cost = left_positive * (1 - left_positive / left_size) + right_positive * (
            1 - right_positive / (num_students - left_size)
        )
        # A threshold can't separate two students with the same value.
        split_cost[sorted_values[:-1] == sorted_values[1:]] = np.inf
        split_index, feature_index = np.unravel_index(
            split_cost.argmin(), split_cost.shape
        )
        parent_cost = num_students * risk_rate * (1 - risk_rate)
        if split_cost[split_index, feature_index] >= parent_cost - 1e-12:
            return None
        lower = sorted_values[split_index, feature_index]
        upper = sorted_values[split_index + 1, feature_index]
        threshold = (lower + upper) / 2
        return features[feature_index], threshold

    def predict(self, X):
        """Follow the split rules until a leaf gives its majority label."""

        def predict_row(row):
            node = self.tree
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            return int(node > 0.5)

        return np.array([predict_row(row) for row in np.asarray(X)])


class RandomForest:
    """Train each tree on a new sample and let the trees vote."""

    def __init__(
        self, n_estimators=10, max_depth=None, sample_size=None, random_state=42
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Train independent trees on class-balanced bootstrap samples."""
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        groups = [np.flatnonzero(y == label) for label in np.unique(y)]
        sample_size = self.sample_size or len(y)
        for _ in range(self.n_estimators):
            # Give both classes the same number of draws. If there's an extra
            # draw, pick which class gets it at random.
            per_class, remainder = divmod(sample_size, len(groups))
            quotas = np.full(len(groups), per_class)
            extra_classes = rng.permutation(len(groups))[:remainder]
            quotas[extra_classes] += 1
            rows = np.concatenate(
                [
                    rng.choice(group, count, replace=True)
                    for group, count in zip(groups, quotas)
                ]
            )
            tree = DecisionTree(self.max_depth)
            tree._rng = rng
            self.trees.append(tree.fit(X[rows], y[rows]))
        return self

    def predict_proba(self, X):
        """Return the share of votes for each class, with at-risk votes last."""
        votes = np.mean([tree.predict(X) for tree in self.trees], axis=0)
        return np.column_stack([1 - votes, votes])

    def predict(self, X):
        """Pick the class with the most votes; ties go to class zero."""
        return self.predict_proba(X).argmax(axis=1)
