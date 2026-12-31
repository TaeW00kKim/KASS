import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from Datasets._types import Types
from Metrics.BaseMetric import BaseMetric


class AIA(BaseMetric):
    """Tree-based attribute inference with empirical success rates.

    secret is a (column, tolerance) pair. Numeric secrets use an absolute
    tolerance; categorical secrets use exact matching. aux_cols=None uses all
    other columns. The baseline samples synthetic secret values with replacement.
    """

    def __init__(
        self,
        test_df: pd.DataFrame,
        secret: tuple[str, float | None],
        aux_cols: list[str] = None,
        seed: int = 67,
        max_depth: int = 5,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: str | int | float = "sqrt",
    ):
        super().__init__()
        self.secret = secret
        self.test_df = test_df.copy()
        self.aux_cols = aux_cols
        self.seed = seed
        self.tree_params = dict(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=seed,
        )

    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
                   types: dict[str, Types]) -> dict:
        rng = np.random.default_rng(self.seed)
        secret, tolerance = self.secret
        targets = pd.concat([original, self.test_df], ignore_index=True)
        n_train, n_control = len(original), len(self.test_df)

        known = [col for col in (types if self.aux_cols is None else self.aux_cols)
                 if col != secret]
        categorical = types[secret] == Types.CATEGORY
        cat_cols = [col for col in known if types[col] == Types.CATEGORY]
        num_cols = [col for col in known if types[col] != Types.CATEGORY]

        preprocess = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ])
        tree = DecisionTreeClassifier if categorical else DecisionTreeRegressor
        model = Pipeline([
            ("preprocess", preprocess),
            ("tree", tree(**self.tree_params)),
        ])

        target = synthetic[secret].astype(str if categorical else float)
        model.fit(synthetic[known], target)

        actual = targets[secret].to_numpy(dtype=str if categorical else float)
        prediction = model.predict(targets[known])
        baseline = rng.choice(target.to_numpy(), size=len(targets), replace=True)

        if categorical:
            success, baseline_success = prediction == actual, baseline == actual
        else:
            success = np.abs(prediction - actual) <= tolerance
            baseline_success = np.abs(baseline - actual) <= tolerance

        individual = pd.DataFrame({
            "secret": secret,
            "split": ["train"] * n_train + ["control"] * n_control,
            "row_id": np.r_[np.arange(n_train), np.arange(n_control)],
            "actual": actual,
            "prediction": prediction,
            "success": success,
            "baseline_success": baseline_success,
        })

        return {
            "AIA:train": float(success[:n_train].mean()),
            "AIA:control": float(success[n_train:].mean()),
            "AIA:baseline": float(baseline_success[:n_train].mean()),
            "individual": individual,
        }
