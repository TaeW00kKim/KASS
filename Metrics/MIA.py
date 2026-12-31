import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from Datasets._types import Types
from Metrics.BaseMetric import BaseMetric


class MIA(BaseMetric):
    """Ensemble-MIA's Classifier attack with synthetic-fitted One-hot encoding.

    Fit a Random Forest on reference=0 and synthetic=1; score train members and
    held-out non-members by their synthetic-class probability. Reuse an instance
    for the same train/test data and types. test_df must already be randomly
    ordered before the contiguous reference/non-member split.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        types: dict[str, Types],
        reference_ratio: float = 0.5,
    ):
        super().__init__()
        n_member = len(train_df)
        self.n_reference = int(np.ceil(len(test_df) * reference_ratio))
        n_non_member = len(test_df) - self.n_reference
        self.categorical = [col for col in types if types[col] == Types.CATEGORY]
        self.numerical = [col for col in types if types[col] != Types.CATEGORY]

        self.reference_df = test_df.iloc[:self.n_reference].copy()
        self.target_df = pd.concat(
            [train_df, test_df.iloc[self.n_reference:]], ignore_index=True,
        )
        self.individual = pd.DataFrame({
            "row_id": np.r_[np.arange(n_member), np.arange(self.n_reference, len(test_df))],
            "membership": np.r_[np.ones(n_member, dtype=int), np.zeros(n_non_member, dtype=int)],
        })

    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
                   types: dict[str, Types]) -> dict:
        preprocess = ColumnTransformer([
            ("numerical", StandardScaler(), self.numerical),
            ("categorical", OneHotEncoder(
                handle_unknown="ignore", sparse_output=False,
            ), self.categorical),
        ])
        synthetic_x = preprocess.fit_transform(synthetic)
        reference_x = preprocess.transform(self.reference_df)
        target_x = preprocess.transform(self.target_df)

        train_x = np.concatenate([reference_x, synthetic_x])
        train_y = np.r_[
            np.zeros(self.n_reference, dtype=int),
            np.ones(len(synthetic), dtype=int),
        ]
        model = RandomForestClassifier(random_state=67)
        model.fit(train_x, train_y)
        score = model.predict_proba(target_x)[:, 1]

        individual = self.individual.copy()
        individual["score"] = score

        return {
            "MIA:AUROC": float(roc_auc_score(individual["membership"], score)),
            "individual": individual,
        }
