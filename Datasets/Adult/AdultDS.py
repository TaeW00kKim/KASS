from pathlib import Path
import pandas as pd

from Datasets.UCIDataset import UCIDataset
from Datasets._types import Types

class Adult(UCIDataset):

    def __init__(self):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent,
            uci_id=2,
            update_types={},
            target_col="income",
            secret=("income", None),
        )
    
    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        
        violations = (
            ((df["sex"] == "Male") & (df["relationship"] == "Wife")) |
            ((df["sex"] == "Female") & (df["relationship"] == "Husband")) |
            ((df["workclass"] == "Never-worked") & (df["hours-per-week"] > 0))
        )

        df = df[~violations].copy()
        df["income"] = df["income"].str.rstrip(".")

        return df

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:
        
        violations = (
            ((df["sex"] == "Male") & (df["relationship"] == "Wife")) |
            ((df["sex"] == "Female") & (df["relationship"] == "Husband")) |
            ((df["marital-status"] == "Never-married") & (df["relationship"].isin(["Husband", "Wife"]))) |
            ((df["workclass"] == "Never-worked") & (df["hours-per-week"] > 0)) |
            ((df["marital-status"].isin(["Divorced", "Separated"])) & (df["relationship"].isin(["Husband", "Wife"])))
        )

        return ~violations
