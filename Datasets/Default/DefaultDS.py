from pathlib import Path
import pandas as pd

from Datasets.UCIDataset import UCIDataset
from Datasets._types import Types

class Default(UCIDataset):

    def __init__(self):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent,
            uci_id=350,
            update_types={
                "X1": Types.INTEGER,
                "X2": Types.CATEGORY,
                "X3": Types.CATEGORY,
                "X4": Types.CATEGORY,
                "X6": Types.CATEGORY,
                "X7": Types.CATEGORY,
                "X8": Types.CATEGORY,
                "X9": Types.CATEGORY,
                "X10": Types.CATEGORY,
                "X11": Types.CATEGORY,
                "Y": Types.CATEGORY
            },
            target_col="Y",
            secret=("Y", None),
        )

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        df["X1"] = df["X1"] * 0.0001
        df["X1"] = df["X1"].astype(int)
        df["X2"] = df["X2"].map({1: "Male", 2: "Female"})
        df["X3"] = df["X3"].map({1: "GraduateSchool", 2: "University", 3: "HighSchool", 4: "Others"}).fillna("Others")
        df["X4"] = df["X4"].map({1: "Married", 2: "Single", 3: "Others"}).fillna("Others")
        df["Y"] = df["Y"].map({1: "Default", 0: "Non-Default"})

        return df

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series([True] * len(df))
