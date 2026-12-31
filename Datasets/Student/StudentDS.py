from pathlib import Path
import pandas as pd

from Datasets.UCIDataset import UCIDataset
from Datasets._types import Types

class Student(UCIDataset):

    def __init__(self):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent,
            uci_id=697,
            update_types={
                "Marital Status": Types.CATEGORY,
                "Application mode": Types.CATEGORY,
                "Application order": Types.CATEGORY,
                "Course": Types.CATEGORY,
                "Daytime/evening attendance": Types.CATEGORY,
                "Previous qualification": Types.CATEGORY,
                "Nacionality": Types.CATEGORY,
                "Mother's qualification": Types.CATEGORY,
                "Father's qualification": Types.CATEGORY,
                "Mother's occupation": Types.CATEGORY,
                "Father's occupation": Types.CATEGORY,
                "Displaced": Types.CATEGORY,
                "Educational special needs": Types.CATEGORY,
                "Debtor": Types.CATEGORY,
                "Tuition fees up to date": Types.CATEGORY,
                "Gender": Types.CATEGORY,
                "Scholarship holder": Types.CATEGORY,
                "International": Types.CATEGORY,
                "Curricular units 1st sem (grade)": Types.REAL,
                "Curricular units 2nd sem (grade)": Types.REAL
            },
            target_col="Target",
            secret=("Target", None),
        )

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:

        violations = (
            (df["Curricular units 1st sem (credited)"] > df["Curricular units 1st sem (enrolled)"]) |
            (df["Curricular units 1st sem (approved)"] > df["Curricular units 1st sem (enrolled)"]) |
            (df["Curricular units 2nd sem (credited)"] > df["Curricular units 2nd sem (enrolled)"]) |
            (df["Curricular units 2nd sem (approved)"] > df["Curricular units 2nd sem (enrolled)"])
        )

        return ~violations
