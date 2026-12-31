from pathlib import Path
import pandas as pd

from Datasets.UCIDataset import UCIDataset
from Datasets._types import Types

class Shoppers(UCIDataset):

    def __init__(self):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent,
            uci_id=468,
            update_types={
                "Administrative_Duration": Types.REAL,
                "Informational_Duration": Types.REAL,
                "ProductRelated_Duration": Types.REAL,
                "PageValues": Types.REAL,
                "SpecialDay": Types.INTEGER,
                "Month": Types.CATEGORY,
                "OperatingSystems": Types.CATEGORY,
                "Browser": Types.CATEGORY,
                "Region": Types.CATEGORY,
                "TrafficType": Types.CATEGORY
            },
            target_col="Revenue",
            secret=("Revenue", None),
        )

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        df["SpecialDay"] = df["SpecialDay"] * 10
        df["SpecialDay"] = df["SpecialDay"].astype(int)

        return df

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:
        
        violations = (
            ((df["Administrative"] == 0) & (df["Administrative_Duration"] > 0)) |
            ((df["Informational"] == 0) & (df["Informational_Duration"] > 0)) |
            ((df["ProductRelated"] == 0) & (df["ProductRelated_Duration"] > 0))
        )

        return ~violations
