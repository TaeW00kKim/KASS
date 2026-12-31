from pathlib import Path
import pandas as pd

from Datasets.UCIDataset import UCIDataset
from Datasets._types import Types

class Taiwan(UCIDataset):

    def __init__(self, ds_dir=None):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent if ds_dir is None else ds_dir,
            uci_id=572,
            update_types={
                " Net Income Flag": Types.CATEGORY,
                " Liability-Assets Flag": Types.CATEGORY,
                "Bankrupt?": Types.CATEGORY
            },
            target_col="Bankrupt?",
            secret=("Bankrupt?", None),
        )

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series([True] * len(df))
