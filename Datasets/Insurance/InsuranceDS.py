from typing import Tuple
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from Datasets._types import Types
from Datasets.BaseDataset import BaseDataset

class Insurance(BaseDataset):

    def __init__(self):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent,
            target_col="CARAVAN"
        )
    
    def _create_dataset(self) -> Tuple[pd.DataFrame, dict[str, Types]]:

        # Load raw dataframe
        raw_df_path = self.ds_dir / "raw" / "Insurance.csv"
        raw_df = pd.read_csv(raw_df_path)

        type_ = ['cat','int','cat','int','cat']
        length = [1, 2, 61, 21, 1]
        col_type = dict()
        col_list = raw_df.columns.to_list()

        idx = 0
        for i,len_ in enumerate(length):
            for j in range(len_):
                
                col = col_list[idx]
                
                if type_[i] == 'cat':
                    col_type[col] = Types.CATEGORY
                if type_[i] == 'int':
                    col_type[col] = Types.INTEGER
                    
                idx = idx+1

        return raw_df, col_type

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series([True] * len(df))