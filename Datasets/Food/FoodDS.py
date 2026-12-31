from typing import Tuple
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from Datasets._types import Types
from Datasets.BaseDataset import BaseDataset

class Food(BaseDataset):

    def __init__(self):
        super().__init__(
            ds_dir=Path(__file__).resolve().parent,
            target_col="SUMMAT_CD",
            secret=("SUMMAT_CD", None),
        )

    def _create_dataset(self) -> Tuple[pd.DataFrame, dict[str, Types]]:
        
        # Load raw dataframe
        raw_df_path = self.ds_dir / "raw" / "2023_MDIS_raw.csv"
        raw_df = pd.read_csv(raw_df_path)

        # Define column names
        raw_col = [
            "Gender",
            "StartYear",
            "StartMonth",
            "MAJOR_IND_CD",
            "MIDDLE_IND_CD",
            "EMP_T",
            "EMP_M",
            "EMP_F",
            "WORKER_T",
            "WORKER_M",
            "WORKER_F",
            "SUMMAT_CD"
        ]
        raw_df.columns = raw_col

        # Preprocess raw dataframe
        raw_df['BIS_MNTH'] = (2023 - raw_df['StartYear']) * 12 + (12 - raw_df['StartMonth']) + 1
        raw_df = raw_df.drop(columns=["MAJOR_IND_CD", "MIDDLE_IND_CD", "StartYear", "StartMonth"])
        raw_df['Gender'] = raw_df['Gender'].map({1: "Male", 2: "Female"})

        # Restore missing values using constraints ( + Drop NaN rows )
        restored_df = self._restore_missing_values(raw_df)
        restored_df = restored_df.dropna()
        restored_df = restored_df.reset_index(drop=True)

        # Convert column types to int or string
        types = {}

        for col in restored_df.columns:
            if col in ["Gender", "SUMMAT_CD"]:
                types[col] = Types.CATEGORY

            else:
                types[col] = Types.INTEGER
        # resampling
        sampled_df = restored_df.sample(n=20000, random_state=42).reset_index(drop=True)

        return sampled_df, types

    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:

        violations = (
            (df['EMP_T'] != df['EMP_M'] + df['EMP_F']) |
            (df['WORKER_T'] != df['WORKER_M'] + df['WORKER_F']) |
            (df['EMP_T'] > df['WORKER_T']) |
            (df['EMP_M'] > df['WORKER_M']) |
            (df['EMP_F'] > df['WORKER_F']) |
            ((df['WORKER_M'] == 0) & (df['Gender'] == 'Male')) |
            ((df['WORKER_F'] == 0) & (df['Gender'] == 'Female'))
        )

        return ~violations

    def _restore_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        for idx in tqdm(df.index):
            row = df.loc[idx]

            if row[['EMP_T', 'EMP_M', 'EMP_F', 'WORKER_T', 'WORKER_M', 'WORKER_F']].isna().sum() == 0:
                continue

            if row[['EMP_T', 'EMP_M', 'EMP_F']].isna().sum() > 1:
                continue

            else:
                if pd.isna(row['EMP_T']):
                    df.loc[idx, 'EMP_T'] = row['EMP_M'] + row['EMP_F']

                elif pd.isna(row['EMP_M']):
                    df.loc[idx, 'EMP_M'] = row['EMP_T'] - row['EMP_F']

                elif pd.isna(row['EMP_F']):
                    df.loc[idx, 'EMP_F'] = row['EMP_T'] - row['EMP_M']

            if row[['WORKER_T', 'WORKER_M', 'WORKER_F']].isna().sum() > 1:
                continue

            else:
                if pd.isna(row['WORKER_T']):
                    df.loc[idx, 'WORKER_T'] = row['WORKER_M'] + row['WORKER_F']

                elif pd.isna(row['WORKER_M']):
                    df.loc[idx, 'WORKER_M'] = row['WORKER_T'] - row['WORKER_F']
                    
                elif pd.isna(row['WORKER_F']):
                    df.loc[idx, 'WORKER_F'] = row['WORKER_T'] - row['WORKER_M']

        return df
