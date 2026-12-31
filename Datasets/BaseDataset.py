import json
import inspect
import warnings
from pathlib import Path
from abc import ABC, abstractmethod
import pandas as pd
import logging
from typing import Optional, Tuple, Union

from Datasets._types import Types, ProblemTypes, TYPES_JSON_FILE
from Datasets.DataManager import DATASET_REGISTRY

class BaseDataset(ABC):

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        if inspect.isabstract(cls):
            return

        key = cls.__name__
        if key in DATASET_REGISTRY and DATASET_REGISTRY[key] is not cls:
            raise KeyError(f"Duplicate dataset name: {key}")
        DATASET_REGISTRY[key] = cls

    def __init__(
        self,
        ds_dir: Optional[Union[str, Path]] = None,
        target_col: Optional[str] = None,
        secret: Optional[tuple[str, Optional[float]]] = None
    ):

        super().__init__()
        self.ds_name: str = self.__class__.__name__
        self.ds_dir: Path = Path(ds_dir) if ds_dir is not None else Path(self.__class__.__name__)
        self.csv_path: Path = self.ds_dir / f"{self.ds_name}.csv"
        self.types_json_path: Path = self.ds_dir / TYPES_JSON_FILE
        self.target_col: Optional[str] = target_col
        self.secret = secret
        self.problem_type: Optional[ProblemTypes] = None
        self.logger = logging.getLogger(f"{self.__class__.__name__}")

        # Load types and preprocess dataframe
        if not self.is_csv_json_exists():
            self.df, self.types = self._create_dataset()
            self._run_preprocess()
            self.df.to_csv(self.csv_path, index=False)
            with open(self.types_json_path, "w", encoding="utf-8") as f:
                json.dump({k: v.value for k, v in self.types.items()}, f, ensure_ascii=False, indent=4)
        else:
            self.df = pd.read_csv(self.csv_path)
            self.types = self._load_types()

            self.df = pd.read_csv(
                self.csv_path,
                dtype={
                    col: t.pandas_dtype
                    for col, t in self.types.items()
                },
            )

        if self.df.isna().any().any():
            warnings.warn("Dataframe contains missing values", UserWarning)

        # Define problem type
        if self.target_col is not None:
            if self.target_col not in self.types.keys():
                raise ValueError(f"Target column {self.target_col} not found in dataframe")
            
            else:
                if self.types[self.target_col] != Types.CATEGORY:
                    self.problem_type = ProblemTypes.REGRESSION
                
                else:
                    n_target_unique = self.df[self.target_col].nunique()

                    if n_target_unique == 2:
                        self.problem_type = ProblemTypes.BINCLASS
                    elif n_target_unique > 2:
                        self.problem_type = ProblemTypes.MULTICLASS
                    else:
                        raise ValueError(f"Target column {self.target_col} has only {n_target_unique} unique value, which is not valid for classification")

        # Prepare category transform
        self.category_mapping: dict[str, dict[str, str]] = {}
        self.category_inv_mapping: dict[str, dict[str, str]] = {}
        self._prepare_category_transform()


    @abstractmethod
    def _create_dataset(self) -> Tuple[pd.DataFrame, dict[str, Types]]:
        pass

    @abstractmethod
    def _check_plausibility(self, df: pd.DataFrame) -> pd.Series:
        pass

    def get_dataframe(self, apply_category_transform: bool = True) -> pd.DataFrame:
        if apply_category_transform:
            return self.transform_category(self.df)
        else:
            return self.df.copy()
    
    def get_types(self) -> dict[str, Types]:
        return self.types.copy()

    def get_problem_type(self) -> Optional[ProblemTypes]:
        return self.problem_type

    def get_target_col(self) -> Optional[str]:
        return self.target_col

    def get_secret(self) -> Optional[tuple[str, Optional[float]]]:
        return self.secret

    def is_csv_json_exists(self) -> bool:
        return self.csv_path.exists() and self.types_json_path.exists()

    def _load_types(self) -> dict[str, Types]:

        with open(self.types_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError("Types json must be a dictionary")
        
        col_list = self.df.columns.tolist()
        possible_types = [e.value for e in Types]
        types = {}

        if set(col_list) != set(data.keys()):
            raise ValueError("Columns in dataframe and types json do not match.")

        for k, v in data.items():

            if not isinstance(v, str):
                raise ValueError(f"Invalid type '{v}' for column '{k}'. Type must be a string")
            
            if v not in possible_types:
                raise ValueError(f"Invalid type '{v}' for column '{k}'. Type must be one of: [{possible_types}]")
        
            types[k] = Types(v)

        return types

    def _run_preprocess(self):

        self._sort_columns_by_uniqueness()

        for col, t in self.types.items():
            self.df[col] = self.df[col].astype(t.pandas_dtype)

        plausibility = self._check_plausibility(self.df.copy())
        if not plausibility.all():
            raise ValueError("Dataframe is not plausible")

    def _sort_columns_by_uniqueness(self):

        category_cols = [col for col in self.df.columns if self.types[col] == Types.CATEGORY]
        numerical_cols = [col for col in self.df.columns if self.types[col].is_numeric]
        
        category_cols_sorted = sorted(
            category_cols, 
            key=lambda x: self.df[x].nunique(), 
            reverse=False
        )

        numerical_cols_sorted = sorted(
            numerical_cols, 
            key=lambda x: self.df[x].nunique(),
            reverse=False
        )
        
        sorted_cols = category_cols_sorted + numerical_cols_sorted
        
        self.df = self.df[sorted_cols]
        self.types = {col: self.types[col] for col in sorted_cols}

    def _prepare_category_transform(self):

        for col, col_type in self.types.items():

            if col_type != Types.CATEGORY:
                continue

            cats = pd.Index(self.df[col].dropna().astype("string").unique()).sort_values()

            m = {v: str(i) for i, v in enumerate(cats)}
            inv = {i: v for v, i in m.items()}

            self.category_mapping[col] = m
            self.category_inv_mapping[col] = inv


    def transform_category(self, df: pd.DataFrame) -> pd.DataFrame:

        df_copy = df.copy()

        for col, col_type in self.types.items():
            if col_type != Types.CATEGORY:
                continue

            valid_mask = df_copy[col].notna()
            df_copy[col] = df_copy[col].astype(object)
            df_copy.loc[valid_mask, col] = df_copy.loc[valid_mask, col].astype("string").map(self.category_mapping[col])

            if df_copy.loc[valid_mask, col].isna().any():
                raise ValueError(f"Unknown category found in column '{col}'.")

        return df_copy
    
    def inverse_transform_category(self, df: pd.DataFrame) -> pd.DataFrame:

        df_copy = df.copy()

        for col, col_type in self.types.items():
            if col_type != Types.CATEGORY:
                continue

            valid_mask = df_copy[col].notna()
            df_copy[col] = df_copy[col].astype(object)
            df_copy.loc[valid_mask, col] = df_copy.loc[valid_mask, col].astype("string").map(self.category_inv_mapping[col])

            if df_copy.loc[valid_mask, col].isna().any():
                raise ValueError(f"Unknown encoded category found in column '{col}'.")

        return df_copy
