import json
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Union
from pathlib import Path
from abc import abstractmethod

from ucimlrepo import fetch_ucirepo

from Datasets._types import Types
from Datasets.BaseDataset import BaseDataset

DEFAULT_MISSING_VALUES = {"?"}

def map_uci_type_to_types(t: str) -> Types:

    t = (t or "").strip().lower()

    if t in {"integer", "int"}:
        return Types.INTEGER

    if t in {"continuous", "real", "numeric", "float", "double"}:
        return Types.REAL

    return Types.CATEGORY


class UCIDataset(BaseDataset):

    def __init__(
        self,
        ds_dir: Union[str, Path],
        uci_id: int,
        selected_cols: Optional[list[str]] = None,
        update_types: Optional[dict[str, Types]] = None,
        target_col: Optional[str] = None,
        secret: Optional[tuple[str, Optional[float]]] = None,
    ):

        if update_types is None:
            update_types = {}
        
        self.uci_id: int = uci_id
        self.selected_cols: Optional[list[str]] = selected_cols
        self.update_types: dict[str, Types] = update_types
        super().__init__(ds_dir=ds_dir, target_col=target_col, secret=secret)

    def _create_dataset(self) -> Tuple[pd.DataFrame, dict[str, Types]]:
        
        # Unpacking
        self.logger.info(f"Fetching dataset {self.uci_id} from UCI.")
        ds_dotdict = fetch_ucirepo(id=self.uci_id)
        df = pd.concat([ds_dotdict.data.features, ds_dotdict.data.targets], axis=1)

        self.logger.info(f"Dataset {self.uci_id} fetched from UCI, shape: {df.shape}.")

        if self.selected_cols is not None:
            self.logger.info(f"Selecting columns: {self.selected_cols}.")
            df = df[self.selected_cols]

        self.logger.info(f"Before dropping missing values: {len(df)}.")

        m = ds_dotdict.metadata.get("missing_values_symbol", None)

        if m is None:
            na_values = set()
        elif isinstance(m, str):
            na_values = {m}
        else:
            na_values = set(m)

        na_values |= DEFAULT_MISSING_VALUES
        na_values = list(na_values)

        self.logger.info(f"Selected Missing Value Symbols: {na_values}.")

        # drop missing
        df = df.replace(na_values, np.nan)
        df = df.dropna()

        self.logger.info(f"After dropping missing values: {len(df)}.")

        # Preprocess
        df = self._preprocess(df.copy())

        # Types
        vars_df = ds_dotdict.variables.copy()

        if "name" in vars_df.columns:
            meta = vars_df.set_index("name")
        else:
            meta = None
        
        if "type" in vars_df.columns:
            type_col = "type"
        elif "data_type" in vars_df.columns:
            type_col = "data_type"
        else:
            type_col = None

        for col in self.update_types:
            if col not in df.columns:
                raise ValueError(f"Column {col} not found in dataframe.")
        
        types: dict[str, Types] = {}
        for col in df.columns:

            if col in self.update_types:
                types[col] = self.update_types[col]
                continue

            if meta is not None and type_col is not None and col in meta.index:
                uci_t = meta.loc[col, type_col]
                types[col] = map_uci_type_to_types(str(uci_t))

            else:
                if pd.api.types.is_integer_dtype(df[col]):
                    types[col] = Types.INTEGER
                elif pd.api.types.is_float_dtype(df[col]):
                    types[col] = Types.REAL
                else:
                    types[col] = Types.CATEGORY
            
        return df, types

    @abstractmethod
    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        pass