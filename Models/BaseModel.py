from abc import ABC, abstractmethod
import logging
import pandas as pd
import inspect

from Datasets._types import Types
from Models.ModelManager import MODEL_REGISTRY

class BaseModel(ABC):

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        if inspect.isabstract(cls):
            return

        key = cls.__name__
        if key in MODEL_REGISTRY and MODEL_REGISTRY[key] is not cls:
            raise KeyError(f"Duplicate Model Name: {key}")
        MODEL_REGISTRY[key] = cls

    def __init__(self, save_dir: str):
        super().__init__()
        self.save_dir = save_dir
        self._is_fitted = False
        self.logger = logging.getLogger(f"{self.__class__.__name__}")

    def fit(self, df: pd.DataFrame, types: dict[str, Types]):

        if set(df.columns) != set(types.keys()):
            raise ValueError("df.columns and types.keys() mismatch.")

        self._fit(df=df.copy(), types=types.copy())
        self._is_fitted = True

    def generate(self, n: int) -> pd.DataFrame:
        
        if not self._is_fitted:
            raise ValueError("Model is not fitted yet")

        return self._generate(n=n)

    @abstractmethod
    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):
        pass

    @abstractmethod
    def _generate(self, n: int) -> pd.DataFrame:
        pass