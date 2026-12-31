from abc import ABC, abstractmethod
import logging
import pandas as pd

from Datasets._types import Types


class BaseMetric(ABC):
    """
    Abstract base class for all metrics.
    
    Metrics evaluate the quality of synthetic data by comparing it with the original data.
    Each metric should implement the calculate method.
    """

    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(f"{self.__class__.__name__}")

    def evaluate(self, original: pd.DataFrame, synthetic: pd.DataFrame, 
                 types: dict[str, Types] = None) -> dict:
        """
        Public method to evaluate the metric.
        
        Args:
            original (pd.DataFrame): Original dataset
            synthetic (pd.DataFrame): Synthetic dataset
            types (dict[str, Types]): Column types dictionary. If None, will be inferred.
            
        Returns:
            dict: Metric scores with keys as metric names and values as scores
        """
        if original.empty or synthetic.empty:
            raise ValueError("original and synthetic dataframes cannot be empty")
        
        if set(original.columns) != set(synthetic.columns):
            raise ValueError("original and synthetic must have the same columns")
        
        # If types not provided, try to infer them
        if types is None:
            types = self._infer_types(original)
        
        if set(types.keys()) != set(original.columns):
            raise ValueError("types keys must match dataframe columns")
        
        return self._calculate(original=original.copy(), synthetic=synthetic.copy(), types=types.copy())

    def _infer_types(self, df: pd.DataFrame) -> dict[str, Types]:
        """
        Infer column types from dataframe.
        
        Args:
            df (pd.DataFrame): Dataframe to infer types from
            
        Returns:
            dict[str, Types]: Inferred column types
        """
        types = {}
        for col in df.columns:
            if df[col].dtype == 'object':
                types[col] = Types.CATEGORY
            elif df[col].dtype in ['float64', 'float32']:
                types[col] = Types.REAL
            elif df[col].dtype in ['int64', 'int32']:
                # Treat as integer, but could be category if few unique values
                types[col] = Types.INTEGER
            else:
                types[col] = Types.CATEGORY
        return types

    @abstractmethod
    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame, 
                   types: dict[str, Types]) -> dict:
        """
        Abstract method to calculate the metric.
        Subclasses must implement this method.
        
        Args:
            original (pd.DataFrame): Original dataset
            synthetic (pd.DataFrame): Synthetic dataset
            types (dict[str, Types]): Column types
            
        Returns:
            dict: Dictionary with metric scores (e.g., {'score': 0.95, 'details': ...})
        """
        pass