from Datasets.BaseDataset import BaseDataset
from Metrics.BaseMetric import BaseMetric
from Datasets._types import Types
import pandas as pd

class Plausibility(BaseMetric):
    
    def __init__(self, ds: BaseDataset):
        super().__init__()
        self.ds = ds
    
    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
               types: dict[str, Types]) -> dict:

        violations = ~self.ds._check_plausibility(synthetic)
        cnt = violations.sum()

        return {
            'violation_count': int(cnt),
            'violation_ratio': float(cnt / len(synthetic))
        }