from Metrics.BaseMetric import BaseMetric
from Datasets._types import Types
import numpy as np
import pandas as pd

from sklearn.preprocessing import KBinsDiscretizer

class ReplicatedUniques(BaseMetric):
    
    def __init__(self):
        super().__init__()

    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
               types: dict[str, Types]) -> dict:
        
        result = {}

        n = len(original)
        n_bins = int(2.0 * np.cbrt(n))

        # Binning continuous and integer columns
        for col, col_type in types.items():

            valid_col = original[col].dropna()
            nunique_vals = valid_col.value_counts()
            unique_ratio = len(nunique_vals) / len(valid_col)
            single_ratio = (nunique_vals == 1).sum() / len(nunique_vals)

            if col_type.is_numeric and unique_ratio >= 0.5 and single_ratio >= 0.5:

                org_x = original[col].to_numpy(dtype=float)
                syn_x = synthetic[col].to_numpy(dtype=float)

                org_valid = ~np.isnan(org_x)
                syn_valid = ~np.isnan(syn_x)

                kbins = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="kmeans")
                kbins.fit(org_x[org_valid].reshape(-1, 1))

                org_binned = np.full(len(org_x), np.nan)
                syn_binned = np.full(len(syn_x), np.nan)

                org_binned[org_valid] = kbins.transform(org_x[org_valid].reshape(-1, 1)).ravel()

                syn_binned[syn_valid] = kbins.transform(syn_x[syn_valid].reshape(-1, 1)).ravel()

                original[col] = org_binned
                synthetic[col] = syn_binned
        
        # Calculate UIO
        uio_df = original.drop_duplicates(keep=False)
        num_uio = len(uio_df)
        result["UIO_BIN"] = num_uio

        if num_uio == 0:
            return result

        # Calculate UIOIS
        uiois_df = uio_df.merge(
            synthetic,
            how="inner"
        )
        num_uiois = len(uiois_df.drop_duplicates(keep='first'))
        result["UIOIS_BIN"] = num_uiois

        # Calculate RepU
        repu_df = uiois_df.drop_duplicates(keep=False)
        num_repu = len(repu_df)
        result["RepU_BIN"] = num_repu

        return result