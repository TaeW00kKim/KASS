import logging
import pandas as pd
from typing import Tuple
from Metrics.BaseMetric import BaseMetric
from Datasets._types import Types
import numpy as np
from joblib import Parallel, delayed, cpu_count

class DCR(BaseMetric):

    def __init__(self, batch_size: int = 500):
        super().__init__()

        self.batch_size = batch_size

    @staticmethod
    def nndr_worker(start: int, end: int, org_dict, syn_dict, types, n_org) -> Tuple[np.ndarray, np.ndarray]:

        partial_n_syn = end - start
        partial_dist_mat: np.ndarray = np.zeros((partial_n_syn, n_org), dtype=np.float32)

        for col, col_type in types.items():

            partial_syn_vals = np.reshape(syn_dict[col][start:end], (partial_n_syn, 1))
            org_vals = np.reshape(org_dict[col], (1, n_org))

            if col_type == Types.CATEGORY:
                partial_dist_mat += (partial_syn_vals != org_vals).astype(np.float32)

            else:
                partial_dist_mat += np.square((org_vals - partial_syn_vals))


        partial_dist_mat = np.sqrt(partial_dist_mat)

        two = np.partition(partial_dist_mat, 1, axis=1)[:, :2]
        first_dist  = np.minimum(two[:, 0], two[:, 1])
        second_dist = np.maximum(two[:, 0], two[:, 1])

        dcr_chunks = first_dist
        nndr_chunks = first_dist / (second_dist + 1e-12)

        return dcr_chunks, nndr_chunks

    def nndr(self, original: pd.DataFrame, synthetic: pd.DataFrame, types: dict[str, Types]) -> Tuple[float, float]:

        n_org = len(original)
        n_syn = len(synthetic)
        cols = list(types.keys())

        # Preprocess
        for col, col_type in types.items():
            if col_type != Types.CATEGORY:
                org_mean = np.mean(original[col])
                org_std = np.std(original[col])

                # Standardization
                original[col] = (original[col] - org_mean) / org_std
                synthetic[col] = (synthetic[col] - org_mean) / org_std
        
        # Calculate Distance Matrix
        org_arrays = {c: original[c].to_numpy(copy=False) for c in cols}
        syn_arrays = {c: synthetic[c].to_numpy(copy=False) for c in cols}

        tasks = [(i, min(i + self.batch_size, n_syn)) for i in range(0, n_syn, self.batch_size)]
        
        # Calculate Risk Array (Multi-Processing)
        chunks = Parallel(n_jobs=cpu_count(), backend="loky", max_nbytes="1M")(
            delayed(DCR.nndr_worker)(start, end, org_arrays, syn_arrays, types, n_org)
            for (start, end) in tasks
        )

        dcr_chunks, nndr_chunks = zip(*chunks)
        dcr_arr = np.concatenate(dcr_chunks).astype(np.float32, copy=False)
        nndr_arr = np.concatenate(nndr_chunks).astype(np.float32, copy=False)

        dcr_median = np.median(dcr_arr)
        nndr_median = np.median(nndr_arr)

        return dcr_median, nndr_median

    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
                   types: dict[str, Types]) -> dict:

        # Generate DCR report
        try:
            dcr_median, nndr_median = self.nndr(original=original, synthetic=synthetic, types=types)
            return {"DCR_median": dcr_median, "NNDR_median": nndr_median}
            
        except Exception as e:
            self.logger.error(f"Error calculating DCR: {str(e)}")
            return {"DCR_median": np.nan, "NNDR_median": np.nan}