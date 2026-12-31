import random
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder
from synthcity.metrics import eval_statistical
from synthcity.plugins.core.dataloader import GenericDataLoader
from Metrics.BaseMetric import BaseMetric
from Datasets._types import Types


def refresh_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)

class AlphaBetaAuth(BaseMetric):

    def __init__(self):
        super().__init__()

    @staticmethod
    def _encode_categorical_data(data: pd.DataFrame, types: dict[str, Types], 
                                 encoder: OneHotEncoder = None, fit: bool = False):
        
        # Separate categorical and numeric columns
        cat_cols = [col for col, col_type in types.items() if col_type == Types.CATEGORY]
        num_cols = [col for col, col_type in types.items() if col_type.is_numeric]
        
        # Get numeric data
        if len(num_cols) > 0:
            num_data = data[num_cols].to_numpy().astype(float)
        else:
            num_data = np.array([]).reshape(len(data), 0)
        
        # Handle categorical data
        if len(cat_cols) > 0:
            cat_data = data[cat_cols].to_numpy().astype('str')
            
            if fit:
                encoder = OneHotEncoder(sparse_output=False)
                cat_data_encoded = encoder.fit_transform(cat_data)
            else:
                if encoder is None:
                    raise ValueError("encoder must be provided when fit=False")
                cat_data_encoded = encoder.transform(cat_data)
            
            # Concatenate numeric and one-hot encoded categorical data
            encoded_data = np.concatenate((num_data, cat_data_encoded), axis=1)
        else:
            encoded_data = num_data
            encoder = None
        
        return encoded_data, encoder

    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
                   types: dict[str, Types]) -> dict:
        
        refresh_seed(seed=67)
        
        try:
            orig_encoded, encoder = self._encode_categorical_data(original, types, fit=True)
            synth_encoded, _ = self._encode_categorical_data(synthetic, types, encoder=encoder, fit=False)

            # Convert to DataFrames
            le_real_data = pd.DataFrame(orig_encoded).astype(float)
            le_syn_data = pd.DataFrame(synth_encoded).astype(float)

            # Handling NaN
            n_real_before = len(le_real_data)
            n_syn_before = len(le_syn_data)

            le_real_data = le_real_data.dropna(axis=0, how="any").reset_index(drop=True)
            le_syn_data = le_syn_data.dropna(axis=0, how="any").reset_index(drop=True)

            n_real_removed = n_real_before - len(le_real_data)
            n_syn_removed = n_syn_before - len(le_syn_data)

            # Warn if NaN rows were removed
            if n_real_removed > 0 or n_syn_removed > 0:
                self.logger.warning(
                    "Rows containing numeric NaN were removed before "
                    "AlphaPrecision evaluation: "
                    f"original={n_real_removed}/{n_real_before}, "
                    f"synthetic={n_syn_removed}/{n_syn_before}."
                )

            # No valid observations remain
            if len(le_real_data) == 0 or len(le_syn_data) == 0:
                raise ValueError(
                    "No valid observations remain after removing rows "
                    "containing numeric NaN."
                )

            # Match sample sizes
            n_real = len(le_real_data)
            n_syn = len(le_syn_data)

            if n_real != n_syn:

                n = min(n_real, n_syn)

                self.logger.warning(
                    "Sample sizes differ after NaN removal. "
                    f"original={n_real}, synthetic={n_syn}. "
                    f"The larger dataset will be randomly subsampled to n={n}."
                )

                if n_real > n:
                    le_real_data = le_real_data.sample(n=n, replace=False, random_state=67).reset_index(drop=True)

                if n_syn > n:
                    le_syn_data = le_syn_data.sample(n=n, replace=False, random_state=67).reset_index(drop=True)

            X_real_loader = GenericDataLoader(le_real_data)
            X_syn_loader = GenericDataLoader(le_syn_data)
            
            # Evaluate using AlphaPrecision
            quality_evaluator = eval_statistical.AlphaPrecision(use_cache=False)
            qual_res = quality_evaluator.evaluate(X_real_loader, X_syn_loader)
            
            qual_res = {
                k: v for (k, v) in qual_res.items() if "_OC" in k
            }
            
            alpha_precision = qual_res.get('delta_precision_alpha_OC', 0.0)
            beta_recall = qual_res.get('delta_coverage_beta_OC', 0.0)
            authenticity = qual_res.get('authenticity_OC', 0.0)
            
            return {
                'delta_alpha_precision': alpha_precision,
                'delta_beta_recall': beta_recall,
                'alpha_beta': (alpha_precision + beta_recall) / 2,
                'authenticity': authenticity
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating AlphaBetaAuth metric: {str(e)}")
            raise
