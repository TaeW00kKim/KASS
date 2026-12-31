import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
from imblearn.over_sampling import SMOTE as ImbSMOTE

from Datasets._types import Types
from Models.BaseModel import BaseModel

class SMOTE(BaseModel):

    def __init__(self, save_dir: str):
        super().__init__(save_dir=save_dir)

        self.df = None
        self.types = None

    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):
        
        self.df = df
        self.types = types

    def _generate(self, n: int) -> pd.DataFrame:
        
        # Preprocessing ( One Hot Encoding & Standardization )
        cols = list(self.df.columns)
        num_cols = [c for c in cols if self.types[c].is_numeric]
        cat_cols = [c for c in cols if not self.types[c].is_numeric]
        dummy_cols, col_dummy_map = [], {}

        num_normalizer = QuantileTransformer(
            output_distribution='normal',
            n_quantiles=max(min(len(self.df) // 30, 1000), 10),
            subsample=int(1e9),
            random_state=0
        )

        if cat_cols:
            X_cat = pd.get_dummies(
                self.df[cat_cols].astype("string"),
                prefix=cat_cols, prefix_sep="__"
            )

            dummy_cols = list(X_cat.columns)

            for c in cat_cols:
                col_dummy_map[c] = [
                    dc for dc in dummy_cols if dc.startswith(f"{c}__")
                ]

            X_cat = X_cat.to_numpy(float)
            
        else:
            X_cat = np.zeros((len(self.df), 0))

        if len(num_cols) > 0:
            X_num = self.df[num_cols].to_numpy(float)
            X_num = num_normalizer.fit_transform(X_num)
        else:
            X_num = np.zeros((len(self.df), 0))

        X_real = np.hstack([X_num, X_cat])

        # Generate Synthetic Dataset ( SMOTE )
        N, P = X_real.shape
        M = N + n
        X_src = np.vstack([X_real, np.random.standard_normal((M, P))])
        y_src = np.r_[np.zeros(N, int), np.ones(M, int)]

        sm = ImbSMOTE()
        X_res, _ = sm.fit_resample(X_src, y_src)
        X_syn = X_res[len(X_src):]

        assert len(X_syn) == n

        # Inverse Transformation
        out = {}
        if len(num_cols) > 0:
            X_syn[:, :len(num_cols)] = num_normalizer.inverse_transform(X_syn[:, :len(num_cols)])
            out.update({c: X_syn[:, i] for i, c in enumerate(num_cols)})

        X_syn_cat = X_syn[:, len(num_cols):]
        dummy_idx = {dc: i for i, dc in enumerate(dummy_cols)}

        for c, dcols in col_dummy_map.items():
            idxs = [dummy_idx[dc] for dc in dcols]
            sub = X_syn_cat[:, idxs]
            pick = sub.argmax(axis=1)
            out[c] = [dcols[j].split("__", 1)[1] for j in pick]

        syn_df = pd.DataFrame(out, columns=(num_cols + cat_cols))
        syn_df = syn_df[cols]

        return syn_df