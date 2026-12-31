import os
import numpy as np
import pandas as pd
from typing import Tuple, List

import torch
from sklearn.preprocessing import QuantileTransformer

from Datasets._types import Types
from Models.BaseModel import BaseModel
from Models.TabDDPM.Original.main import train_ddpm, sample_ddpm

class TabDDPM(BaseModel):

    def __init__(
        self,
        save_dir: str,
        train_batch_size: int = 4096,
        sampling_batch_size: int = 10000,
        steps: int = 100000,
        lr: float = 0.002,
        weight_decay: float = 0.0,
        num_timesteps: int = 1000,
        gaussian_loss_type: str = 'mse',
        scheduler: str = 'cosine'
    ):
        super().__init__(save_dir=save_dir)
        
        # Hyper Parameters
        self.train_batch_size = train_batch_size
        self.sampling_batch_size = sampling_batch_size
        self.steps = steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.num_timesteps = num_timesteps
        self.gaussian_loss_type = gaussian_loss_type
        self.scheduler = scheduler
        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

        self.cols = None
        self.num_cols = None
        self.d_numerical = 0
        self.cat_cols = None
        self.categories = None
        self.num_normalizer = None
        self.cat_inv_mapping = None
        
    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):
        
        X_num, X_cat = self._preprocess(df=df, types=types)

        train_ddpm(
            X_num=X_num,
            X_cat=X_cat,
            categories=self.categories,
            d_numerical=self.d_numerical,
            device=self.device,
            save_dir=self.save_dir,
            batch_size=self.train_batch_size,
            steps=self.steps,
            lr=self.lr,
            weight_decay=self.weight_decay,
            num_timesteps=self.num_timesteps,
            gaussian_loss_type=self.gaussian_loss_type,
            scheduler=self.scheduler
        )
    
    def _generate(self, n: int) -> pd.DataFrame:
        
        syn_num, syn_cat = sample_ddpm(
            n=n,
            categories=self.categories,
            d_numerical=self.d_numerical,
            num_normalizer=self.num_normalizer,
            save_dir=self.save_dir,
            device=self.device,
            batch_size=self.sampling_batch_size,
            num_timesteps=self.num_timesteps,
            gaussian_loss_type=self.gaussian_loss_type,
            scheduler=self.scheduler
        )

        num_df = pd.DataFrame(syn_num, columns=self.num_cols)
        cat_df = pd.DataFrame(syn_cat, columns=self.cat_cols, dtype=np.int64)

        for c in self.cat_cols:
            inv = self.cat_inv_mapping[c]
            cat_df[c] = inv[cat_df[c].to_numpy()]

        syn_df = pd.concat([num_df, cat_df], axis=1)
        syn_df = syn_df[self.cols]

        return syn_df

    def _preprocess(
        self, df: pd.DataFrame, types: dict[str, Types]
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], int, List[int]]:

        self.cols = list(df.columns)
        self.num_cols = [c for c in self.cols if types[c].is_numeric]
        self.cat_cols = [c for c in self.cols if not types[c].is_numeric]
        self.categories = []
        self.cat_inv_mapping = {}

        for c in self.cat_cols:
            codes, uniques = pd.factorize(df[c], sort=True)
            df[c] = codes.astype(np.int64)
            self.cat_inv_mapping[c] = uniques.to_numpy()
            self.categories.append(len(uniques))
        
        self.d_numerical = len(self.num_cols)
                
        # Split dataframe by column types
        if self.num_cols:
            X_num = df.loc[:, self.num_cols].to_numpy()
        else:
            X_num = np.empty((len(df), 0))

        if self.cat_cols:
            X_cat = df.loc[:, self.cat_cols].to_numpy(dtype=np.int64)
        else:
            X_cat = np.empty((len(df), 0), dtype=np.int64)

        # Normalization for numerical columns ( Using only train set )
        self.num_normalizer = QuantileTransformer(
            output_distribution='normal',
            n_quantiles=max(min(len(df) // 30, 1000), 10),
            subsample=int(1e9),
            random_state=0
        )
        self.num_normalizer.fit(X_num)

        X_num = self.num_normalizer.transform(X_num)

        return (X_num, X_cat)
    