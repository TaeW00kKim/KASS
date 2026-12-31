import os
import numpy as np
import pandas as pd
from typing import Tuple, List

import torch
from sklearn.preprocessing import QuantileTransformer

from Datasets._types import Types
from Models.BaseModel import BaseModel
from Models.TabSyn.Original.vae.main import train_vae
from Models.TabSyn.Original.main import train_diffusion, sample_tabsyn

class TabSyn(BaseModel):

    def __init__(
        self,
        save_dir: str,
        min_beta: float = 1e-5,
        max_beta: float = 1e-2,
        lambd: float = 0.7,
        nfes: int = 50,
        batch_size: int = 4096,
        vae_num_epochs: int = 4000,
        diffusion_num_epochs: int = 10001
    ):
        super().__init__(save_dir=save_dir)

        # Hyper Parameters
        self.vae_save_dir = os.path.join(self.save_dir, "vae")
        self.diffusion_save_dir = os.path.join(self.save_dir, "diffusion")
        self.min_beta = min_beta
        self.max_beta = max_beta
        self.lambd = lambd
        self.nfes = nfes
        self.batch_size = batch_size
        self.vae_num_epochs = vae_num_epochs
        self.diffusion_num_epochs = diffusion_num_epochs
        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

        os.makedirs(self.vae_save_dir, exist_ok=True)
        os.makedirs(self.diffusion_save_dir, exist_ok=True)

        self.cols = None
        self.num_cols = None
        self.d_numerical = 0
        self.cat_cols = None
        self.categories = None
        self.num_normalizer = None
        self.cat_inv_mapping = None

    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):

        X_num_split, X_cat_split = self._preprocess(df=df, types=types)

        train_vae(
            X_num=X_num_split, 
            X_cat=X_cat_split,
            categories=self.categories,
            d_numerical=self.d_numerical,
            device=self.device,
            save_dir=self.vae_save_dir,
            batch_size=self.batch_size,
            num_epochs=self.vae_num_epochs,
            min_beta=self.min_beta,
            max_beta=self.max_beta,
            lambd=self.lambd
        )

        train_diffusion(
            device=self.device,
            save_dir=self.diffusion_save_dir,
            vae_save_dir=self.vae_save_dir,
            batch_size=self.batch_size,
            num_epochs=self.diffusion_num_epochs
        )
    
    def _generate(self, n: int) -> pd.DataFrame:
        
        syn_num, syn_cat = sample_tabsyn(
            N=n,
            categories=self.categories,
            d_numerical=self.d_numerical,
            num_normalizer=self.num_normalizer,
            nfes=self.nfes,
            vae_save_dir=self.vae_save_dir,
            diffusion_save_dir=self.diffusion_save_dir,
            device=self.device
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

        N = len(df)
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

        # Train / Validation indexes
        idx = np.arange(N)
        np.random.shuffle(idx)

        train_idx = idx[:int(N * 0.9)]
        val_idx = idx[int(N * 0.9):]
                
        # Split dataframe by column types
        if self.num_cols:
            X_num = df.loc[:, self.num_cols].to_numpy()
        else:
            X_num = np.empty((len(df), 0))

        if self.cat_cols:
            X_cat = df.loc[:, self.cat_cols].to_numpy(dtype=np.int64)
        else:
            X_cat = np.empty((len(df), 0), dtype=np.int64)

        # Split train / validation set using the indexes
        X_num_train = X_num[train_idx, :]
        X_cat_train = X_cat[train_idx, :]
        X_num_val = X_num[val_idx, :]
        X_cat_val = X_cat[val_idx, :]

        # Normalization for numerical columns ( Using only train set )
        self.num_normalizer = QuantileTransformer(
            output_distribution='normal',
            n_quantiles=max(min(len(X_num_train) // 30, 1000), 10),
            subsample=int(1e9),
            random_state=0
        )
        self.num_normalizer.fit(X_num_train)

        X_num_train = self.num_normalizer.transform(X_num_train)
        X_num_val = self.num_normalizer.transform(X_num_val)

        # Packing
        X_num_split = (X_num_train, X_num_val)
        X_cat_split = (X_cat_train, X_cat_val)

        return (X_num_split, X_cat_split)
    