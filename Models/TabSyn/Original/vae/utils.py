import numpy as np
from typing import Tuple

import torch
from torch.utils.data import Dataset

def load_embeddings(latent_vec_save_path: str) -> Tuple[np.ndarray, int, int, int]:
    train_z = torch.tensor(np.load(latent_vec_save_path)).float()
    train_z = train_z[:, 1:, :]
    B, num_tokens, token_dim = train_z.size()
    in_dim = num_tokens * token_dim
    train_z = train_z.view(B, in_dim)

    return train_z, token_dim, in_dim

class TabularDataset(Dataset):
    def __init__(self, X_num, X_cat):
        self.X_num = X_num
        self.X_cat = X_cat

    def __getitem__(self, index):
        this_num = self.X_num[index]
        this_cat = self.X_cat[index]

        sample = (this_num, this_cat)

        return sample

    def __len__(self):
        return self.X_num.shape[0]