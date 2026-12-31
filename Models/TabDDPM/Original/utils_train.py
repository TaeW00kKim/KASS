import os
import sys
import numpy as np
import pandas as pd
from copy import deepcopy
from typing import List, Optional
from tqdm.std import tqdm

from Models.TabDDPM.Original.models.modules import MLPDiffusion
from Models.TabDDPM.Original.models.gaussian_multinomial_distribution import GaussianMultinomialDiffusion

import torch

class FastTensorDataLoader:
    """
    A DataLoader-like object for a set of tensors that can be much faster than
    TensorDataset + DataLoader because dataloader grabs individual indices of
    the dataset and calls cat (slow).
    Source: https://discuss.pytorch.org/t/dataloader-much-slower-than-manual-batching/27014/6
    """
    def __init__(self, *tensors, batch_size=32, shuffle=False):
        """
        Initialize a FastTensorDataLoader.
        :param *tensors: tensors to store. Must have the same length @ dim 0.
        :param batch_size: batch size to load.
        :param shuffle: if True, shuffle the data *in-place* whenever an
            iterator is created out of this object.
        :returns: A FastTensorDataLoader.
        """
        assert all(t.shape[0] == tensors[0].shape[0] for t in tensors)
        self.tensors = tensors

        self.dataset_len = self.tensors[0].shape[0]
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Calculate # batches
        n_batches, remainder = divmod(self.dataset_len, self.batch_size)
        if remainder > 0:
            n_batches += 1
        self.n_batches = n_batches

    def __iter__(self):
        if self.shuffle:
            r = torch.randperm(self.dataset_len)
            self.tensors = [t[r] for t in self.tensors]
        self.i = 0
        return self

    def __next__(self):
        if self.i >= self.dataset_len:
            raise StopIteration
        batch = tuple(t[self.i:self.i+self.batch_size] for t in self.tensors)
        self.i += self.batch_size
        return batch

    def __len__(self):
        return self.n_batches

class Trainer:
    def __init__(self, diffusion, train_iter, lr, weight_decay, steps, model_save_path, device=torch.device('cuda:1')):
        self.diffusion = diffusion
        self.ema_model = deepcopy(self.diffusion._denoise_fn)
        for param in self.ema_model.parameters():
            param.detach_()

        self.train_iter = train_iter
        self.steps = steps
        self.init_lr = lr
        self.optimizer = torch.optim.AdamW(self.diffusion.parameters(), lr=lr, weight_decay=weight_decay)
        self.device = device
        self.loss_history = pd.DataFrame(columns=['step', 'mloss', 'gloss', 'loss'])
        self.model_save_path = model_save_path

        columns = list(np.arange(5)*200)
        columns[0] = 1
        columns = ['step'] + columns
 

        self.log_every = 50
        self.print_every = 1
        self.ema_every = 1000

    def _anneal_lr(self, step):
        frac_done = step / self.steps
        lr = self.init_lr * (1 - frac_done)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _run_step(self, x):
        x = x.to(self.device)

        self.optimizer.zero_grad()

        loss_multi, loss_gauss = self.diffusion.mixed_loss(x)

        loss = loss_multi + loss_gauss
        loss.backward()
        self.optimizer.step()

        return loss_multi, loss_gauss

    def run_loop(self):
        step = 0
        curr_loss_multi = 0.0
        curr_loss_gauss = 0.0

        curr_count = 0
        self.print_every = 1
        self.log_every = 1

        best_loss = np.inf

        pbar = tqdm(
            total=self.steps,
            desc="TabDDPM Train",
            file=sys.stdout,
            position=0,
            leave=True,            # 끝나도 1줄만 남김(원하면 False)
            dynamic_ncols=True,
        )
        
        try:
            while step < self.steps:
                x = next(self.train_iter)[0]
                
                batch_loss_multi, batch_loss_gauss = self._run_step(x)

                self._anneal_lr(step)

                curr_count += len(x)
                curr_loss_multi += batch_loss_multi.item() * len(x)
                curr_loss_gauss += batch_loss_gauss.item() * len(x)

                
                if (step + 1) % self.log_every == 0:
                    mloss = np.around(curr_loss_multi / curr_count, 4)
                    gloss = np.around(curr_loss_gauss / curr_count, 4)
                    if np.isnan(gloss):
                        pbar.write('Finding Nan')
                        break

                    self.loss_history.loc[len(self.loss_history)] =[step + 1, mloss, gloss, mloss + gloss]

                    np.set_printoptions(suppress=True)
            
                    curr_count = 0
                    curr_loss_gauss = 0.0
                    curr_loss_multi = 0.0

                    if mloss + gloss < best_loss:
                        best_loss = mloss + gloss
                        torch.save(
                            self.diffusion._denoise_fn.state_dict(),
                            os.path.join(self.model_save_path, 'model.pt')
                        )

                    pbar.set_postfix(mloss=mloss, gloss=gloss, best=best_loss)

                step += 1
                pbar.update(1)
        
        finally:
            pbar.close()

def prepare_fast_dataloader(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    shuffle : bool,
    batch_size: int
):
    X = torch.from_numpy(np.concatenate([X_num, X_cat], axis=1)).float()
    dataloader = FastTensorDataLoader(X, batch_size=batch_size, shuffle=shuffle)
    while True:
        yield from dataloader

def load_model(
    categories: List[int],
    d_numerical: int,
    device: torch.device,
    num_timesteps: int,
    gaussian_loss_type: str,
    scheduler: str,
    model_path: Optional[str] = None
):

    # Load model ( Denoise Layer )
    K = np.array(categories) if len(categories) > 0 else np.array([0])
    d_in = np.sum(K) + d_numerical

    model = MLPDiffusion(
        d_in=d_in, 
        num_classes=2,
        is_y_cond=False,
        rtdl_params={
            "d_layers": [
                1024,
                2048,
                2048,
                1024,
            ],
            "dropout": 0.0
        }
    )

    if model_path is not None:
        model.load_state_dict(torch.load(model_path, map_location="cpu"))

    # Load model (DDPM)
    diffusion = GaussianMultinomialDiffusion(
        num_classes=K,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        gaussian_loss_type=gaussian_loss_type,
        num_timesteps=num_timesteps,
        scheduler=scheduler,
        device=device
    )
    
    diffusion.to(device)

    num_params = sum(p.numel() for p in diffusion.parameters())
    print(model)
    print("input dim : ", d_in)
    print("the number of parameters", num_params)

    return diffusion