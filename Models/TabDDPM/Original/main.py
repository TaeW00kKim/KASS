import os
import numpy as np
from typing import List, Tuple

import torch
from sklearn.preprocessing import QuantileTransformer

from Models.TabDDPM.Original.utils_train import Trainer, prepare_fast_dataloader, load_model


def train_ddpm(
    X_num: Tuple[np.ndarray, np.ndarray],
    X_cat: Tuple[np.ndarray, np.ndarray],
    categories: List[int],
    d_numerical: int, 
    device: torch.device,
    save_dir: str,
    batch_size: int = 4096,
    steps = 100000,
    lr = 0.001809824563637657,
    weight_decay = 0.0,
    num_timesteps = 1000,
    gaussian_loss_type = 'mse',
    scheduler = 'cosine',
):

    # Load model
    diffusion = load_model(
        categories=categories,
        d_numerical=d_numerical,
        device=device,
        num_timesteps=num_timesteps,
        gaussian_loss_type=gaussian_loss_type,
        scheduler=scheduler
    )

    # Train model
    diffusion.train()

    train_loader = prepare_fast_dataloader(X_num=X_num, X_cat=X_cat, batch_size=batch_size, shuffle=True)

    trainer = Trainer(
        diffusion,
        train_loader,
        lr=lr,
        weight_decay=weight_decay,
        steps=steps,
        model_save_path=save_dir,
        device=device
    )

    trainer.run_loop()

def sample_ddpm(
    n: int,
    categories: List[int],
    d_numerical: int, 
    num_normalizer: QuantileTransformer,
    save_dir: str,
    device: torch.device,
    batch_size: int = 10000,
    num_timesteps: int = 1000,
    gaussian_loss_type: str = 'mse',
    scheduler: str = 'cosine'
) -> Tuple[np.ndarray, np.ndarray]:

    # Load model
    diffusion = load_model(
        categories=categories,
        d_numerical=d_numerical,
        device=device,
        num_timesteps=num_timesteps,
        gaussian_loss_type=gaussian_loss_type,
        scheduler=scheduler,
        model_path=os.path.join(save_dir, "model.pt")
    )
    diffusion.eval()

    # Generate Synthetic Dataset
    syn_data = diffusion.sample_all(num_samples=n, batch_size=batch_size, ddim=False)

    with torch.no_grad():

        syn_num = syn_data[:, :d_numerical]
        syn_cat = syn_data[:, d_numerical:]

        syn_num = num_normalizer.inverse_transform(syn_num).astype(np.float32)

    return (syn_num, syn_cat)