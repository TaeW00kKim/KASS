import os
import sys
import time
import numpy as np
from tqdm.std import tqdm
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.preprocessing import QuantileTransformer

from Models.TabSyn.Original.vae.main import D_TOKEN, N_HEAD, FACTOR
from Models.TabSyn.Original.vae.model import Decoder_model
from Models.TabSyn.Original.vae.utils import load_embeddings
from Models.TabSyn.Original.model import MLPDiffusion, Model
from Models.TabSyn.Original.diffusion_utils import sample


def train_diffusion(
    device: torch.device,
    save_dir: str,
    vae_save_dir: str,
    batch_size: int,
    num_epochs: int = 10001
): 
    # Load latent vectors
    latent_vec_save_path = os.path.join(vae_save_dir, "train_z.npy")
    train_z, _, in_dim = load_embeddings(latent_vec_save_path)

    # Preprocessing latent vectors
    mean, std = train_z.mean(0), train_z.std(0)
    train_z = (train_z - mean) / 2
    train_data = train_z

    # Wrapping with Dataset Class
    train_loader = DataLoader(
        train_data,
        batch_size = batch_size,
        shuffle = True,
        num_workers = 4,
    )

    # Load Model
    denoise_fn = MLPDiffusion(in_dim, 1024).to(device)
    num_params = sum(p.numel() for p in denoise_fn.parameters())
    model = Model(denoise_fn = denoise_fn, hid_dim = train_z.shape[1]).to(device)
    print(denoise_fn)
    print("the number of parameters", num_params)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20)

    model.train()

    best_loss = float('inf')
    patience = 0
    start_time = time.time()

    num_batches = len(train_loader)
    total_steps = num_epochs * num_batches

    pbar = tqdm(
        total=total_steps,
        desc="TabSyn Diffusion Train",
        file=sys.stdout,
        position=0,
        leave=True,
        dynamic_ncols=True,
    )
    
    try:
        for epoch in range(num_epochs):

            batch_loss = 0.0
            len_input = 0
            
            for batch in train_loader:
                inputs = batch.float().to(device)
                loss = model(inputs)
            
                loss = loss.mean()

                batch_loss += loss.item() * len(inputs)
                len_input += len(inputs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                pbar.set_postfix(
                    epoch=f"{epoch+1}/{num_epochs}",
                    loss=float(loss.item()),
                    best=float(best_loss),
                )
                pbar.update(1)

            curr_loss = batch_loss/len_input
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
                best_loss = curr_loss
                patience = 0
                torch.save(model.state_dict(), f'{save_dir}/model.pt')
            else:
                patience += 1
                if patience == 500:
                    pbar.write("Early stopping")
                    break
            
            pbar.set_postfix(
                epoch=f"{epoch+1}/{num_epochs}",
                curr_loss=float(curr_loss),
                best=float(best_loss),
                patience=patience,
            )

    finally:
        pbar.close()
        
    end_time = time.time()
    print('Time: ', end_time - start_time)


def sample_tabsyn(
    N: int,
    categories: List[int],
    d_numerical: int,
    num_normalizer: QuantileTransformer,
    nfes: int,
    vae_save_dir: str,
    diffusion_save_dir: str,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    
    # Pretrained model paths
    decoder_path = os.path.join(vae_save_dir, "decoder.pt")
    diffusion_path = os.path.join(diffusion_save_dir, "model.pt")

    # Load latent vectors
    latent_vec_save_path = os.path.join(vae_save_dir, "train_z.npy")
    train_z, token_dim, in_dim = load_embeddings(latent_vec_save_path)
    mean = train_z.mean(0)

    # Load decoder
    decoder = Decoder_model(2, d_numerical, categories, d_token=D_TOKEN, n_head=N_HEAD, factor=FACTOR)
    decoder.load_state_dict(torch.load(decoder_path))

    # Load Diffusion model
    denoise_fn = MLPDiffusion(in_dim, 1024).to(device)
    model = Model(denoise_fn = denoise_fn, hid_dim = train_z.shape[1]).to(device)
    model.load_state_dict(torch.load(diffusion_path))

    # Generate Synthetic Dataset
    x_next = sample(net=model.denoise_fn_D, num_samples=N, dim=in_dim, num_steps=nfes, device=device)
    x_next = x_next * 2 + mean.to(device)

    with torch.no_grad():
        syn_data = x_next.float().cpu().numpy()
        syn_data = syn_data.reshape(syn_data.shape[0], -1, token_dim)
        
        norm_input = decoder(torch.tensor(syn_data))
        x_hat_num, x_hat_cat = norm_input

        syn_cat = []
        for pred in x_hat_cat:
            syn_cat.append(pred.argmax(dim = -1))

        syn_num = x_hat_num.cpu().numpy()
        syn_cat = torch.stack(syn_cat).t().cpu().numpy()

        syn_num = num_normalizer.inverse_transform(syn_num)
    
    return (syn_num, syn_cat)