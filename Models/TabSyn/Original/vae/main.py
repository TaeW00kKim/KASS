import os
import sys
import time
import numpy as np
from tqdm.std import tqdm
from typing import Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from Models.TabSyn.Original.vae.model import Model_VAE, Encoder_model, Decoder_model
from Models.TabSyn.Original.vae.utils import TabularDataset

LR = 1e-3
WD = 0
D_TOKEN = 4
TOKEN_BIAS = True

N_HEAD = 1
FACTOR = 32
NUM_LAYERS = 2


def compute_loss(X_num, X_cat, Recon_X_num, Recon_X_cat, mu_z, logvar_z):
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss = (X_num - Recon_X_num).pow(2).mean()
    ce_loss = 0
    acc = 0
    total_num = 0

    for idx, x_cat in enumerate(Recon_X_cat):
        if x_cat is not None:
            ce_loss += ce_loss_fn(x_cat, X_cat[:, idx])
            x_hat = x_cat.argmax(dim = -1)
        acc += (x_hat == X_cat[:,idx]).float().sum()
        total_num += x_hat.shape[0]
    
    ce_loss /= (idx + 1)
    acc /= total_num

    temp = 1 + logvar_z - mu_z.pow(2) - logvar_z.exp()

    loss_kld = -0.5 * torch.mean(temp.mean(-1).mean())
    return mse_loss, ce_loss, loss_kld, acc


def train_vae(
    X_num: Tuple[np.ndarray, np.ndarray],
    X_cat: Tuple[np.ndarray, np.ndarray],
    categories: List[int],
    d_numerical: int, 
    device: torch.device,
    save_dir: str,
    batch_size: int, 
    num_epochs: int = 4000,
    min_beta: float = 1e-5,
    max_beta: float = 1e-2,
    lambd: float = 0.7
):

    # Model checkpoints save path
    model_save_path = os.path.join(save_dir, "model.pt")
    encoder_save_path = os.path.join(save_dir, "encoder.pt")
    decoder_save_path = os.path.join(save_dir, "decoder.pt")
    latent_vec_save_path = os.path.join(save_dir, "train_z.npy")

    # Unpacking & Casting
    X_train_num, X_test_num = X_num
    X_train_cat, X_test_cat = X_cat
    X_train_num, X_test_num = torch.tensor(X_train_num).float(), torch.tensor(X_test_num).float()
    X_train_cat, X_test_cat =  torch.tensor(X_train_cat), torch.tensor(X_test_cat)

    # Wrapping with Dataset Class
    train_data = TabularDataset(X_train_num.float(), X_train_cat)

    X_test_num = X_test_num.float().to(device)
    X_test_cat = X_test_cat.to(device)

    train_loader = DataLoader(
        train_data,
        batch_size = batch_size,
        shuffle = True,
        num_workers = 4,
    )

    # Load Model
    model = Model_VAE(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head = N_HEAD, factor = FACTOR, bias = True)
    model = model.to(device)

    pre_encoder = Encoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head = N_HEAD, factor = FACTOR).to(device)
    pre_decoder = Decoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head = N_HEAD, factor = FACTOR).to(device)

    pre_encoder.eval()
    pre_decoder.eval()

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.95, patience=10)

    best_train_loss = float('inf')

    current_lr = optimizer.param_groups[0]['lr']
    patience = 0

    num_batches = len(train_loader)
    total_steps = num_epochs * num_batches

    pbar = tqdm(
        total=total_steps,
        desc="TabSyn VAE Train",
        file=sys.stdout,
        position=0,
        leave=True,
        dynamic_ncols=True,
    )

    try:
        beta = max_beta
        start_time = time.time()
        for epoch in range(num_epochs):

            curr_loss_multi = 0.0
            curr_loss_gauss = 0.0
            curr_loss_kl = 0.0
            curr_count = 0

            for batch_num, batch_cat in train_loader:
                model.train()
                optimizer.zero_grad()

                batch_num = batch_num.to(device)
                batch_cat = batch_cat.to(device)

                Recon_X_num, Recon_X_cat, mu_z, std_z = model(batch_num, batch_cat)
            
                loss_mse, loss_ce, loss_kld, train_acc = compute_loss(batch_num, batch_cat, Recon_X_num, Recon_X_cat, mu_z, std_z)

                loss = loss_mse + loss_ce + beta * loss_kld
                loss.backward()
                optimizer.step()

                batch_length = batch_num.shape[0]
                curr_count += batch_length
                curr_loss_multi += loss_ce.item() * batch_length
                curr_loss_gauss += loss_mse.item() * batch_length
                curr_loss_kl    += loss_kld.item() * batch_length

                pbar.update(1)

            num_loss = curr_loss_gauss / curr_count
            cat_loss = curr_loss_multi / curr_count
            kl_loss = curr_loss_kl / curr_count
            

            '''
                Evaluation
            '''
            model.eval()
            with torch.no_grad():
                Recon_X_num, Recon_X_cat, mu_z, std_z = model(X_test_num, X_test_cat)

                val_mse_loss, val_ce_loss, val_kl_loss, val_acc = compute_loss(X_test_num, X_test_cat, Recon_X_num, Recon_X_cat, mu_z, std_z)
                val_loss = val_mse_loss.item() * 0 + val_ce_loss.item()    

                scheduler.step(val_loss)
                new_lr = optimizer.param_groups[0]['lr']

                if new_lr != current_lr:
                    current_lr = new_lr
                    
                train_loss = val_loss
                if train_loss < best_train_loss:
                    best_train_loss = train_loss
                    patience = 0
                    torch.save(model.state_dict(), model_save_path)
                else:
                    patience += 1
                    if patience == 10:
                        if beta > min_beta:
                            beta = beta * lambd

            pbar.set_postfix(
                beta=float(beta),
                train_mse=float(num_loss),
                train_ce=float(cat_loss),
                train_kl=float(kl_loss),
                val_mse=float(val_mse_loss.item()),
                val_ce=float(val_ce_loss.item()),
                train_acc=float(train_acc.item()),
                val_acc=float(val_acc.item()),
                lr=float(current_lr),
                best=float(best_train_loss),
            )

        end_time = time.time()
        pbar.write('Training time: {:.4f} mins'.format((end_time - start_time)/60))
    
    finally:
        pbar.close()
    
    # Saving latent embeddings
    with torch.no_grad():
        pre_encoder.load_weights(model)
        pre_decoder.load_weights(model)

        torch.save(pre_encoder.state_dict(), encoder_save_path)
        torch.save(pre_decoder.state_dict(), decoder_save_path)

        X_train_num = X_train_num.to(device)
        X_train_cat = X_train_cat.to(device)

        print('Successfully load and save the model!')

        train_z = pre_encoder(X_train_num, X_train_cat).detach().cpu().numpy()

        np.save(latent_vec_save_path, train_z)

        print('Successfully save pretrained embeddings in disk!')