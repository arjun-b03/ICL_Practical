import torch
import torch.nn as nn
import numpy as np
import pickle
from config import config, train_config, num2str_decimal
from utils.train_utils import train_mdl
from utils.data_utils import generate_A_inv, generate_Yn_small
from utils.utils import device

# --- Configuration ---
noise_level = 0.20  # Train the model to handle 20% label flipping
print(f"Starting Robust Training with {noise_level*100}% Noise...")

d, l1, l2 = config["d"], config["l1"], config["l2"]
n0, M, N = config["n0"], config["M"], config["N"]
mul_ls = config["mul_ls"]
N_max = N + M
Ltype, Vtype = config["Ltype"], config["Vtype"]
n_ls = (n0 * mul_ls).astype(int)

def apply_label_flipping_to_An(A_true, n_context, d, p_flip):
    """
    Simulates a noisy operator An derived from context with flipped labels.
    """
    # 1. Generate clean context
    x_c = torch.randn(n_context, d, device=device)
    y_c = (A_true @ x_c.T).T
    
    # 2. Apply flip
    if p_flip > 0:
        mask = torch.rand(n_context, device=device) < p_flip
        flip_idx = torch.where(mask)[0]
        shuffled_idx = flip_idx[torch.randperm(len(flip_idx))]
        y_c[flip_idx] = y_c[shuffled_idx]
    
    # 3. Reconstruct noisy An (Least Squares Estimate)
    An_noisy = y_c.T @ torch.linalg.pinv(x_c.T)
    return An_noisy

# --- Data Preparation & Noisy Training ---
for n in n_ls:
    print(f"\n--- Training for Context Length n={n} ---")
    
    # Generate True Operators and Clean Data
    # Shape of A: (N_max, d, d)
    A_clean = generate_A_inv(N_max, d, l1=l1, l2=l2, Ltype=Ltype, Vtype=Vtype).to(device)
    x_train = torch.randn(N_max, d, device=device)
    y_train = torch.bmm(A_clean, x_train.unsqueeze(2)).squeeze(2)

    # Generate Noisy Observed Operators (An)
    # We simulate that for each task, our estimate An was built from noisy context
    An_noisy_list = []
    for i in range(N_max):
        An_noisy = apply_label_flipping_to_An(A_clean[i], n, d, noise_level)
        An_noisy_list.append(An_noisy)
    
    An_batch = torch.stack(An_noisy_list).to(device)

    # Train Model
    # Note: We pass the noisy An_batch but the CLEAN y_train. 
    # This teaches the model to recover the clean output from a noisy operator estimate.
    mdl = train_mdl(
        d, A_clean, An_batch, x_train, y_train, 
        init_weight='op', 
        use_wandb=False, 
        num_epochs=train_config["epochs"], 
        lr=train_config["learning_rate"],
        decay_epoch=train_config["decay_epoch"], 
        decay_rate=train_config["decay_rate"]
    )

    # Save as 'robust' model
    save_path = f"robust_model_p{int(noise_level*100)}_n_{n}_N_{N}.pt"
    torch.save(mdl, save_path)
    print(f"Saved robust model to {save_path}")