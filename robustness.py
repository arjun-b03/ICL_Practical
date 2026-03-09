import torch
import torch.nn as nn
import numpy as np
import pickle
import matplotlib.pyplot as plt
from utils.train_utils import eval_mdl, train_mdl
from utils.data_utils import generate_A_inv, generate_Yn
from RM.test_sn.config import config, num2str_decimal
from Net.Net import PQModelop

# --- Settings ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d, l1, l2 = config["d"], config["l1"], config["l2"]
Ltype, Vtype = config["Ltype"], config["Vtype"]

M_test_tasks = 50 
noise_levels = np.linspace(0.0, 0.8, 9) # 0% to 80%
m_contexts = [100, 500, 1000, 5000, 10000, 20000]

def apply_label_flipping(y, p):
    if p == 0: return y
    y_noisy = y.clone()
    n = y.shape[0]
    mask = torch.rand(n) < p
    idx_to_flip = torch.where(mask)[0]
    if len(idx_to_flip) < 2: return y_noisy
    
    shuffled_idx = idx_to_flip[torch.randperm(len(idx_to_flip))]
    y_noisy[idx_to_flip] = y[shuffled_idx]
    return y_noisy


clean_model_path = f"models/trained_model_test_n_var_m_N_{config['N']}_n_{int(config['n0']*config['mul_ls'][-1])}_l1_{num2str_decimal(l1)}_l2_{num2str_decimal(l2)}_Ltype_{Ltype}_Vtype_{Vtype}.pt"
try:
    clean_model = torch.load(clean_model_path, map_location=device, weights_only=False)
    clean_model.eval()
    print("Loaded clean-trained model.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()


plt.figure(figsize=(12, 8))
colors = plt.cm.viridis(np.linspace(0, 1, len(m_contexts)))

for idx, m_ctx in enumerate(m_contexts):
    results_mdl = []
    results_base = []
    print(f"\nTesting m_context = {m_ctx}")

    for p in noise_levels:
        mse_mdl_accum = []
        mse_base_accum = []
        
        for _ in range(M_test_tasks):
            A_true = generate_A_inv(1, d, l1=l1, l2=l2, Ltype=Ltype, Vtype=Vtype).to(device).squeeze(0)
            
            x_c = torch.randn(m_ctx, d, device=device)
            y_c = (A_true @ x_c.T).T
            y_c_noisy = apply_label_flipping(y_c, p)
            
            A_hat = y_c_noisy.T @ torch.linalg.pinv(x_c.T)
            
            # Test Data
            x_test = torch.randn(50, d, device=device)
            y_test = (A_true @ x_test.T).T
            
            # Model Prediction
            A_hat_batch = A_hat.unsqueeze(0).expand(x_test.shape[0], -1, -1)
            with torch.no_grad():
                y_pred_mdl = clean_model(A_hat_batch, x_test)
                mse_mdl = torch.mean((y_pred_mdl - y_test)**2).item()
                
            # Baseline Prediction
            y_pred_base = (A_hat @ x_test.T).T
            mse_base = torch.mean((y_pred_base - y_test)**2).item()
            
            mse_mdl_accum.append(mse_mdl)
            mse_base_accum.append(mse_base)
            
        results_mdl.append(np.mean(mse_mdl_accum))
        results_base.append(np.mean(mse_base_accum))
        print(f"  Noise {p*100:2.0f}% | MSE: {results_mdl[-1]:.6f}")

    plt.plot(noise_levels * 100, results_mdl, label=f'Model m={m_ctx}', color=colors[idx], marker='s')
    plt.plot(noise_levels * 100, results_base, '--', color=colors[idx], alpha=0.5, label=f'Base m={m_ctx}' if idx==0 else "")

plt.yscale('log')
plt.xlabel("Label Flip Probability (%)", fontsize=12)
plt.ylabel("Mean Squared Error", fontsize=12)
plt.title("Robustness vs. Context Size (Outlier Injection)", fontsize=14)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.tight_layout()
plt.savefig("robustness_scaling_m.png")
plt.show()