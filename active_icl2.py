import torch
import numpy as np
import matplotlib.pyplot as plt
from Net.Net import PQModelop
from RM.test_sn.config import config, num2str_decimal
from utils.utils import device

# --- Helper Functions ---
def compute_leverage_scores(X):
    """
    Computes leverage scores for a set of vectors X (N x d).
    Formula: score_i = x_i^T (X^T X)^-1 x_i
    """
    # Use SVD for numerical stability in computing leverage scores
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    # Leverage scores are the squared row-norms of the U matrix
    scores = torch.sum(U**2, dim=1)
    return scores

def run_active_icl_experiment(model, d, m_limit, pool_size=1000):
    # 1. Generate a single true operator A and a large pool of potential context
    A_true = torch.randn(d, d, device=device)
    x_pool = torch.randn(pool_size, d, device=device)
    y_pool = (A_true @ x_pool.T).T
    
    # 2. Random Sampling (Passive ICL)
    indices_rand = torch.randperm(pool_size)[:m_limit]
    x_rand, y_rand = x_pool[indices_rand], y_pool[indices_rand]
    
    # 3. Leverage Score Sampling (Active ICL)
    scores = compute_leverage_scores(x_pool)
    _, indices_lev = torch.topk(scores, m_limit)
    x_lev, y_lev = x_pool[indices_lev], y_pool[indices_lev]
    
    # 4. Evaluation on Query Set
    x_query = torch.randn(100, d, device=device)
    y_true = (A_true @ x_query.T).T
    
    def get_mse(x_c, y_c):
        # Estimate An from selected context
        An = y_c.T @ torch.linalg.pinv(x_c.T)
        with torch.no_grad():
            An_batch = An.unsqueeze(0).expand(100, -1, -1)
            y_pred = model(An_batch, x_query)
            return torch.mean((y_pred - y_true)**2).item()

    return get_mse(x_rand, y_rand), get_mse(x_lev, y_lev)

# --- Main Logic ---
d = config["d"]
m_range = [10, 20, 30, 50, 100, 200]
trials = 50

# Load your pre-trained PQ model
model_path = f"models/trained_model_test_n_var_m_N_{config['N']}_n_{int(config['n0']*config['mul_ls'][-1])}_l1_{num2str_decimal(config['l1'])}_l2_{num2str_decimal(config['l2'])}_Ltype_{config['Ltype']}_Vtype_{config['Vtype']}.pt"
model = torch.load(model_path, map_location=device, weights_only=False)
model.eval()

def debug_active_icl_selection(pool_size=1000, m_limit=100):
    # Move x_pool to CPU for stable linear algebra operations
    x_pool = torch.randn(pool_size, d).cpu() 
    
    indices_rand = torch.randperm(pool_size)[:m_limit]
    
    # Calculate leverage scores on CPU
    U, S, Vh = torch.linalg.svd(x_pool, full_matrices=False)
    scores = torch.sum(U**2, dim=1)
    _, indices_lev = torch.topk(scores, m_limit)
    
    # Compute Condition Numbers on CPU to avoid NotImplementedError
    cond_rand = torch.linalg.cond(x_pool[indices_rand])
    cond_lev = torch.linalg.cond(x_pool[indices_lev])
    
    print(f"Overlap: {len(np.intersect1d(indices_rand, indices_lev))} / {m_limit}")
    print(f"Condition Number (Random): {cond_rand.item():.2f}")
    print(f"Condition Number (Leverage): {cond_lev.item():.2f}")
    
    return indices_rand, indices_lev

# Run this before your experiment loop
debug_active_icl_selection()

pool_size = 10000

res_rand, res_active = [], []

for m in m_range:
    m_rand_acc, m_active_acc = [], []
    
    for trial_idx in range(trials):
        A_true = torch.randn(d, d, device=device)
        
        # Create HIGHLY REDUNDANT data: repeat some points, sparse others
        # This makes leverage score selection actually matter
        num_clusters = 3
        cluster_centers = torch.randn(num_clusters, d, device=device) * 3.0
        
        # Create redundant pool: most points in 1-2 clusters, few in others
        x_pool_list = []
        for c in range(num_clusters):
            if c < 2:
                # Dense clusters with near-duplicates (create redundancy)
                n_per_cluster = pool_size // 2
                cluster_data = cluster_centers[c].unsqueeze(0) + 0.15 * torch.randn(n_per_cluster, d, device=device)
            else:
                # Sparse, informative cluster
                n_per_cluster = pool_size - 2*(pool_size//2)
                cluster_data = cluster_centers[c].unsqueeze(0) + 0.8 * torch.randn(n_per_cluster, d, device=device)
            x_pool_list.append(cluster_data)
        
        x_pool = torch.cat(x_pool_list, dim=0)
        
        # Add measurement noise to context (makes good conditioning matter more)
        noise_level = 0.3
        y_pool_clean = (A_true @ x_pool.T).T
        y_pool = y_pool_clean + noise_level * torch.randn_like(y_pool_clean)
        
        x_query = torch.randn(100, d, device=device)
        y_true = (A_true @ x_query.T).T

        # --- RANDOM SELECTION ---
        idx_r = torch.randperm(pool_size)[:m]
        xr, yr = x_pool[idx_r], y_pool[idx_r]
        Ar_hat = yr.T @ torch.linalg.pinv(xr.T)
        
        # --- ACTIVE SELECTION ---
        # Note: Do SVD on CPU to avoid MPS errors
        U, _, _ = torch.linalg.svd(x_pool.cpu(), full_matrices=False)
        scores = torch.sum(U**2, dim=1)
        _, idx_a = torch.topk(scores, m)
        xa, ya = x_pool[idx_a].to(device), y_pool[idx_a].to(device)
        Aa_hat = ya.T @ torch.linalg.pinv(xa.T)

        # --- INDEPENDENT EVALUATION ---
        with torch.no_grad():
            pred_r = model(Ar_hat.unsqueeze(0).expand(100, -1, -1), x_query)
            pred_a = model(Aa_hat.unsqueeze(0).expand(100, -1, -1), x_query)
            
            m_rand_acc.append(torch.mean((pred_r - y_true)**2).item())
            m_active_acc.append(torch.mean((pred_a - y_true)**2).item())

    res_rand.append(np.mean(m_rand_acc))
    res_active.append(np.mean(m_active_acc))
# --- Plotting ---
plt.figure(figsize=(8, 5))
plt.plot(m_range, res_rand, 'r--o', label='Passive ICL (Random)')
plt.plot(m_range, res_active, 'b-s', label='Active ICL (Leverage Scores)')
plt.yscale('log')
plt.xlabel("Number of Context Samples (m)")
plt.ylabel("MSE")
plt.title("Active vs. Passive In-Context Learning")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.show()