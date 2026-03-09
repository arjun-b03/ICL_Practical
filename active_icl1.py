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

    U, S, Vh = torch.linalg.svd(X, full_matrices=False)

    scores = torch.sum(U**2, dim=1)
    return scores

def run_active_icl_experiment(model, d, m_limit, pool_size=1000):

    A_true = torch.randn(d, d, device=device)
    x_pool = torch.randn(pool_size, d, device=device)
    y_pool = (A_true @ x_pool.T).T
    

    indices_rand = torch.randperm(pool_size)[:m_limit]
    x_rand, y_rand = x_pool[indices_rand], y_pool[indices_rand]
    

    scores = compute_leverage_scores(x_pool)
    _, indices_lev = torch.topk(scores, m_limit)
    x_lev, y_lev = x_pool[indices_lev], y_pool[indices_lev]
    

    x_query = torch.randn(100, d, device=device)
    y_true = (A_true @ x_query.T).T
    
    def get_mse(x_c, y_c):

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


model_path = f"models/trained_model_test_n_var_m_N_{config['N']}_n_{int(config['n0']*config['mul_ls'][-1])}_l1_{num2str_decimal(config['l1'])}_l2_{num2str_decimal(config['l2'])}_Ltype_{config['Ltype']}_Vtype_{config['Vtype']}.pt"
model = torch.load(model_path, map_location=device, weights_only=False)
model.eval()

def debug_active_icl_selection(pool_size=1000, m_limit=100):

    x_pool = torch.randn(pool_size, d).cpu() 
    
    indices_rand = torch.randperm(pool_size)[:m_limit]
    

    U, S, Vh = torch.linalg.svd(x_pool, full_matrices=False)
    scores = torch.sum(U**2, dim=1)
    _, indices_lev = torch.topk(scores, m_limit)
    

    cond_rand = torch.linalg.cond(x_pool[indices_rand])
    cond_lev = torch.linalg.cond(x_pool[indices_lev])
    
    print(f"Overlap: {len(np.intersect1d(indices_rand, indices_lev))} / {m_limit}")
    print(f"Condition Number (Random): {cond_rand.item():.2f}")
    print(f"Condition Number (Leverage): {cond_lev.item():.2f}")
    
    return indices_rand, indices_lev


debug_active_icl_selection()

pool_size = 10000

res_rand, res_active = [], []

for m in m_range:
    m_rand_acc, m_active_acc = [], []
    
    for _ in range(trials):
        A_true = torch.randn(d, d, device=device)
        

        num_clusters = 5
        cluster_centers = torch.randn(num_clusters, d, device=device) * 2.5
        cluster_ids = torch.randint(0, num_clusters, (pool_size,))
        x_pool = cluster_centers[cluster_ids] + 0.4 * torch.randn(pool_size, d, device=device)
        
        y_pool = (A_true @ x_pool.T).T
        x_query = torch.randn(100, d, device=device)
        y_true = (A_true @ x_query.T).T


        idx_r = torch.randperm(pool_size)[:m]
        xr, yr = x_pool[idx_r], y_pool[idx_r]
        Ar_hat = yr.T @ torch.linalg.pinv(xr.T)
        

        U, _, _ = torch.linalg.svd(x_pool.cpu(), full_matrices=False)
        scores = torch.sum(U**2, dim=1)
        _, idx_a = torch.topk(scores, m)
        xa, ya = x_pool[idx_a].to(device), y_pool[idx_a].to(device)
        Aa_hat = ya.T @ torch.linalg.pinv(xa.T)


        with torch.no_grad():
            pred_r = model(Ar_hat.unsqueeze(0).expand(100, -1, -1), x_query)
            pred_a = model(Aa_hat.unsqueeze(0).expand(100, -1, -1), x_query)
            
            m_rand_acc.append(torch.mean((pred_r - y_true)**2).item())
            m_active_acc.append(torch.mean((pred_a - y_true)**2).item())

    res_rand.append(np.mean(m_rand_acc))
    res_active.append(np.mean(m_active_acc))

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