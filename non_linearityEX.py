import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from utils.train_utils import train_mdl, eval_mdl
from utils.data_utils import generate_A_inv
from RM.test_sn.config import config, num2str_decimal, train_config
from Net.Net import PQModelop
from utils.utils import device

# --- Settings ---
d, l1, l2 = config["d"], config["l1"], config["l2"]
Ltype, Vtype = config["Ltype"], config["Vtype"]
N_tasks = config["N"]
n_context = int(config["n0"] * config["mul_ls"][-1]) # Max training context

def generate_nonlinear_data(A, x):
    """
    Generates non-linear mapping: y = ReLU(x) @ A.T or A @ ReLU(x)
    Works for both single A (broadcasting) and batched A.
    """
    # Use torch.matmul (@) to allow A to broadcast over the rows of x
    # Input x shape: (N, d), Input A shape: (d, d) or (1, d, d)
    return torch.matmul(torch.relu(x), A.transpose(-1, -2).conj()) #

def generate_nonlinear_dataset_batched(A_batch, x_batch, batch_size=1000):
    """
    Processes the data in chunks to avoid 'Invalid buffer size' (OOM) errors.
    """
    y_list = []
    N = A_batch.shape[0]
    
    for i in range(0, N, batch_size):
        A_chunk = A_batch[i : i + batch_size]
        x_chunk = x_batch[i : i + batch_size]
        
        # Apply ReLU(x) and perform batched multiplication
        # x_chunk: [B, d] -> [B, 1, d]
        # A_chunk: [B, d, d]
        # Result y: [B, d]
        y_chunk = torch.bmm(A_chunk, torch.relu(x_chunk).unsqueeze(2)).squeeze(2)
        y_list.append(y_chunk)
        
    return torch.cat(y_list, dim=0)


# --- 1. Data Generation ---
print("Generating Non-Linear Synthetic Data...")
x_train = torch.randn(N_tasks, d, device=device)
A_train = generate_A_inv(N_tasks, d, l1=l1, l2=l2, Ltype=Ltype, Vtype=Vtype).to(device)
y_train_nonlin = generate_nonlinear_dataset_batched(A_train, x_train, batch_size=1024)

An_list = []
for i in range(N_tasks):
    x_c = torch.randn(n_context, d, device=device)
    # Pass A_train[i] directly without unsqueeze if using matmul
    y_c = generate_nonlinear_data(A_train[i], x_c) #
    
    # Reconstruct the linear estimate An
    An_estimate = y_c.T @ torch.linalg.pinv(x_c.T) #
    An_list.append(An_estimate)
An_batch = torch.stack(An_list)


print("Training Linear Model on Non-Linear tasks...")
model_nonlin = train_mdl(
    d, A_train, An_batch, x_train, y_train_nonlin, 
    init_weight='op', 
    num_epochs=train_config["epochs"], 
    lr=train_config["learning_rate"]
)
m_test_range = [100, 500, 1000, 5000, 10000]
mse_results = []

for m in m_test_range:
    # Generate test operator and context
    A_test = generate_A_inv(1, d, l1=l1, l2=l2, Ltype=Ltype, Vtype=Vtype).to(device).squeeze(0)
    x_c_test = torch.randn(m, d, device=device)
    y_c_test = generate_nonlinear_data(A_test, x_c_test)
    
    # Corrected Linear Estimate: An = (X_c_inv @ Y_c).T or Y_c.T @ pinv(X_c.T)
    # y_c_test: [m, d], x_c_test: [m, d]
    An_test = torch.linalg.pinv(x_c_test) @ y_c_test # Result: [d, d]
    An_test = An_test.T # Match the model's expected input structure
    
    # Query Data
    x_query = torch.randn(100, d, device=device)
    y_true = generate_nonlinear_data(A_test, x_query)
    
    with torch.no_grad():
        # Expand An_test to match query batch size
        An_input = An_test.unsqueeze(0).expand(100, -1, -1)
        y_pred = model_nonlin(An_input, x_query)
        mse = torch.mean((y_pred - y_true)**2).item()
        mse_results.append(mse)
# Plotting the Approximation Ceiling
plt.figure(figsize=(8, 5))
plt.loglog(m_test_range, mse_results, '-o', label='PQ Model on ReLU(x)')
plt.loglog(m_test_range, [mse_results[0]*(m/m_test_range[0])**(-1) for m in m_test_range], '--', label='O(m^-1) Reference')
plt.xlabel("Inference Context Length (m)")
plt.ylabel("MSE")
plt.title("Linear Transformer Approximation of Non-Linear ReLU System")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.show()