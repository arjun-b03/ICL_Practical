import torch
import torch.nn as nn
import numpy as np
import sys
sys.path.insert(0, '.')
from Net.Net import PQModelop

# Use same device as Net.py
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else
                      "cpu")
print(f"Using device: {device}")

d = 10
m_ctx = 8  # Fewer context samples 
noise_std = 0.0  # No noise - pure undersampling
epochs = 5000  # Much more training

# Create fixed basis
H = torch.randn(d, d, device=device)
U_fixed, _ = torch.linalg.qr(H)

def generate_biased_task(U_fixed, batch_size):
    lambdas = torch.randn(batch_size, d, device=device).abs() + 0.1 
    L = torch.diag_embed(lambdas)
    U_batch = U_fixed.unsqueeze(0).expand(batch_size, -1, -1)
    A = U_batch @ L @ U_batch.transpose(1, 2)
    return A

def generate_diverse_task(batch_size, d):
    A_list = []
    for _ in range(batch_size):
        H = torch.randn(d, d, device=device)
        U_random, _ = torch.linalg.qr(H)
        lambdas = torch.randn(d, device=device).abs() + 0.1
        L = torch.diag(lambdas)
        A = U_random @ L @ U_random.T
        A_list.append(A)
    return torch.stack(A_list, dim=0)

# Initialize model
model = PQModelop(d)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

print(f'Training for {epochs} epochs on BIASED data...')
losses = []
for epoch in range(epochs):
    batch_size = 32
    A_batch = generate_biased_task(U_fixed, batch_size)
    
    x_c = torch.randn(batch_size, m_ctx, d, device=device)
    y_c = (A_batch @ x_c.transpose(1, 2)).transpose(1, 2)
    y_c = y_c + noise_std * torch.randn_like(y_c)
    
    y_c_T = y_c.transpose(1, 2)
    x_c_T = x_c.transpose(1, 2)
    A_hat = y_c_T @ torch.linalg.pinv(x_c_T)
    
    x_q = torch.randn(batch_size, d, device=device)
    y_q = (A_batch @ x_q.unsqueeze(-1)).squeeze(-1)
    
    pred = model(A_hat, x_q)
    loss = criterion(pred, y_q)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

print(f'Initial loss: {losses[0]:.4f}')
print(f'Final loss: {losses[-1]:.4f}')
print(f'Loss decreased: {losses[0] > losses[-1]}')
print(f'P diagonal mean: {model.P.diag().mean().item():.4f}')

# Test on ID (biased) and OOD (diverse)
model.eval()
with torch.no_grad():
    # ID Test
    id_errors = []
    for _ in range(50):
        A_test = generate_biased_task(U_fixed, 1).squeeze(0)
        x_c = torch.randn(m_ctx, d, device=device)
        y_c = (A_test @ x_c.T).T + noise_std * torch.randn(m_ctx, d, device=device)
        A_hat = y_c.T @ torch.linalg.pinv(x_c.T)
        x_test = torch.randn(50, d, device=device)
        y_test = (A_test @ x_test.T).T
        A_hat_batch = A_hat.unsqueeze(0).expand(50, -1, -1)
        pred = model(A_hat_batch, x_test)
        id_errors.append(torch.mean((pred - y_test)**2).item())
    
    # OOD Test
    ood_errors = []
    for _ in range(50):
        A_test = generate_diverse_task(1, d).squeeze(0)
        x_c = torch.randn(m_ctx, d, device=device)
        y_c = (A_test @ x_c.T).T + noise_std * torch.randn(m_ctx, d, device=device)
        A_hat = y_c.T @ torch.linalg.pinv(x_c.T)
        x_test = torch.randn(50, d, device=device)
        y_test = (A_test @ x_test.T).T
        A_hat_batch = A_hat.unsqueeze(0).expand(50, -1, -1)
        pred = model(A_hat_batch, x_test)
        ood_errors.append(torch.mean((pred - y_test)**2).item())

print(f'\nTrained on BIASED (alpha=0):')
print(f'  ID Test Error: {np.mean(id_errors):.4f}')
print(f'  OOD Test Error: {np.mean(ood_errors):.4f}')
print(f'  OOD should be HIGHER than ID if Proposition 1 holds')
