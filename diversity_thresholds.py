import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

config = {
    "d": 10,            
    "n_ctx": 10,          
    "n_layer": 2,        
    "n_head": 4,          
    "n_embd": 64,         
    "noise_std": 0.05,
    "batch_size": 64,
    "lr": 3e-4,
    "epochs": 3000,       
    "alphas": [0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
}

# --- Data Generation ---

def get_fixed_basis(d):
    """Fixed basis U for the biased task"""
    H = torch.randn(d, d, device=device)
    U, _ = torch.linalg.qr(H)
    return U

def generate_task_batch(batch_size, d, alpha, U_fixed):
    """
    Generates A matrices based on alpha mixing.
    alpha = 0.0 -> Pure Biased (Fixed U)
    alpha = 1.0 -> Pure Diverse (Random U)
    """
    is_diverse = torch.rand(batch_size, device=device) < alpha
    n_diverse = is_diverse.sum().item()
    n_biased = batch_size - n_diverse
    
    A = torch.zeros(batch_size, d, d, device=device)
    
    # Biased tasks: A = U_fixed @ diag(lam) @ U_fixed.T
    if n_biased > 0:
        lam = torch.rand(n_biased, d, device=device) * 4 + 1
        L = torch.diag_embed(lam)
        U = U_fixed.unsqueeze(0).expand(n_biased, -1, -1)
        A[~is_diverse] = U @ L @ U.transpose(1, 2)
        
    # Diverse tasks: A = U_rand @ diag(lam) @ U_rand.T
    if n_diverse > 0:
        H = torch.randn(n_diverse, d, d, device=device)
        U, _ = torch.linalg.qr(H)
        lam = torch.rand(n_diverse, d, device=device) * 4 + 1
        L = torch.diag_embed(lam)
        A[is_diverse] = U @ L @ U.transpose(1, 2)
        
    return A

def get_batch(batch_size, d, n_ctx, alpha, U_fixed):
    """
    Returns sequence input (Batch, Seq_Len, Dim) and target y
    Seq: x1, y1, x2, y2, ..., x_q
    """
    A = generate_task_batch(batch_size, d, alpha, U_fixed)
    
    # Generate Context x (B, n_ctx, d)
    x_ctx = torch.randn(batch_size, n_ctx, d, device=device)
    y_ctx = (A @ x_ctx.transpose(1,2)).transpose(1,2) 
    # Add noise to context
    y_ctx += torch.randn_like(y_ctx) * config['noise_std']
    
    x_q = torch.randn(batch_size, 1, d, device=device)
    y_q = (A @ x_q.transpose(1,2)).transpose(1,2) # Target
    
    inputs = torch.zeros(batch_size, 2*n_ctx + 1, d, device=device)
    inputs[:, 0::2, :] = torch.cat([x_ctx, x_q], dim=1) # x's at 0, 2, 4...
    inputs[:, 1::2, :] = y_ctx # y's at 1, 3, 5...
    
    return inputs, y_q.squeeze(1)

class ICLTransformer(nn.Module):
    def __init__(self, d, n_embd, n_head, n_layer):
        super().__init__()
        self.d = d
        self.embed = nn.Linear(d, n_embd)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_embd, 
            nhead=n_head, 
            dim_feedforward=4*n_embd, 
            batch_first=True,
            norm_first=True # Better stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.predict = nn.Linear(n_embd, d)
        
        self.attn_weights = None 

    def forward(self, x):
        h = self.embed(x)
        
        seq_len = x.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)
        
        out = self.transformer(h, mask=mask)
        
        pred = self.predict(out[:, -1, :])
        return pred

def get_attention_weights(model, inputs):
    """
    Extracts attention map from the first head of the first layer
    """
    model.eval()
    with torch.no_grad():
        # Get embedding
        h = model.embed(inputs)
        seq_len = h.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)
        
        # Access the first layer's self-attention module
        layer = model.transformer.layers[0]
        
        # Manually run the self-attention part to get weights
        src = h
        q = k = v = src
        
        # Use the multihead_attn forward but ask for weights
        attn_output, attn_weights = layer.self_attn(
            q, k, v, 
            attn_mask=mask,
            average_attn_weights=False # Get all heads
        )
        return attn_weights # (Batch, Heads, Seq_Len, Seq_Len)


# --- Training Loop ---

U_fixed = get_fixed_basis(config['d'])

# Pre-compute test sets
print("Generating Test Sets...")
test_inputs_ood, test_y_ood = get_batch(500, config['d'], config['n_ctx'], 1.0, U_fixed) # alpha=1
test_inputs_biased, test_y_biased = get_batch(500, config['d'], config['n_ctx'], 0.0, U_fixed) # alpha=0

results = {
    'alphas': [],
    'test_ood': [],
    'test_biased': [],
    'models': {}
}

for alpha in config['alphas']:
    print(f"\nTraining Alpha = {alpha}")
    model = ICLTransformer(config['d'], config['n_embd'], config['n_head'], config['n_layer']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    criterion = nn.MSELoss()
    
    # Train
    for epoch in tqdm(range(config['epochs'])):
        inputs, y_true = get_batch(config['batch_size'], config['d'], config['n_ctx'], alpha, U_fixed)
        pred = model(inputs)
        loss = criterion(pred, y_true)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    # Evaluate
    model.eval()
    with torch.no_grad():
        pred_ood = model(test_inputs_ood)
        err_ood = criterion(pred_ood, test_y_ood).item()
        
        pred_biased = model(test_inputs_biased)
        err_biased = criterion(pred_biased, test_y_biased).item()
        
    print(f"  Biased Error: {err_biased:.4f}")
    print(f"  OOD Error:    {err_ood:.4f}")
    
    results['alphas'].append(alpha)
    results['test_ood'].append(err_ood)
    results['test_biased'].append(err_biased)
    results['models'][alpha] = model

# --- Plotting Results ---

plt.figure(figsize=(10, 6))
plt.plot(results['alphas'], results['test_biased'], 'g-o', label='Test Error (Biased)', linewidth=2, markersize=8)
plt.plot(results['alphas'], results['test_ood'], 'r-s', label='Test Error (OOD)', linewidth=2, markersize=8)
plt.xlabel('Diversity Alpha', fontsize=12)
plt.ylabel('MSE', fontsize=12)
plt.title('Transition from Biased Prior to Generalization', fontsize=13, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('icl_transition.png', dpi=150)
print("\n✓ Saved performance plot to icl_transition.png")

# --- FIXED Phase 3: Mechanism Check with Averaging ---


print("\n" + "="*70)
print("ATTENTION MECHANISM ANALYSIS")
print("="*70)

num_test_samples = 50  # More samples for robust statistics

# For each alpha, analyze attention preference for x vs y tokens
attention_stats = {
    'alphas': [],
    'avg_attention_to_x': [],
    'avg_attention_to_y': [],
    'std_attention_to_x': [],
    'std_attention_to_y': [],
    'entropy': [],  # Measure of attention spread
    'y_preference': []  # (attn to y) - (attn to x)
}

for alpha in results['alphas']:
    print(f"\nAnalyzing α={alpha:.2f}...")
    model = results['models'][alpha]
    
    attn_to_x_samples = []
    attn_to_y_samples = []
    entropy_samples = []
    
    for _ in range(num_test_samples):
        # Generate diverse test task
        sample_input, _ = get_batch(1, config['d'], config['n_ctx'], 1.0, U_fixed)
        attn_weights = get_attention_weights(model, sample_input)
        
        # Get query token attention (last row)
        query_attn = attn_weights[0, 0, -1, :].cpu().numpy()
        
        # Separate x and y positions
        # Positions: 0:x1, 1:y1, 2:x2, 3:y2, ..., last:xq
        x_positions = list(range(0, len(query_attn)-1, 2))  # Even indices (except last)
        y_positions = list(range(1, len(query_attn)-1, 2))  # Odd indices
        
        # Sum attention to x vs y tokens
        attn_to_x = query_attn[x_positions].sum()
        attn_to_y = query_attn[y_positions].sum()
        
        attn_to_x_samples.append(attn_to_x)
        attn_to_y_samples.append(attn_to_y)
        
        # Compute entropy (measure of spread)
        # High entropy = diffuse, low entropy = focused
        probs = query_attn + 1e-10  # Avoid log(0)
        entropy = -np.sum(probs * np.log(probs))
        entropy_samples.append(entropy)
    
    # Store statistics
    attention_stats['alphas'].append(alpha)
    attention_stats['avg_attention_to_x'].append(np.mean(attn_to_x_samples))
    attention_stats['avg_attention_to_y'].append(np.mean(attn_to_y_samples))
    attention_stats['std_attention_to_x'].append(np.std(attn_to_x_samples))
    attention_stats['std_attention_to_y'].append(np.std(attn_to_y_samples))
    attention_stats['entropy'].append(np.mean(entropy_samples))
    attention_stats['y_preference'].append(
        np.mean(attn_to_y_samples) - np.mean(attn_to_x_samples)
    )

# ===== Visualization 1: X vs Y Attention Over Alpha =====

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Attention to X vs Y
ax = axes[0, 0]
ax.plot(attention_stats['alphas'], attention_stats['avg_attention_to_x'], 
        'b-o', label='Attention to x tokens', linewidth=2, markersize=8)
ax.plot(attention_stats['alphas'], attention_stats['avg_attention_to_y'], 
        'r-s', label='Attention to y tokens', linewidth=2, markersize=8)
ax.fill_between(attention_stats['alphas'], 
                np.array(attention_stats['avg_attention_to_x']) - np.array(attention_stats['std_attention_to_x']),
                np.array(attention_stats['avg_attention_to_x']) + np.array(attention_stats['std_attention_to_x']),
                alpha=0.3, color='blue')
ax.fill_between(attention_stats['alphas'], 
                np.array(attention_stats['avg_attention_to_y']) - np.array(attention_stats['std_attention_to_y']),
                np.array(attention_stats['avg_attention_to_y']) + np.array(attention_stats['std_attention_to_y']),
                alpha=0.3, color='red')
ax.set_xlabel('Training Diversity (α)', fontsize=12)
ax.set_ylabel('Total Attention Weight', fontsize=12)
ax.set_title('Query Token Attention: X vs Y Positions', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Plot 2: Y Preference (Y - X)
ax = axes[0, 1]
ax.plot(attention_stats['alphas'], attention_stats['y_preference'], 
        'g-D', linewidth=2.5, markersize=8)
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax.fill_between(attention_stats['alphas'], attention_stats['y_preference'], 0, 
                alpha=0.3, color='green')
ax.set_xlabel('Training Diversity (α)', fontsize=12)
ax.set_ylabel('Y Preference (Attn_y - Attn_x)', fontsize=12)
ax.set_title('Preference for Y-tokens (Information Content)', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)

# Plot 3: Attention Entropy
ax = axes[1, 0]
ax.plot(attention_stats['alphas'], attention_stats['entropy'], 
        'purple', marker='o', linewidth=2.5, markersize=8)
ax.set_xlabel('Training Diversity (α)', fontsize=12)
ax.set_ylabel('Attention Entropy', fontsize=12)
ax.set_title('Attention Spread (High = Diffuse, Low = Focused)', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)

# Plot 4: Performance vs Y-Preference
ax = axes[1, 1]
scatter = ax.scatter(attention_stats['y_preference'], results['test_ood'], 
                    c=attention_stats['alphas'], cmap='viridis', s=150, alpha=0.7, edgecolors='black')
plt.colorbar(scatter, ax=ax, label='α')
ax.set_xlabel('Y-token Preference', fontsize=12)
ax.set_ylabel('OOD Test Error', fontsize=12)
ax.set_title('OOD Performance vs Attention Mechanism', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)

# Add alpha labels to points
for i, alpha in enumerate(attention_stats['alphas']):
    ax.annotate(f'{alpha:.2f}', 
               (attention_stats['y_preference'][i], results['test_ood'][i]),
               fontsize=8, ha='right', va='bottom')

plt.tight_layout()
plt.savefig('attention_mechanism_analysis.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved attention mechanism analysis")

# ===== Visualization 2: Representative Attention Patterns =====

# For each alpha, show ONE representative sample (median entropy)
fig2, axes2 = plt.subplots(3, 3, figsize=(15, 15))
axes2 = axes2.flatten()

for idx, alpha in enumerate(results['alphas']):
    if idx >= len(axes2):
        break
        
    model = results['models'][alpha]
    
    # Collect samples and find median entropy one
    samples = []
    for _ in range(num_test_samples):
        sample_input, _ = get_batch(1, config['d'], config['n_ctx'], 1.0, U_fixed)
        attn_weights = get_attention_weights(model, sample_input)
        query_attn = attn_weights[0, 0, -1, :].cpu().numpy()
        
        probs = query_attn + 1e-10
        entropy = -np.sum(probs * np.log(probs))
        samples.append((entropy, query_attn, attn_weights[0, 0, :, :].cpu().numpy()))
    
    # Pick median entropy sample as "representative"
    samples.sort(key=lambda x: x[0])
    median_sample = samples[len(samples)//2]
    query_attn = median_sample[1]
    
    # Plot
    ax = axes2[idx]
    seq_len = len(query_attn)
    
    # Color code x vs y
    colors = ['#3498db' if i % 2 == 0 else '#e74c3c' for i in range(seq_len)]
    ax.bar(range(seq_len), query_attn, color=colors, alpha=0.7, edgecolor='black', linewidth=0.8)
    
    # Highlight y positions
    y_positions = list(range(1, seq_len-1, 2))
    for pos in y_positions:
        ax.axvline(x=pos, color='red', alpha=0.2, linewidth=2)
    
    ax.set_title(f'α={alpha:.2f}\nY-pref: {attention_stats["y_preference"][idx]:.3f}, OOD: {results["test_ood"][idx]:.3f}',
                fontsize=10, fontweight='bold')
    ax.set_xlabel('Position', fontsize=9)
    ax.set_ylabel('Attention', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, max(query_attn) * 1.1])

plt.tight_layout()
plt.savefig('attention_representative_samples.png', dpi=150, bbox_inches='tight')
print("✓ Saved representative attention patterns")

# ===== Visualization 3: Heatmap of Full Attention (AVERAGED over samples) =====

# First pass: collect all averaged attention matrices to find global min/max
all_avg_attns = {}
for idx, alpha in enumerate(results['alphas']):
    model = results['models'][alpha]
    attn_accumulator = None
    n_samples_for_avg = 100
    
    for _ in range(n_samples_for_avg):
        sample_input, _ = get_batch(1, config['d'], config['n_ctx'], 1.0, U_fixed)
        attn_weights = get_attention_weights(model, sample_input)
        full_attn = attn_weights[0, 0, :, :].cpu().numpy()
        
        if attn_accumulator is None:
            attn_accumulator = full_attn
        else:
            attn_accumulator += full_attn
    
    all_avg_attns[alpha] = attn_accumulator / n_samples_for_avg

fig3, axes3 = plt.subplots(3, 3, figsize=(16, 16))
axes3 = axes3.flatten()

for idx, alpha in enumerate(results['alphas']):
    if idx >= len(axes3):
        break
    
    avg_attn = all_avg_attns[alpha]
    
    ax = axes3[idx]
    
    # NO row normalization - show raw averaged attention
    # This makes patterns more comparable across alphas
    im = ax.imshow(avg_attn, cmap='viridis', aspect='auto', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Attention')
    
    ax.set_title(f'α={alpha:.2f} (avg over {n_samples_for_avg} samples)\nBiased: {results["test_biased"][idx]:.3f}, OOD: {results["test_ood"][idx]:.3f}',
                fontsize=10, fontweight='bold')
    ax.set_xlabel('Source Position (x:even, y:odd)', fontsize=9)
    ax.set_ylabel('Target Position', fontsize=9)
    
    # Add grid to separate x and y positions
    seq_len = avg_attn.shape[0]
    for pos in range(1, seq_len, 2):
        ax.axhline(y=pos-0.5, color='cyan', linewidth=0.5, alpha=0.7)
        ax.axvline(x=pos-0.5, color='cyan', linewidth=0.5, alpha=0.7)
    
    # Add tick labels showing x/y
    tick_labels = []
    for i in range(seq_len):
        if i == seq_len - 1:
            tick_labels.append('xq')
        elif i % 2 == 0:
            tick_labels.append(f'x{i//2+1}')
        else:
            tick_labels.append(f'y{i//2+1}')
    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(tick_labels, fontsize=6, rotation=45)
    ax.set_yticks(range(seq_len))
    ax.set_yticklabels(tick_labels, fontsize=6)

plt.tight_layout()
plt.savefig('attention_heatmaps_averaged.png', dpi=150, bbox_inches='tight')
print("✓ Saved averaged attention heatmaps")

# ===== Visualization 4: Query-only attention (most important row) =====

fig4, axes4 = plt.subplots(3, 3, figsize=(16, 12))
axes4 = axes4.flatten()

for idx, alpha in enumerate(results['alphas']):
    if idx >= len(axes4):
        break
        
    model = results['models'][alpha]
    
    # Collect query attention from many samples
    query_attns = []
    n_samples_for_avg = 100
    
    for _ in range(n_samples_for_avg):
        sample_input, _ = get_batch(1, config['d'], config['n_ctx'], 1.0, U_fixed)
        attn_weights = get_attention_weights(model, sample_input)
        query_attn = attn_weights[0, 0, -1, :-1].cpu().numpy()  # Exclude self-attention
        query_attns.append(query_attn)
    
    query_attns = np.array(query_attns)
    avg_query_attn = query_attns.mean(axis=0)
    std_query_attn = query_attns.std(axis=0)
    
    ax = axes4[idx]
    seq_len = len(avg_query_attn)
    x_pos = np.arange(seq_len)
    
    # Color based on x (blue) vs y (red) positions
    colors = ['#3498db' if i % 2 == 0 else '#e74c3c' for i in range(seq_len)]
    
    bars = ax.bar(x_pos, avg_query_attn, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.errorbar(x_pos, avg_query_attn, yerr=std_query_attn, fmt='none', color='black', 
                capsize=2, linewidth=0.5, alpha=0.5)
    
    # Compute x vs y total attention
    x_total = avg_query_attn[0::2].sum()
    y_total = avg_query_attn[1::2].sum()
    
    ax.set_title(f'α={alpha:.2f} | Σx={x_total:.2f}, Σy={y_total:.2f}\nOOD: {results["test_ood"][idx]:.3f}',
                fontsize=10, fontweight='bold')
    ax.set_xlabel('Source Position', fontsize=9)
    ax.set_ylabel('Attention Weight', fontsize=9)
    
    # Add x/y labels
    tick_labels = [f'x{i//2+1}' if i % 2 == 0 else f'y{i//2+1}' for i in range(seq_len)]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels, fontsize=7, rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add legend
    if idx == 0:
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#3498db', label='x tokens'),
                          Patch(facecolor='#e74c3c', label='y tokens')]
        ax.legend(handles=legend_elements, fontsize=8, loc='upper right')

plt.tight_layout()
plt.savefig('query_attention_patterns.png', dpi=150, bbox_inches='tight')
print("✓ Saved query attention pattern analysis")

# ===== Visualization 5: All Heads Average (more robust patterns) =====

fig5, axes5 = plt.subplots(3, 3, figsize=(16, 16))
axes5 = axes5.flatten()

for idx, alpha in enumerate(results['alphas']):
    if idx >= len(axes5):
        break
        
    model = results['models'][alpha]
    
    # Average over ALL heads and many samples
    attn_accumulator = None
    n_samples_for_avg = 100
    
    for _ in range(n_samples_for_avg):
        sample_input, _ = get_batch(1, config['d'], config['n_ctx'], 1.0, U_fixed)
        attn_weights = get_attention_weights(model, sample_input)
        # Average across ALL heads (index 1)
        all_heads_attn = attn_weights[0, :, :, :].mean(dim=0).cpu().numpy()
        
        if attn_accumulator is None:
            attn_accumulator = all_heads_attn
        else:
            attn_accumulator += all_heads_attn
    
    avg_attn = attn_accumulator / n_samples_for_avg
    
    ax = axes5[idx]
    
    # NO row normalization - show raw averaged attention
    im = ax.imshow(avg_attn, cmap='viridis', aspect='auto', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Attention')
    
    ax.set_title(f'α={alpha:.2f} (all heads avg)\nBiased: {results["test_biased"][idx]:.3f}, OOD: {results["test_ood"][idx]:.3f}',
                fontsize=10, fontweight='bold')
    ax.set_xlabel('Source Position', fontsize=9)
    ax.set_ylabel('Target Position', fontsize=9)
    
    seq_len = avg_attn.shape[0]
    tick_labels = []
    for i in range(seq_len):
        if i == seq_len - 1:
            tick_labels.append('xq')
        elif i % 2 == 0:
            tick_labels.append(f'x{i//2+1}')
        else:
            tick_labels.append(f'y{i//2+1}')
    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(tick_labels, fontsize=6, rotation=45)
    ax.set_yticks(range(seq_len))
    ax.set_yticklabels(tick_labels, fontsize=6)

plt.tight_layout()
plt.savefig('attention_heatmaps_all_heads.png', dpi=150, bbox_inches='tight')
print("✓ Saved all-heads averaged attention heatmaps")

print("\n" + "="*70)
print("✓✓✓ CORRECT ATTENTION ANALYSIS COMPLETE ✓✓✓")
print("="*70)
print("\nKey Findings:")
print(f"  α=0.0: Y-preference = {attention_stats['y_preference'][0]:.3f}")
print(f"  α=1.0: Y-preference = {attention_stats['y_preference'][-1]:.3f}")
print(f"  Change: {attention_stats['y_preference'][-1] - attention_stats['y_preference'][0]:.3f}")
print("\nExpected behavior:")
print("  - Low α: Diffuse attention (high entropy), no y-preference")
print("  - High α: Focused on y-tokens (low entropy), strong y-preference")
print("="*70)