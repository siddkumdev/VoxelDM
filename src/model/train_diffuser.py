"""
train_diffusion.py — Latent Diffusion Training Loop (DiT-Lite Upgrade)
Teaches the AdaLN Denoiser how to turn static noise into perfect architectural blueprints.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import math

from model.diffusion_model import LatentDenoiser

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_PATH = "latent_dataset.pt"
OUTPUT_WEIGHT = "weights/diffusion_best.pth"

# Training Hyperparameters
EPOCHS = 20000      
# DROP BATCH SIZE: Conv3D uses significantly more VRAM. 
# If this still OOMs, drop it to 64.
BATCH_SIZE = 256 
LR = 1e-4

# Diffusion Hyperparameters
TIMESTEPS = 1000    # How many steps of static noise to use
BETA_START = 1e-4   # A tiny bit of noise
BETA_END = 0.02     # A lot of noise
# ───────────────────────────────────────────────────────────────────────────────

def get_noise_schedule(timesteps, device):
    """Upgraded Cosine Schedule for high-dimensional stability."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / (1.0 + 0.008) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999) 
    
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(device).float()
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(device).float()
    
    return sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod

def extract(a, t, x_shape):
    """Helper function to pick the right amount of noise for the current timestep."""
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Firing up 3D-Aware AdaLN Latent Diffusion Training on {device}!")

    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: Could not find {DATA_PATH}. Run extract_latents.py first!")
        return

    print("Loading Extracted Memories...")
    dataset_dict = torch.load(DATA_PATH, weights_only=True)
    z_data = dataset_dict["z"]           
    text_data = dataset_dict["text_emb"] 
    
    # --- BOTTLENECK 1 FIX: THE LATENT SCALAR ---
    # Calculate the scalar needed to force the dataset's standard deviation to ~1.0
    # WITHOUT shifting the center (no mean subtraction).
    raw_std = z_data.std().item()
    SCALING_FACTOR = 1.0 / raw_std
    
    print(f"🌟 RAW Latent Std: {raw_std:.4f}")
    print(f"🌟 NEW SCALING_FACTOR: {SCALING_FACTOR:.6f} <--- WRITE THIS DOWN FOR GENERATION!")
    
    # Apply the scalar (Replaces Z-score normalization)
    z_data = z_data * SCALING_FACTOR
    
    # --- BOTTLENECK 2 PREP: CLAMPING BOUNDS ---
    print(f"📊 Scaled Dataset Min: {z_data.min().item():.4f} <--- USE THIS MIN IN GENERATION CLAMP!")
    print(f"📊 Scaled Dataset Max: {z_data.max().item():.4f} <--- USE THIS MAX IN GENERATION CLAMP!")
    
    dataset = TensorDataset(z_data, text_data)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print("Building the Upgraded 3D DiT-Lite Denoiser...")
    model = LatentDenoiser(latent_dim=1024, text_dim=384, time_dim=256, hidden_dim=1024, num_blocks=6).to(device)
    
    # --- VISIBILITY ADDITION: Explicit Compilation Note ---
    print("\n🛠️  Compiling model graph... (This will hang for ~3-5 mins on the first batch!)")
    # Using 'default' instead of 'reduce-overhead' can sometimes speed up the initial trace
    model = torch.compile(model) 

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = get_noise_schedule(TIMESTEPS, device)
    scaler = torch.amp.GradScaler('cuda') 

    os.makedirs("weights", exist_ok=True)
    
    # ✅ ADD THIS LINE RIGHT HERE:
    best_loss = float('inf')

    print("\n🌪️  Commencing 3D Diffusion Training Loop...")    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        # --- VISIBILITY ADDITION: Inner Progress Bar ---
        # This shows you exactly which batch is currently being processed
        batch_pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}", leave=True)
        
        for batch_idx, (batch_z, batch_text) in enumerate(batch_pbar):
            batch_z = batch_z.to(device)
            batch_text = batch_text.to(device)
            batch_size = batch_z.size(0)

            t = torch.randint(0, TIMESTEPS, (batch_size,), device=device).long()
            noise = torch.randn_like(batch_z)

            sqrt_alpha_t = extract(sqrt_alphas_cumprod, t, batch_z.shape)
            sqrt_one_minus_alpha_t = extract(sqrt_one_minus_alphas_cumprod, t, batch_z.shape)
            noisy_z = (sqrt_alpha_t * batch_z) + (sqrt_one_minus_alpha_t * noise)

            if torch.rand(1).item() < 0.15:
                batch_text = torch.zeros_like(batch_text)

            optimizer.zero_grad()
            
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                predicted_noise = model(noisy_z, t, batch_text)
                loss = F.mse_loss(predicted_noise, noise)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()

            current_loss = loss.item()
            total_loss += current_loss
            
            # --- VISIBILITY ADDITION: Live Postfix ---
            if batch_idx == 0 and epoch == 0:
                print("\n✅ First batch captured! Compilation complete.")
            
            batch_pbar.set_postfix({"loss": f"{current_loss:.6f}"})

        avg_loss = total_loss / len(dataloader)
        
        # Increased print frequency to every epoch for your current debug phase
        print(f"📊 Epoch {epoch+1} Complete | Avg MSE: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), OUTPUT_WEIGHT)
if __name__ == "__main__":
    main()