"""
test_diffusion_brain.py — The Diffusion X-Ray
Compares Real Latent Blueprints vs. Generated Blueprints to see if the Denoiser 
actually learned the map, completely bypassing the VAE!
"""
import math
import sys
from pathlib import Path
from tqdm import tqdm

# Add the parent directory (src/model) to Python's path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
from model.diffusion_model import LatentDenoiser

# ── Configuration ──────────────────────────────────────────────────────────────
DIFFUSION_WEIGHTS = "weights/diffusion_best.pth"
LATENT_DATASET = "latent_dataset.pt"
NUM_SAMPLES = 200 # How many blueprints to compare
# ───────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_fake_latents(model, text_embs, device, timesteps=1000, guidance_scale=6.0, rescale_phi=0.0):
    """Generates fake blueprints from pure noise using the updated COSINE math."""
    model.eval()
    batch_size = text_embs.shape[0]
    
    z = torch.randn(batch_size, 1024, device=device)
    uncond_emb = torch.zeros(batch_size, 384, device=device)

    # --- THE COSINE FIX ---
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64, device=device)
    alphas_cumprod_cos = torch.cos(((x / timesteps) + 0.008) / (1.0 + 0.008) * torch.pi * 0.5) ** 2
    alphas_cumprod_cos = alphas_cumprod_cos / alphas_cumprod_cos[0]
    
    betas = 1 - (alphas_cumprod_cos[1:] / alphas_cumprod_cos[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999).float()
    
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    # ---------------------------------------------

    # ✅ Added the tqdm progress bar here
    for i in tqdm(reversed(range(timesteps)), total=timesteps, desc="Dreaming Blueprints", leave=False):
        t = torch.full((batch_size,), i, device=device, dtype=torch.long)
        
        # PRECISION FIX: Match training data types exactly to prevent Conv3D math explosions
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            noise_cond = model(z, t, text_embs)
            noise_uncond = model(z, t, uncond_emb)
            
        predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        # ✅ THE CFG RESCALE FIX: Restored the variance governor
        if rescale_phi > 0.0:
            std_cond = noise_cond.std(dim=-1, keepdim=True)
            std_cfg = predicted_noise.std(dim=-1, keepdim=True)
            rescaled_noise = predicted_noise * (std_cond / (std_cfg + 1e-5))
            predicted_noise = rescale_phi * rescaled_noise + (1.0 - rescale_phi) * predicted_noise

        alpha_t = alphas[t].unsqueeze(-1)
        alpha_cumprod_t = alphas_cumprod[t].unsqueeze(-1)
        beta_t = betas[t].unsqueeze(-1)

        if i > 0:
            noise = torch.randn_like(z)
        else:
            noise = torch.zeros_like(z) 

        z = (1.0 / torch.sqrt(alpha_t)) * (
            z - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * predicted_noise
        ) + torch.sqrt(beta_t) * noise
        
        # ✅ GUARDRAIL FIX: Updated to match your exact dataset bounds
        z = torch.clamp(z, min=-13.76, max=11.54)
        
    return z

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🧠 Starting 3D Diffusion Brain X-Ray...")

    # 1. Load the REAL blueprints
    print("Loading Real Blueprints from dataset...")
    dataset_dict = torch.load(LATENT_DATASET, weights_only=True)
    z_data = dataset_dict["z"]
    text_data = dataset_dict["text_emb"]

    # --- BOTTLENECK 1 FIX: THE LATENT SCALAR ---
    raw_std = z_data.std().item()
    SCALING_FACTOR = 1.0 / raw_std
    print(f"🌟 RAW Latent Std: {raw_std:.4f}")
    print(f"🌟 SCALING_FACTOR Applied: {SCALING_FACTOR:.6f}")
    
    real_z = (z_data[:NUM_SAMPLES] * SCALING_FACTOR).to(device)
    prompts = text_data[:NUM_SAMPLES].to(device)

    # 2. Load the Denoiser (matching training initialization)
    print("Loading Denoiser Weights...")
    
    # --- ARCHITECTURE FIX: hidden_dim=1024, num_blocks=6 ---
    denoiser = LatentDenoiser(latent_dim=1024, text_dim=384, time_dim=256, hidden_dim=1024, num_blocks=6).to(device)
    
    state_dict = torch.load(DIFFUSION_WEIGHTS, map_location=device, weights_only=True)
    
    clean_state_dict = {}
    for key, val in state_dict.items():
        # Remove '_orig_mod.' if it exists
        clean_key = key.replace("_orig_mod.", "") if key.startswith("_orig_mod.") else key
        clean_state_dict[clean_key] = val
        
    denoiser.load_state_dict(clean_state_dict)    
    
    # 3. Generate the FAKE blueprints using the exact same text prompts
    print(f"Dreaming up {NUM_SAMPLES} Fake Blueprints. This will take a moment...")
    
    # SPEED UP 1: Turn the PyTorch Compiler on for Inference (Works great for 3D Conv)
    print("🛠️ Compiling inference graph (will hang for ~1 min)...")
    denoiser = torch.compile(denoiser)
    
    # SPEED UP 2: The Chunker (Prevents VRAM Spillover)
    CHUNK_SIZE = 8
    all_fake_z = []
    
    for i in range(0, NUM_SAMPLES, CHUNK_SIZE):
        current_batch_size = min(CHUNK_SIZE, NUM_SAMPLES - i)
        print(f"\n--- Processing Batch {(i//CHUNK_SIZE) + 1} of {math.ceil(NUM_SAMPLES/CHUNK_SIZE)} ---")
        chunk_prompts = prompts[i : i + current_batch_size]
        
        # ✅ ANTI-COLLAPSE SETTINGS: CFG 6.0, Rescale 0.0
# ✅ THE GOLDILOCKS ZONE
        chunk_fake_z = generate_fake_latents(
            denoiser, chunk_prompts, device, 
            guidance_scale=4.5,   # Push it hard enough to spread out...
            rescale_phi=1,     # ...but use the compressor to catch the explosion!
            timesteps=1000
        )
        all_fake_z.append(chunk_fake_z)

    # Stitch the chunks back together for the PCA map
    fake_z_normalized = torch.cat(all_fake_z, dim=0)
    
    # 4. Bring them down to CPU for math and plotting
    real_cpu = real_z.cpu().numpy()
    fake_cpu = fake_z_normalized.cpu().numpy()

    print("\n📊 Mathematical Comparison:")
    print("   (Because we used a Scaling Factor, STD should be close to 1.0, Mean will stay near 0.0)")
    print(f"  Real Z -> Mean: {real_cpu.mean():.4f}, Std: {real_cpu.std():.4f}")
    print(f"  Fake Z -> Mean: {fake_cpu.mean():.4f}, Std: {fake_cpu.std():.4f}")

    # 5. Squish 1024 dimensions into 2D for plotting
    print("\nPlotting the Latent Map...")
    pca = PCA(n_components=2)
    
    real_2d = pca.fit_transform(real_cpu)
    fake_2d = pca.transform(fake_cpu)

    # 6. Draw the X-Ray
    plt.figure(figsize=(10, 8))
    
    plt.scatter(real_2d[:, 0], real_2d[:, 1], c='blue', label='Real Houses (Dataset)', alpha=0.6, edgecolors='w', s=50)
    plt.scatter(fake_2d[:, 0], fake_2d[:, 1], c='red', label='Fake Houses (Generated)', alpha=0.6, edgecolors='w', s=50)

    plt.title(f"3D Diffusion Brain X-Ray: Real vs. Generated ({NUM_SAMPLES} Samples)")
    plt.xlabel("Latent Dimension 1")
    plt.ylabel("Latent Dimension 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig("diffusion_brain_xray.png", dpi=300, bbox_inches='tight')
    print("✅ Done! Open 'diffusion_brain_xray.png' to see the results.")

if __name__ == "__main__":
    main()