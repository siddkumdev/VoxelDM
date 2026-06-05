"""
xray_diffusiom.py — The Diffusion X-Ray
Compares Real Latent Blueprints vs. Generated Blueprints to see if the DiT
actually learned the map, completely bypassing the VAE.
"""
import math
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

import config
from model.diffusion_model import MinecraftLatentDiT

# ── Configuration ──────────────────────────────────────────────────────────────
DIFFUSION_WEIGHTS = "weights/diffusion_best.pth"
LATENT_DATASET    = "latent_dataset.pt"
NUM_SAMPLES       = 200
# ───────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def generate_fake_latents(model, text_embs, device, timesteps=1000,
                           guidance_scale=None, rescale_phi=None):
    guidance_scale = guidance_scale if guidance_scale is not None else config.GUIDANCE_SCALE
    rescale_phi    = rescale_phi    if rescale_phi    is not None else config.RESCALE_PHI

    model.eval()
    batch_size = text_embs.shape[0]

    z = torch.randn(batch_size, config.LATENT_DIM, device=device)
    uncond_emb = torch.zeros(batch_size, config.TEXT_DIM, device=device)

    # Cosine schedule
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64, device=device)
    alphas_cumprod_cos = torch.cos(
        ((x / timesteps) + 0.008) / (1.0 + 0.008) * torch.pi * 0.5
    ) ** 2
    alphas_cumprod_cos = alphas_cumprod_cos / alphas_cumprod_cos[0]

    betas = 1 - (alphas_cumprod_cos[1:] / alphas_cumprod_cos[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999).float()
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    for i in tqdm(reversed(range(timesteps)), total=timesteps,
                  desc="Dreaming Blueprints", leave=False):
        t = torch.full((batch_size,), i, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            noise_cond   = model(z, t, text_embs)
            noise_uncond = model(z, t, uncond_emb)

        predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        if rescale_phi > 0.0:
            std_cond = noise_cond.std(dim=-1, keepdim=True)
            std_cfg  = predicted_noise.std(dim=-1, keepdim=True)
            rescaled_noise  = predicted_noise * (std_cond / (std_cfg + 1e-5))
            predicted_noise = rescale_phi * rescaled_noise + (1.0 - rescale_phi) * predicted_noise

        alpha_t         = alphas[t].unsqueeze(-1)
        alpha_cumprod_t = alphas_cumprod[t].unsqueeze(-1)
        beta_t          = betas[t].unsqueeze(-1)
        noise = torch.randn_like(z) if i > 0 else torch.zeros_like(z)

        z = (1.0 / torch.sqrt(alpha_t)) * (
            z - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * predicted_noise
        ) + torch.sqrt(beta_t) * noise

    return z


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Starting 3D DiT Brain X-Ray...")

    # 1. Load real blueprints
    print("Loading Real Blueprints from dataset...")
    dataset_dict = torch.load(LATENT_DATASET, weights_only=True)
    z_data    = dataset_dict["z"]
    text_data = dataset_dict["text_emb"]

    raw_std = z_data.std().item()
    SCALING_FACTOR = 1.0 / raw_std
    print(f"RAW Latent Std: {raw_std:.4f}  |  SCALING_FACTOR: {SCALING_FACTOR:.6f}")

    real_z  = (z_data[:NUM_SAMPLES]    * SCALING_FACTOR).to(device)
    prompts = text_data[:NUM_SAMPLES].to(device)

    # 2. Load the DiT denoiser
    print("Loading Denoiser Weights...")
    denoiser = MinecraftLatentDiT(
        latent_dim=config.LATENT_DIM,
        seq_len=config.SEQ_LEN,
        text_dim=config.TEXT_DIM,
        time_dim=config.TIME_DIM,
        hidden_dim=config.HIDDEN_DIM,
        depth=config.DEPTH,
        heads=config.HEADS,
    ).to(device)

    state_dict = torch.load(DIFFUSION_WEIGHTS, map_location=device, weights_only=True)
    clean_state_dict = {
        k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k: v
        for k, v in state_dict.items()
    }
    denoiser.load_state_dict(clean_state_dict)

    # 3. Generate fake blueprints using the same conditioning
    print(f"Dreaming up {NUM_SAMPLES} Fake Blueprints...")
    print("Compiling inference graph (will hang for ~1 min)...")
    denoiser = torch.compile(denoiser)

    CHUNK_SIZE  = 8
    all_fake_z  = []

    for i in range(0, NUM_SAMPLES, CHUNK_SIZE):
        current_batch_size = min(CHUNK_SIZE, NUM_SAMPLES - i)
        print(f"\n--- Batch {(i // CHUNK_SIZE) + 1} / {math.ceil(NUM_SAMPLES / CHUNK_SIZE)} ---")
        chunk_prompts = prompts[i: i + current_batch_size]
        chunk_fake_z  = generate_fake_latents(denoiser, chunk_prompts, device, timesteps=1000)
        all_fake_z.append(chunk_fake_z)

    fake_z_normalized = torch.cat(all_fake_z, dim=0)

    # 4. Statistics
    real_cpu = real_z.cpu().numpy()
    fake_cpu = fake_z_normalized.cpu().numpy()

    print("\nMathematical Comparison:")
    print(f"  Real Z -> Mean: {real_cpu.mean():.4f}, Std: {real_cpu.std():.4f}")
    print(f"  Fake Z -> Mean: {fake_cpu.mean():.4f}, Std: {fake_cpu.std():.4f}")

    # 5. PCA plot
    print("\nPlotting the Latent Map...")
    pca     = PCA(n_components=2)
    real_2d = pca.fit_transform(real_cpu)
    fake_2d = pca.transform(fake_cpu)

    plt.figure(figsize=(10, 8))
    plt.scatter(real_2d[:, 0], real_2d[:, 1], c='blue',
                label='Real Houses (Dataset)', alpha=0.6, edgecolors='w', s=50)
    plt.scatter(fake_2d[:, 0], fake_2d[:, 1], c='red',
                label='Fake Houses (Generated)', alpha=0.6, edgecolors='w', s=50)
    plt.title(f"3D DiT Brain X-Ray: Real vs. Generated ({NUM_SAMPLES} Samples)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig("diffusion_brain_xray.png", dpi=300, bbox_inches='tight')
    print("Done! Open 'diffusion_brain_xray.png' to see the results.")


if __name__ == "__main__":
    main()
