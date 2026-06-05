"""
generate_diffusion.py — 3D Latent Diffusion Generator (DiT)
Text -> Static Noise -> Transformer Denoiser -> Blueprint -> VAE -> 3D House!
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.extend([SCRIPT_DIR, MODEL_DIR, SRC_DIR])

from model.vae_model import Minecraft3DVAE
from model.diffusion_model import MinecraftLatentDiT
import config
from core_utils import run_hacker_cleanup, load_reverse_mapping, array_to_litematic


@torch.no_grad()
def generate_perfect_latents(model, text_embs, device, timesteps=1000,
                              guidance_scale=5.5, rescale_phi=0.5):
    """DDPM reverse loop with Classifier-Free Guidance (cosine schedule)."""
    model.eval()
    batch_size = text_embs.shape[0]

    z = torch.randn(batch_size, config.LATENT_DIM, device=device)
    uncond_emb = torch.zeros(batch_size, config.TEXT_DIM, device=device)

    # Cosine noise schedule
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
                  desc="Dreaming Blueprint", leave=False):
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

        alpha_t          = alphas[t].unsqueeze(-1)
        alpha_cumprod_t  = alphas_cumprod[t].unsqueeze(-1)
        beta_t           = betas[t].unsqueeze(-1)
        noise = torch.randn_like(z) if i > 0 else torch.zeros_like(z)

        z = (1.0 / torch.sqrt(alpha_t)) * (
            z - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * predicted_noise
        ) + torch.sqrt(beta_t) * noise

    return z


def main():
    print("Loading block dictionary...")
    idx_to_block, num_classes = load_reverse_mapping(config.JSON_MAPPING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Calibrate VAE scalar from the latent dataset
    print("Calibrating VAE scalar from dataset...")
    dataset_dict = torch.load("latent_dataset.pt", weights_only=True, map_location=device)
    true_scalar = 1.0 / dataset_dict["z"].std().item()
    true_min    = dataset_dict["z"].min().item()
    true_max    = dataset_dict["z"].max().item()
    print(f" -> Scalar: {true_scalar:.4f}  (Min: {true_min:.2f} | Max: {true_max:.2f})")

    print("Loading Text Encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)

    print("Loading VAE Decoder...")
    vae = Minecraft3DVAE(
        num_classes=num_classes,
        embed_dim=config.EMBED_DIM,
        latent_dim=config.VAE_LATENT_DIM,
        spatial_shape=config.SPATIAL_SHAPE
    ).to(device)
    vae.load_state_dict(
        torch.load(config.VAE_WEIGHTS, map_location=device, weights_only=False)["model_state"]
    )
    vae.eval()

    print("Loading Diffusion Denoiser...")
    denoiser = MinecraftLatentDiT(
        latent_dim=config.LATENT_DIM,
        seq_len=config.SEQ_LEN,
        text_dim=config.TEXT_DIM,
        time_dim=config.TIME_DIM,
        hidden_dim=config.HIDDEN_DIM,
        depth=config.DEPTH,
        heads=config.HEADS,
    ).to(device)

    state_dict = torch.load(config.DIFFUSION_WEIGHTS, map_location=device, weights_only=True)
    clean_state_dict = {
        k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k: v
        for k, v in state_dict.items()
    }
    denoiser.load_state_dict(clean_state_dict)
    denoiser.eval()

    print("\nCommencing Latent Diffusion Generation...")

    with torch.no_grad():
        for prompt in config.PROMPTS:
            print(f"\nPrompt: '{prompt}'")

            # Text embedding (384D)
            text_emb = text_encoder.encode(
                prompt, convert_to_tensor=True
            ).unsqueeze(0).to(device)  # [1, 384]

            # Structural features: zeros = unconstrained geometry (CFG-compatible)
            struct_zeros = torch.zeros(1, config.STRUCT_DIM, device=device)  # [1, 16]

            # Full conditioning vector (400D)
            cond_emb = torch.cat([text_emb, struct_zeros], dim=1)  # [1, 400]

            # 1. Diffusion reverse loop
            perfect_z = generate_perfect_latents(
                denoiser, cond_emb, device,
                timesteps=config.TIMESTEPS,
                guidance_scale=config.GUIDANCE_SCALE,
                rescale_phi=config.RESCALE_PHI,
            )

            # 2. Un-scale from diffusion space back to VAE latent space
            perfect_z = perfect_z / true_scalar

            # 3. Decode to 3D voxels
            perfect_z = perfect_z.float()
            logits = vae.decode(perfect_z)
            logits[:, 18, :, :, :] -= config.AIR_PENALTY  # penalise air to force non-air blocks
            dense_grid = logits.argmax(dim=1)
            final_blocks = dense_grid.cpu().numpy().astype(np.int32)[0]

            # 4. Physics cleanup
            final_blocks = run_hacker_cleanup(final_blocks, idx_to_block)

            # 5. Export
            safe_name   = "".join([c if c.isalnum() else "_" for c in prompt.split(",")[0]])
            filename    = f"diffusion_{safe_name}.litematic"
            output_path = os.path.join(config.OUTPUT_FOLDER, filename)
            array_to_litematic(final_blocks, output_path, idx_to_block)

    print("\nAll generations complete! Drop them into your schematics folder.")


if __name__ == "__main__":
    main()
