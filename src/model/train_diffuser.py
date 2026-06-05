"""
train_diffuser.py — Latent Diffusion Training Loop (DiT-Lite Upgrade)
Teaches the Transformer Denoiser how to turn static noise into perfect architectural blueprints.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import sys
# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.extend([SCRIPT_DIR, MODEL_DIR, SRC_DIR])

from model.diffusion_model import MinecraftLatentDiT
import config
from diffusion_math import get_noise_schedule, extract


def _strip_compile_prefix(state_dict):
    """Remove _orig_mod. prefix added by torch.compile so weights load into either compiled or plain model."""
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Firing up DiT-Lite Latent Diffusion Training on {device}!")

    if not os.path.exists(config.DATA_PATH):
        print(f"Error: Could not find {config.DATA_PATH}. Run extract_latents.py first!")
        return

    print("Loading Extracted Memories...")
    dataset_dict = torch.load(config.DATA_PATH, weights_only=True)
    z_data = dataset_dict["z"]
    text_data = dataset_dict["text_emb"]

    raw_std = z_data.std().item()
    SCALING_FACTOR = 1.0 / raw_std
    print(f"RAW Latent Std: {raw_std:.4f}")
    print(f"NEW SCALING_FACTOR: {SCALING_FACTOR:.6f}")
    z_data = z_data * SCALING_FACTOR
    print(f"Scaled Dataset Min: {z_data.min().item():.4f}")
    print(f"Scaled Dataset Max: {z_data.max().item():.4f}")

    dataset = TensorDataset(z_data, text_data)
    dataloader = DataLoader(dataset, batch_size=config.DIFFUSION_BATCH_SIZE, shuffle=True)

    print("Building the DiT-Lite Denoiser...")
    model = MinecraftLatentDiT(
        latent_dim=config.LATENT_DIM,
        seq_len=getattr(config, 'SEQ_LEN', 32),
        text_dim=config.TEXT_DIM,
        time_dim=config.TIME_DIM,
        hidden_dim=config.HIDDEN_DIM,
        depth=getattr(config, 'DEPTH', 8),
        heads=getattr(config, 'HEADS', 8),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.DIFFUSION_LR, weight_decay=1e-2)
    scaler = torch.amp.GradScaler('cuda')

    # --- RESUME LOGIC ---
    # diffusion_best.pth   : clean state dict used by generate_diffusion.py (never change its format)
    # diffusion_resume.pth : full training state for resuming (epoch, optimizer, scaler, best_loss)
    RESUME_PATH = config.OUTPUT_WEIGHT.replace('.pth', '_resume.pth')
    start_epoch = 0
    best_loss = float('inf')

    if os.path.exists(RESUME_PATH):
        print(f"\nResume checkpoint found at {RESUME_PATH}")
        ckpt = torch.load(RESUME_PATH, map_location=device, weights_only=False)
        model.load_state_dict(_strip_compile_prefix(ckpt['model_state']))
        if ckpt.get('optimizer_state') is not None:
            optimizer.load_state_dict(ckpt['optimizer_state'])
        if ckpt.get('scaler_state') is not None:
            scaler.load_state_dict(ckpt['scaler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_loss = ckpt['best_loss']
        print(f"Resuming from epoch {start_epoch}, best loss so far: {best_loss:.6f}")
    else:
        print("\nNo resume checkpoint found — starting from scratch.")

    print("\nCompiling model graph... (first batch takes ~3-5 mins on fresh compile)")
    model = torch.compile(model)

    sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, _, _, _ = get_noise_schedule(config.TIMESTEPS, device)

    os.makedirs(os.path.dirname(config.OUTPUT_WEIGHT), exist_ok=True)

    print("\nCommencing DiT Diffusion Training Loop...")
    for epoch in range(start_epoch, config.DIFFUSION_EPOCHS):
        model.train()
        total_loss = 0

        batch_pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}", leave=True)

        for batch_idx, (batch_z, batch_text) in enumerate(batch_pbar):
            batch_z = batch_z.to(device)
            batch_text = batch_text.to(device)
            batch_size = batch_z.size(0)

            t = torch.randint(0, config.TIMESTEPS, (batch_size,), device=device).long()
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

            if batch_idx == 0 and epoch == start_epoch:
                print("\nFirst batch captured! Compilation complete.")

            batch_pbar.set_postfix({"loss": f"{current_loss:.6f}"})

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} Complete | Avg MSE: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            # Clean state dict for generate_diffusion.py (unchanged format)
            torch.save(model.state_dict(), config.OUTPUT_WEIGHT)
            # Full resume checkpoint
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scaler_state': scaler.state_dict(),
                'epoch': epoch,
                'best_loss': best_loss,
            }, RESUME_PATH)


if __name__ == "__main__":
    main()
