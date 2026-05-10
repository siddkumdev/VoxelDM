import math
import torch
from tqdm import tqdm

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

    # We also return betas, alphas, and alphas_cumprod for inference use
    return (
        sqrt_alphas_cumprod,
        sqrt_one_minus_alphas_cumprod,
        betas.to(device).float(),
        alphas.to(device).float(),
        alphas_cumprod.to(device).float()
    )

def extract(a, t, x_shape):
    """Helper function to pick the right amount of noise for the current timestep."""
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

@torch.no_grad()
def generate_latent(model, text_emb, uncond_text_emb, device, timesteps=1000, guidance_scale=3.5, rescale_phi=0.8):
    """The 3D DDPM Reverse Sampling Loop with Voxel-Safe CFG, COSINE math, and Autocast!"""

    # We use the same cosine math, but extract betas, alphas, and alphas_cumprod
    _, _, betas, alphas, alphas_cumprod = get_noise_schedule(timesteps, device)

    z = torch.randn(1, 1024, device=device)

    for i in tqdm(reversed(range(timesteps)), total=timesteps, desc="Carving Blueprint"):
        t = torch.tensor([i], device=device).long()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            noise_cond = model(z, t, text_emb)
            noise_uncond = model(z, t, uncond_text_emb)

        predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        if rescale_phi > 0:
            std_cond = noise_cond.std(dim=-1, keepdim=True)
            std_cfg = predicted_noise.std(dim=-1, keepdim=True)
            rescaled_noise = predicted_noise * (std_cond / (std_cfg + 1e-5))
            predicted_noise = rescale_phi * rescaled_noise + (1.0 - rescale_phi) * predicted_noise

        alpha_t = alphas[t].unsqueeze(-1)
        alpha_cumprod_t = alphas_cumprod[t].unsqueeze(-1)
        beta_t = betas[t].unsqueeze(-1)

        noise = torch.randn_like(z) if i > 0 else torch.zeros_like(z)

        z = (1.0 / torch.sqrt(alpha_t)) * (
            z - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * predicted_noise
        ) + torch.sqrt(beta_t) * noise

        # Guardrail matching dataset bounds
    return z
