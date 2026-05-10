"""
generate_diffusion.py — 3D Latent Diffusion Generator
Text -> Static Noise -> 3D Denoiser -> Blueprint -> VAE -> 3D House!
"""

import os
import sys
# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))     
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) 
sys.path.extend([SCRIPT_DIR, MODEL_DIR, SRC_DIR])

import torch
import numpy as np
from sentence_transformers import SentenceTransformer

from model.vae_model import Minecraft3DVAE
from model.diffusion_model import LatentDenoiser
import config
from utils.core_utils import run_hacker_cleanup, load_reverse_mapping, array_to_litematic
from utils.diffusion_math import generate_latent

def main():
    print("Loading block dictionary...")
    idx_to_block, num_classes = load_reverse_mapping(config.JSON_MAPPING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading Text Encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)
    
    print("Loading VAE Decoder...")
    vae = Minecraft3DVAE(
        num_classes=num_classes,
        embed_dim=config.EMBED_DIM,
        latent_dim=config.VAE_LATENT_DIM,
        spatial_shape=config.SPATIAL_SHAPE
    ).to(device)
    vae.load_state_dict(torch.load(config.VAE_WEIGHTS, map_location=device, weights_only=True)["model_state"])
    vae.eval() 

    print("Loading Diffusion Denoiser...")
    # ✅ FIX: Updated architecture back to 1024 to match your trained 3D Conv model
    denoiser = LatentDenoiser(
        latent_dim=config.LATENT_DIM,
        text_dim=config.TEXT_DIM,
        time_dim=config.TIME_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_blocks=config.NUM_BLOCKS
    ).to(device)
    
    state_dict = torch.load(config.DIFFUSION_WEIGHTS, map_location=device, weights_only=True)
    clean_state_dict = {k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k: v for k, v in state_dict.items()}
    denoiser.load_state_dict(clean_state_dict)    
    denoiser.eval()

    # Optional: If the generation is too slow, uncomment the line below to compile it! 
    denoiser = torch.compile(denoiser)

    print("\n🧠 Commencing Latent Diffusion Generation...")
    uncond_text_emb = torch.zeros(1, config.TEXT_DIM, device=device)

    with torch.no_grad():
        for prompt in config.PROMPTS:
            print(f"\n📝 Prompt: '{prompt}'")
            
            text_emb = text_encoder.encode(prompt, convert_to_tensor=True).unsqueeze(0).to(device)
            
            # 1. Generate the blueprint (CFG 3.5 is the sweet spot for 3D)
            perfect_z = generate_latent(
                denoiser,
                text_emb,
                uncond_text_emb,
                device,
                guidance_scale=config.GUIDANCE_SCALE,
                rescale_phi=config.RESCALE_PHI,
                timesteps=config.TIMESTEPS
            )
            
            # ✅ THE 3D FORCE-FIT MANIFOLD
            # This completely bypasses the SCALING_FACTOR logic and forcefully 
            # teleports the generated vector into the VAE's safe operating zone.
            
            # Strip away the bloated variance/drift
            perfect_z = (perfect_z - perfect_z.mean()) / (perfect_z.std() + 1e-8)
            # Re-apply the quiet, exact acoustic signature the VAE expects
            perfect_z = (perfect_z * config.TARGET_STD) + config.TARGET_MEAN
            
            # ✅ THE FINAL FIX: The Precision Handoff!
            # We explicitly cast the latent back to pure float32 and REMOVE the autocast block.
            perfect_z = perfect_z.float()
            logits = vae.decode(perfect_z) 
            
            # 3. Apply Air Penalty and create the grid
            logits[:, 18, :, :, :] -= config.AIR_PENALTY
            dense_grid = logits.argmax(dim=1)
            dense_grid[dense_grid == 18] = 18
            final_blocks = dense_grid.cpu().numpy().astype(np.int32)[0]
            
            final_blocks = run_hacker_cleanup(final_blocks, idx_to_block)
            
            safe_prompt_name = "".join([c if c.isalnum() else "_" for c in prompt.split(",")[0]])
            filename = f"diffusion_{safe_prompt_name}.litematic"
            output_path = os.path.join(config.OUTPUT_FOLDER, filename)
            
            array_to_litematic(final_blocks, output_path, idx_to_block)
                
    print("\n🎉 All generations complete! Drop them into your schematics folder.")

if __name__ == "__main__":
    main()