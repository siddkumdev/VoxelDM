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
sys.path.extend([MODEL_DIR, SRC_DIR])

import json
import torch
import numpy as np
import torch.nn.functional as F
from torch.amp import autocast
from sentence_transformers import SentenceTransformer
from litemapy import Schematic, Region, BlockState
import math
from scipy.ndimage import convolve
from tqdm import tqdm 

from model.vae_model import Minecraft3DVAE
from model.diffusion_model import LatentDenoiser

# ── Configuration ──────────────────────────────────────────────────────────────
VAE_WEIGHTS = "weights/vae_best_recon.pth" 
DIFFUSION_WEIGHTS = "weights/diffusion_best.pth" 
JSON_MAPPING = "Data/smart_tok2block.json"
OUTPUT_FOLDER = "generated_schematics"
PROMPTS = ["A tall ruined building built with oak, and stone",]
AIR_PENALTY = 0.0
# ───────────────────────────────────────────────────────────────────────────────

def run_hacker_cleanup(grid, idx_to_block):
    """Sweeps the 3D grid and applies hardcoded Minecraft physics rules."""
    print("\n🧹 Deploying 10-Rule Hacker Cleanup...")
    block_to_idx = {v.split('[')[0].replace('minecraft:', ''): k for k, v in idx_to_block.items()}
    AIR = 18
    DIRT = block_to_idx.get('dirt', AIR)
    GRASS_BLOCK = block_to_idx.get('grass_block', AIR)
    STONE = block_to_idx.get('stone', AIR)
    WATER = block_to_idx.get('water', AIR)
    
    GRAVITY_BLOCKS = [block_to_idx.get(b, -1) for b in ['sand', 'gravel', 'anvil']]
    PLANT_BLOCKS = [block_to_idx.get(b, -1) for b in ['tall_grass', 'poppy', 'dandelion', 'oak_sapling', 'wheat', 'carrots']]
    LEAF_BLOCKS = [k for name, k in block_to_idx.items() if 'leaves' in name]
    WOOD_BLOCKS = [k for name, k in block_to_idx.items() if 'log' in name or 'wood' in name]
    GLASS_BLOCKS = [k for name, k in block_to_idx.items() if 'glass' in name]

    padded = np.pad(grid, pad_width=1, mode='constant', constant_values=AIR)
    new_grid = padded.copy()
    
    kernel_6 = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                         [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                         [[0, 0, 0], [0, 1, 0], [0, 0, 0]]])

    is_solid = (padded != AIR)
    is_air = (padded == AIR)
    solid_neighbors = convolve(is_solid.astype(int), kernel_6, mode='constant', cval=0)
    
    new_grid[is_solid & (solid_neighbors == 0)] = AIR
    new_grid[is_air & (solid_neighbors == 6)] = STONE
    new_grid[is_solid & (solid_neighbors == 1)] = AIR

    for x in range(1, padded.shape[0] - 1):
        for y in range(1, padded.shape[1] - 1):
            for z in range(1, padded.shape[2] - 1):
                block = new_grid[x, y, z]
                block_below = new_grid[x, y-1, z]
                block_above = new_grid[x, y+1, z]
                
                if block == AIR: continue
                
                if block in GRAVITY_BLOCKS and block_below == AIR:
                    new_grid[x, y, z] = AIR
                elif block == WATER:
                    if AIR in [new_grid[x+1,y,z], new_grid[x-1,y,z], new_grid[x,y,z+1], new_grid[x,y,z-1]]:
                        new_grid[x, y, z] = AIR
                elif block in PLANT_BLOCKS and block_below == AIR:
                    new_grid[x, y, z] = AIR
                elif block == GRASS_BLOCK and block_above != AIR and block_above not in PLANT_BLOCKS:
                    new_grid[x, y, z] = DIRT
                elif block == DIRT and block_above == AIR:
                    new_grid[x, y, z] = GRASS_BLOCK
                elif block in LEAF_BLOCKS:
                    neighborhood = new_grid[x-1:x+2, y-1:y+2, z-1:z+2]
                    if not any(w in neighborhood for w in WOOD_BLOCKS):
                        new_grid[x, y, z] = AIR
                elif block in GLASS_BLOCKS and solid_neighbors[x, y, z] == 6:
                    new_grid[x, y, z] = STONE

    final_cleaned_grid = new_grid[1:-1, 1:-1, 1:-1]
    print(f"  ✅ Cleanup Complete! Altered/Deleted {np.sum(grid != final_cleaned_grid)} noisy blocks.")
    return final_cleaned_grid

def load_reverse_mapping(json_path):
    with open(json_path, 'r') as f: tok2block = json.load(f)
    return {int(k): str(v) for k, v in tok2block.items()}, len(tok2block)

def array_to_litematic(voxel_grid, output_path, idx_to_block):
    width, height, length = voxel_grid.shape
    reg = Region(0, 0, 0, width, height, length)
    schem = Schematic(name="Diffused_Build", author="Latent_AI", regions={"main": reg})

    for x in range(width):
        for y in range(height):
            for z in range(length):
                block_id = int(voxel_grid[x, y, z])
                if block_id == 18: continue
                
                raw_block_string = idx_to_block.get(block_id, "minecraft:air")
                base_id = raw_block_string
                properties = {}
                
                if "[" in raw_block_string and raw_block_string.endswith("]"):
                    base_id, prop_str = raw_block_string[:-1].split("[", 1)
                    for pair in prop_str.split(","):
                        if "=" in pair:
                            key, val = pair.split("=", 1)
                            properties[key] = val
                            
                if ":" not in base_id: base_id = f"minecraft:{base_id}"
                reg.setblock(x, y, z, BlockState(base_id, **properties))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    schem.save(output_path)
    print(f"  ✅ Saved: {output_path}")

@torch.no_grad()
def generate_latent(model, text_emb, uncond_text_emb, device, timesteps=1000, guidance_scale=3.5, rescale_phi=0.8):
    """The 3D DDPM Reverse Sampling Loop with Voxel-Safe CFG, COSINE math, and Autocast!"""
    
    # --- THE COSINE FIX ---
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64, device=device)
    alphas_cumprod_cos = torch.cos(((x / timesteps) + 0.008) / (1.0 + 0.008) * torch.pi * 0.5) ** 2
    alphas_cumprod_cos = alphas_cumprod_cos / alphas_cumprod_cos[0]
    
    betas = 1 - (alphas_cumprod_cos[1:] / alphas_cumprod_cos[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999).float()
    
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    # ----------------------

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

def main():
    print("Loading block dictionary...")
    idx_to_block, num_classes = load_reverse_mapping(JSON_MAPPING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading Text Encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)
    
    print("Loading VAE Decoder...")
    vae = Minecraft3DVAE(num_classes=num_classes, embed_dim=64, latent_dim=1024, spatial_shape=(48, 48, 48)).to(device)
    vae.load_state_dict(torch.load(VAE_WEIGHTS, map_location=device, weights_only=True)["model_state"])
    vae.eval() 

    print("Loading Diffusion Denoiser...")
    # ✅ FIX: Updated architecture back to 1024 to match your trained 3D Conv model
    denoiser = LatentDenoiser(latent_dim=1024, text_dim=384, time_dim=256, hidden_dim=1024, num_blocks=6).to(device) 
    
    state_dict = torch.load(DIFFUSION_WEIGHTS, map_location=device, weights_only=True)
    clean_state_dict = {k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k: v for k, v in state_dict.items()}
    denoiser.load_state_dict(clean_state_dict)    
    denoiser.eval()

    # Optional: If the generation is too slow, uncomment the line below to compile it! 
    denoiser = torch.compile(denoiser)

    print("\n🧠 Commencing Latent Diffusion Generation...")
    uncond_text_emb = torch.zeros(1, 384, device=device)

    with torch.no_grad():
        for prompt in PROMPTS:
            print(f"\n📝 Prompt: '{prompt}'")
            
            text_emb = text_encoder.encode(prompt, convert_to_tensor=True).unsqueeze(0).to(device)
            
            # 1. Generate the blueprint (CFG 3.5 is the sweet spot for 3D)
            perfect_z = generate_latent(denoiser, text_emb, uncond_text_emb, device, guidance_scale=5.5, rescale_phi=0.5, timesteps=1000)
            
            # ✅ THE 3D FORCE-FIT MANIFOLD
            # This completely bypasses the SCALING_FACTOR logic and forcefully 
            # teleports the generated vector into the VAE's safe operating zone.
            TARGET_STD = 0.8355
            TARGET_MEAN = -0.0009
            
            # Strip away the bloated variance/drift
            perfect_z = (perfect_z - perfect_z.mean()) / (perfect_z.std() + 1e-8)
            # Re-apply the quiet, exact acoustic signature the VAE expects
            perfect_z = (perfect_z * TARGET_STD) + TARGET_MEAN
            
            # ✅ THE FINAL FIX: The Precision Handoff!
            # We explicitly cast the latent back to pure float32 and REMOVE the autocast block.
            perfect_z = perfect_z.float()
            logits = vae.decode(perfect_z) 
            
            # 3. Apply Air Penalty and create the grid
            logits[:, 18, :, :, :] -= AIR_PENALTY
            dense_grid = logits.argmax(dim=1)
            dense_grid[dense_grid == 18] = 18
            final_blocks = dense_grid.cpu().numpy().astype(np.int32)[0]
            
            final_blocks = run_hacker_cleanup(final_blocks, idx_to_block)
            
            safe_prompt_name = "".join([c if c.isalnum() else "_" for c in prompt.split(",")[0]])
            filename = f"diffusion_{safe_prompt_name}.litematic"
            output_path = os.path.join(OUTPUT_FOLDER, filename)
            
            array_to_litematic(final_blocks, output_path, idx_to_block)
                
    print("\n🎉 All generations complete! Drop them into your schematics folder.")

if __name__ == "__main__":
    main()