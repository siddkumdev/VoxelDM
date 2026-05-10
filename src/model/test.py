"""
bypass_test.py — The Pipeline Slicer
Tests the VAE in complete isolation to find the true source of the garbage blocks.
"""
import os
import torch
import numpy as np
import sys
# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.extend([SCRIPT_DIR, MODEL_DIR, SRC_DIR])

from model.vae_model import Minecraft3DVAE
import config
from utils.core_utils import load_reverse_mapping, array_to_litematic

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("1. Loading Block Dictionary...")
    idx_to_block, num_classes = load_reverse_mapping(config.JSON_MAPPING)
    
    print("2. Loading VAE Decoder...")
    vae = Minecraft3DVAE(
        num_classes=num_classes,
        embed_dim=config.EMBED_DIM,
        latent_dim=config.VAE_LATENT_DIM,
        spatial_shape=config.SPATIAL_SHAPE
    ).to(device)
    vae.load_state_dict(torch.load(config.VAE_WEIGHTS, map_location=device, weights_only=True)["model_state"])
    vae.eval()

    print("3. Hijacking a REAL Blueprint from the Dataset...")
    dataset_dict = torch.load(config.DATA_PATH, weights_only=True)
    z_data = dataset_dict["z"]
    
    # Grab the very first real house latent (No scaling, no diffusion!)
    real_z = z_data[0].unsqueeze(0).to(device)

    print("4. Decoding into 3D Space (NO AUTOCAST)...")
    with torch.no_grad():
        # Notice we are NOT using bfloat16 autocast here. We want pure float32 precision.
        logits = vae.decode(real_z)
        
        # Simple argmax, no hacker cleanup
        dense_grid = logits.argmax(dim=1)
        dense_grid[dense_grid == 18] = 18
        final_blocks = dense_grid.cpu().numpy().astype(np.int32)[0]

    print("5. Saving to Schematic...")
    output_path = os.path.join(config.OUTPUT_FOLDER, "bypass_test.litematic")
    array_to_litematic(final_blocks, output_path, idx_to_block)
    print(f"✅ Done! Open {output_path} in Minecraft.")

if __name__ == "__main__":
    main()