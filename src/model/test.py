"""
bypass_test.py — The Pipeline Slicer
Tests the VAE in complete isolation to find the true source of the garbage blocks.
"""
import os
import json
import torch
import numpy as np
from litemapy import Schematic, Region, BlockState
from model.vae_model import Minecraft3DVAE

# ── Configuration ──────────────────────────────────────────
VAE_WEIGHTS = "weights/vae_best_recon.pth"
LATENT_DATASET = "latent_dataset.pt"
JSON_MAPPING = "Data/smart_tok2block.json"
# ───────────────────────────────────────────────────────────

def load_reverse_mapping(json_path):
    with open(json_path, 'r') as f: tok2block = json.load(f)
    return {int(k): str(v) for k, v in tok2block.items()}, len(tok2block)

def array_to_litematic(voxel_grid, output_path, idx_to_block):
    width, height, length = voxel_grid.shape
    reg = Region(0, 0, 0, width, height, length)
    schem = Schematic(name="Bypass_Test", author="Latent_AI", regions={"main": reg})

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

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("1. Loading Block Dictionary...")
    idx_to_block, num_classes = load_reverse_mapping(JSON_MAPPING)
    
    print("2. Loading VAE Decoder...")
    vae = Minecraft3DVAE(num_classes=num_classes, embed_dim=64, latent_dim=1024, spatial_shape=(48, 48, 48)).to(device)
    vae.load_state_dict(torch.load(VAE_WEIGHTS, map_location=device, weights_only=True)["model_state"])
    vae.eval()

    print("3. Hijacking a REAL Blueprint from the Dataset...")
    dataset_dict = torch.load(LATENT_DATASET, weights_only=True)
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
    output_path = "generated_schematics/bypass_test.litematic"
    array_to_litematic(final_blocks, output_path, idx_to_block)
    print("✅ Done! Open bypass_test.litematic in Minecraft.")

if __name__ == "__main__":
    main()