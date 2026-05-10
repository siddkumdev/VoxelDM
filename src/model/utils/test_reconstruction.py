import os
import torch
import numpy as np
from torch.amp import autocast
import sys
# --- PATH FIX ---
# This forces Python to look in the parent directories so it can find your modules
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))     # Points to \src\model
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) # Points to \src
sys.path.extend([MODEL_DIR, SRC_DIR])
# ----------------
from dataset.dataset import MinecraftSparseDataset, sparse_collate_fn
from model.vae_model import Minecraft3DVAE
from generate_diffusion import array_to_litematic, load_reverse_mapping

# --- Config ---
WEIGHT_PATH = "weights/vae_best_recon.pth" # USING EPOCH 243 (The Goldilocks VAE)
JSON_MAPPING = "Data/smart_tok2block.json"
OUTPUT_FOLDER = "generated_schematics"

# 👇 THE NEW TARGET SELECTOR 👇
# Type the exact filename you want to test here. 
# If you leave it as None, it will just pick the first house in the dataset.
TARGET_H5_FILE = "(Free) Medieval Farmhouse.h5" 

# A slight nudge to help the AI fill in blocks if it gets lazy (0.0 to 2.0 is safe)
AIR_PENALTY = 0

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading block dictionary...")
    idx_to_block, num_classes = load_reverse_mapping(JSON_MAPPING)
    
    print("Loading Sparse Dataset...")
    dataset = MinecraftSparseDataset(
        csv_file="clean_prompts2.csv", 
        h5_dir="Data/processed_builds/filtered_h5_48", 
        air_id=18, 
    )

    # --- THE SEARCH ENGINE ---
    target_idx = 0
    actual_filename = "Unknown"
    
    if TARGET_H5_FILE:
        found = False
        print(f"🔍 Searching dataset for '{TARGET_H5_FILE}'...")
        for i, (fname, prompt) in enumerate(dataset.valid_data):
            if fname == TARGET_H5_FILE:
                target_idx = i
                actual_filename = fname
                found = True
                print(f"✅ Found it at Index {i}! (Prompt: '{prompt}')")
                break
                
        if not found:
            print(f"❌ ERROR: Could not find '{TARGET_H5_FILE}' in the dataset!")
            print("Defaulting to the first house in the list instead.")
            actual_filename = dataset.valid_data[0][0]
    else:
        actual_filename = dataset.valid_data[0][0]

    print("\nBuilding Sparse VAE (Text-Blind)...")
    model = Minecraft3DVAE(
        num_classes=num_classes, embed_dim=64, latent_dim=1024, spatial_shape=(48, 48, 48)
    ).to(device)

    checkpoint = torch.load(WEIGHT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"✅ Loaded VAE weights from Epoch {checkpoint['epoch']}")

    print("\n🕵️ Commencing Pure Reconstruction Test...")
    
    with torch.no_grad():
        # Manually grab the single house from the dataset
        raw_data = dataset[target_idx]
        
        # Use your custom collate function to correctly format it into a "batch of 1"
        batched_coords, batched_features, _ = sparse_collate_fn([raw_data])
        
        coords = batched_coords
        features = batched_features
        
        if features.shape[0] <= 1: 
            print("⚠️ This schematic is empty or broken. Try another one.")
            return
        
        print(f"🏠 Extracting: {actual_filename}")
        print(f"🧱 Real Block Count: {features.shape[0]}")
        
        # Format names dynamically so they don't overwrite each other
        clean_base_name = actual_filename.replace('.h5', '')
        
        # --- 1. SAVE THE ORIGINAL HOUSE ---
        print("  -> Saving Original House for comparison...")
        original_grid = torch.full((48, 48, 48), 18, dtype=torch.long)
        original_grid[coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()] = features
        original_blocks = original_grid.cpu().numpy().astype(np.int32)
        
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)
        orig_filename = f"Orig_{clean_base_name}.litematic"
        array_to_litematic(original_blocks, os.path.join(OUTPUT_FOLDER, orig_filename), idx_to_block)
        
        # --- 2. PREP DATA FOR VAE ---
        coords = coords.to(device)
        features = features.to(device)
        
        # --- 3. ENCODE (Compressing into Latent Space) ---
        print("  -> Compressing into Latent Space...")
        mu, logvar = model.encode(coords, features, 1)
        z = mu 
        
        # --- 4. DECODE (Decompressing without Text) ---
        with autocast("cuda", dtype=torch.bfloat16):
            print("  -> Decompressing back into 3D Voxels...")
            logits = model.decode(z)

        # Air Penalty Fix
        logits[:, 18, :, :, :] -= AIR_PENALTY

        # Extract highest probability blocks
        dense_grid = logits.argmax(dim=1)
        dense_grid[dense_grid == 18] = 18 # Safety net
        predicted_blocks = dense_grid.cpu().numpy().astype(np.int32)[0]            
        
        # --- 5. SAVE THE RECONSTRUCTION ---
        recon_filename = f"Recon_{clean_base_name}.litematic"
        array_to_litematic(predicted_blocks, os.path.join(OUTPUT_FOLDER, recon_filename), idx_to_block)
        
        print(f"\n🎉 Done! Check the '{OUTPUT_FOLDER}' folder.")
        print(f"Compare '{orig_filename}' vs '{recon_filename}' in-game!")

if __name__ == "__main__":
    main()