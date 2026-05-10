"""
extract_latents.py — The Brain Extraction
Converts massive 3D structures into lightweight mathematical blueprints.
"""

import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

import sys
# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.extend([SCRIPT_DIR, MODEL_DIR, SRC_DIR])

# Import your existing architecture!
from dataset.dataset import MinecraftSparseDataset, sparse_collate_fn
from model.vae_model import Minecraft3DVAE
import config
from utils.core_utils import load_reverse_mapping

def main():
    print("🚀 Initializing Brain Extraction Protocol...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    _, num_classes = load_reverse_mapping(config.JSON_MAPPING)

    print("1️⃣ Loading VAE Encoder (Epoch 100)...")
    model = Minecraft3DVAE(
        num_classes=num_classes,
        embed_dim=config.EMBED_DIM,
        latent_dim=config.VAE_LATENT_DIM,
        spatial_shape=config.SPATIAL_SHAPE
    ).to(device)

    checkpoint = torch.load(config.VAE_WEIGHTS, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval() # FREEZE THE BRAIN. No training allowed!

    print("2️⃣ Loading Text Encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)

    print("3️⃣ Loading 3D Dataset...")
    dataset = MinecraftSparseDataset(
        csv_file="clean_prompts2.csv",
        h5_dir="Data/processed_builds/filtered_h5_48",
        air_id=18, 
    )
    
    # We can use a larger batch size because the Decoder isn't running!
    dataloader = DataLoader(dataset, batch_size=32, collate_fn=sparse_collate_fn, num_workers=0)

    all_z = []
    all_texts = []

    print("\n🧠 Extracting Latent Blueprints...")
    
    with torch.no_grad(): # Disable gradients to save memory
        for coords, features, prompts in tqdm(dataloader, desc="Scanning Builds"):
            coords = coords.to(device)
            features = features.to(device)
            current_batch_size = len(prompts)
            
            # -- A. Extract the Blueprint (z) --
            # We only want 'mu' (the exact center coordinate of the house). 
            # We ignore 'logvar' because we don't want randomness during extraction.
            mu, _ = model.encode(coords, features, current_batch_size)
            all_z.append(mu.cpu()) # Move to CPU RAM so we don't blow up the GPU
            
            # -- B. Extract the Text Embeddings --
            # Clean up NaN/empty prompts just in case
            safe_prompts = [p if isinstance(p, str) else "" for p in prompts]
            text_embs = text_encoder.encode(safe_prompts, convert_to_tensor=True)
            all_texts.append(text_embs.cpu())

    print("\n💾 Stitching memories together...")
    
    # Glue all the batches together into two massive tensors
    final_z = torch.cat(all_z, dim=0)          # Shape: (1800, 64)
    final_texts = torch.cat(all_texts, dim=0)  # Shape: (1800, 384)

    print(f"  -> Total Blueprints Extracted: {final_z.shape[0]}")
    print(f"  -> Blueprint Shape: {final_z.shape}")
    print(f"  -> Text Shape: {final_texts.shape}")

    # Save the final dataset package
    torch.save({
        "z": final_z,
        "text_emb": final_texts
    }, config.DATA_PATH)

    print(f"\n🎉 Extraction Complete! Saved to '{config.DATA_PATH}'.")
    print("You are now ready to train the Latent Diffusion Model!")

if __name__ == "__main__":
    main()