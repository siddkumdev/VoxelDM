"""
extract_latents.py — The Brain Extraction
Converts massive 3D structures into lightweight mathematical blueprints.

Each sample produces a (1024-dim VAE latent, 400-dim conditioning vector) pair.
The 400-dim conditioning vector = 384-dim MiniLM text embedding ∥ 16-dim structural
feature vector (4 geometric + 12 material-category fractions).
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

from dataset.dataset import MinecraftSparseDataset, sparse_collate_fn
from model.vae_model import Minecraft3DVAE
import config
from core_utils import load_reverse_mapping

# ---------------------------------------------------------------------------
# Structural feature extraction
# ---------------------------------------------------------------------------

# Maps a human-readable category to a list of keyword substrings that appear
# in Minecraft block names (e.g. "minecraft:oak_log" matches "oak" and "log").
MATERIAL_CATEGORIES = [
    ("wood",     ["oak", "spruce", "birch", "jungle", "acacia", "dark_oak",
                  "cherry", "mangrove", "bamboo", "log", "plank", "fence",
                  "slab_wood", "stripped"]),
    ("stone",    ["cobblestone", "stone_brick", "deepslate", "granite",
                  "diorite", "andesite", "smooth_stone", "chiseled", "tuff",
                  "calcite", "dripstone"]),
    ("glass",    ["glass"]),
    ("brick",    ["brick", "mud_brick", "nether_brick"]),
    ("concrete", ["concrete", "terracotta", "hardened_clay"]),
    ("metal",    ["iron", "gold", "copper", "netherite", "anvil", "chain"]),
    ("organic",  ["dirt", "grass", "mud", "moss", "rooted", "hay",
                  "leaf", "leaves", "vine", "mycelium", "podzol"]),
    ("sand",     ["sand", "sandstone", "gravel", "clay", "soul_sand",
                  "soul_soil"]),
    ("nether",   ["netherrack", "basalt", "blackstone", "crimson",
                  "warped", "magma", "glowstone", "shroomlight"]),
    ("redstone", ["redstone", "comparator", "repeater", "piston",
                  "observer", "hopper", "dropper", "dispenser"]),
    ("water",    ["water", "ice", "snow", "packed_ice", "blue_ice"]),
    ("other",    []),  # catch-all; fraction = 1 - sum(all others)
]
NUM_CATEGORIES = len(MATERIAL_CATEGORIES)  # 12


def compute_structural_features(
    coords: torch.Tensor,
    features: torch.Tensor,
    idx_to_block: dict,
) -> torch.Tensor:
    """
    Returns a 16-dim float32 tensor:
      [0] x_span  — bounding-box width  / 48
      [1] y_span  — bounding-box height / 48
      [2] z_span  — bounding-box depth  / 48
      [3] density — non-air blocks / 48³
      [4..15]     — fraction of non-air blocks in each of the 12 material categories

    coords  : [N, 4] int32  (batch_id, x, y, z) — the batched-coords format from
              sparse_collate_fn; only one sample at a time is passed here.
    features: [N] int64     — block IDs
    """
    if len(coords) == 0:
        return torch.zeros(16, dtype=torch.float32)

    # Geometric features (axes 1-3 are x/y/z in batched coords)
    xyz = coords[:, 1:].float()
    x_span  = (xyz[:, 0].max() - xyz[:, 0].min()).item() / 48.0
    y_span  = (xyz[:, 1].max() - xyz[:, 1].min()).item() / 48.0
    z_span  = (xyz[:, 2].max() - xyz[:, 2].min()).item() / 48.0
    density = len(coords) / (48 ** 3)
    geo = torch.tensor([x_span, y_span, z_span, density], dtype=torch.float32)

    # Material category fractions
    n = len(features)
    block_names = [idx_to_block.get(int(fid), "") for fid in features.tolist()]

    fracs = torch.zeros(NUM_CATEGORIES, dtype=torch.float32)
    assigned = 0
    for i, (_, keywords) in enumerate(MATERIAL_CATEGORIES[:-1]):  # skip "other"
        count = sum(1 for name in block_names if any(k in name for k in keywords))
        fracs[i] = count / max(n, 1)
        assigned += count
    fracs[-1] = (n - assigned) / max(n, 1)  # "other" gets the remainder

    return torch.cat([geo, fracs])  # [16]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Initializing Brain Extraction Protocol...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_to_block, num_classes = load_reverse_mapping(config.JSON_MAPPING)

    print("1. Loading VAE Encoder (best_vae.pth, epoch 746)...")
    model = Minecraft3DVAE(
        num_classes=num_classes,
        embed_dim=config.EMBED_DIM,
        latent_dim=config.VAE_LATENT_DIM,
        spatial_shape=config.SPATIAL_SHAPE
    ).to(device)

    checkpoint = torch.load(config.VAE_WEIGHTS, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("2. Loading Text Encoder (MiniLM)...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)

    print("3. Loading Dataset (clean_prompts3.csv)...")
    dataset = MinecraftSparseDataset(
        csv_file="clean_prompts3.csv",
        h5_dir="Data/processed_builds/filtered_h5_48",
        air_id=18,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=32,
        collate_fn=sparse_collate_fn,
        num_workers=0,
        shuffle=False,
    )

    all_z    = []
    all_cond = []  # combined text (384) + structural (16) = 400-dim

    print("\nExtracting Latent Blueprints...")

    with torch.no_grad():
        for coords, features, prompts in tqdm(dataloader, desc="Scanning Builds"):
            coords_gpu   = coords.to(device)
            features_gpu = features.to(device)
            current_batch_size = len(prompts)

            # A. VAE latent: encode all samples in the batch at once
            mu, _ = model.encode(coords_gpu, features_gpu, current_batch_size)
            all_z.append(mu.cpu())

            # B. MiniLM text embeddings: encode the whole batch in one call
            safe_prompts = [p if isinstance(p, str) else "" for p in prompts]
            text_embs = text_encoder.encode(
                safe_prompts, convert_to_tensor=True
            ).cpu()  # [B, 384]

            # C. Structural features: one vector per sample extracted from batched coords
            # coords[:,0] is the batch index; coords[:,1:] are x/y/z
            struct_batch = []
            for i in range(current_batch_size):
                mask = (coords[:, 0] == i)
                struct = compute_structural_features(
                    coords[mask], features[mask], idx_to_block
                )
                struct_batch.append(struct)
            struct_tensor = torch.stack(struct_batch, dim=0)  # [B, 16]

            # D. Concatenate text + structural → [B, 400]
            combined = torch.cat([text_embs, struct_tensor], dim=1)
            all_cond.append(combined)

    print("\nStitching memories together...")
    final_z    = torch.cat(all_z,    dim=0)  # [N, 1024]
    final_cond = torch.cat(all_cond, dim=0)  # [N, 400]

    print(f"  Total blueprints : {final_z.shape[0]}")
    print(f"  Latent shape     : {final_z.shape}")
    print(f"  Conditioning shape: {final_cond.shape}  (384 MiniLM + 16 structural)")

    torch.save({"z": final_z, "text_emb": final_cond}, config.DATA_PATH)

    print(f"\nExtraction complete! Saved to '{config.DATA_PATH}'.")
    print("You are now ready to train the Latent Diffusion Model.")


if __name__ == "__main__":
    main()
