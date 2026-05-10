import os
import re
import glob
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, Subset

# --- IMPORT YOUR CUSTOM FILES ---
from dataset import MinecraftSparseDataset, sparse_collate_fn
from model import Minecraft3DVAE

# ── Configuration ──────────────────────────────────────────────────────────────
WEIGHTS_DIR = "weights"
JSON_MAPPING = "Data/smart_tok2block.json"
LATENT_DIM = 1024 # Match train.py default
MAX_SAMPLES = 1000
BATCH_SIZE = 8

DEBUG_MODE = False
# ───────────────────────────────────────────────────────────────────────────────

def load_reverse_mapping(json_path):
    import json
    with open(json_path, 'r') as f:
        tok2block = json.load(f)
    return len(tok2block)

def main():
    NUM_CLASSES = load_reverse_mapping(JSON_MAPPING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Find all Milestone Checkpoints
    checkpoints = glob.glob(os.path.join(WEIGHTS_DIR, "vae_milestone_epoch_*.pth"))
    # Sort them numerically
    checkpoints = sorted(checkpoints, key=lambda x: int(re.search(r'epoch_(\d+)', x).group(1)))
    
    if not checkpoints:
        print("❌ No milestone checkpoints found in the 'weights' folder!")
        return
        
    print(f"🔍 Found {len(checkpoints)} milestones to analyze.")

    print("Loading Text Encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)

    print("Loading Real Dataset...")
    dataset = MinecraftSparseDataset(
        csv_file="minecraft_filename_labels_final.csv",
        h5_dir="Data/processed_builds/processed_builds_final",
        air_id=18, 
    )

    if DEBUG_MODE:
        subset_size = min(200, len(dataset)) 
        dataset = Subset(dataset, range(subset_size))
        print(f"🛠️ DEBUG MODE ON: Shrinking dataset to {len(dataset)} items.")

    # CRITICAL: shuffle=False! 
    # We want to track the EXACT same houses across all epochs to compare apples to apples.
    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, collate_fn=sparse_collate_fn 
    )

    # Prepare the Grid Plot
    cols = 5
    rows = math.ceil(len(checkpoints) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if len(checkpoints) == 1:
        axes = np.array([axes]) # Handle single item edge case
    axes = axes.flatten()

    # Prepare the Text Report
    report_file = open("latent_analysis_report.txt", "w", encoding="utf-8")
    report_file.write("=== VAE LATENT EVOLUTION REPORT ===\n\n")

    # Loop through every checkpoint
    for idx, ckpt_path in enumerate(checkpoints):
        epoch_match = re.search(r'epoch_(\d+)', ckpt_path)
        epoch_num = epoch_match.group(1) if epoch_match else "?"
        
        print(f"\n========================================")
        print(f"🚀 Processing Epoch {epoch_num}...")

        # Load VAE Model
        vae = Minecraft3DVAE(num_classes=NUM_CLASSES, embed_dim=64, latent_dim=LATENT_DIM, spatial_shape=(48, 48, 48)).to(device)
        vae.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"])
        vae.eval()

        latents = []
        labels = []
        samples_processed = 0
        
        with torch.no_grad():
            for batch_idx, (coords, features, prompts) in enumerate(dataloader):
                if samples_processed >= MAX_SAMPLES:
                    break
                    
                coords, features = coords.to(device), features.to(device)
                current_batch_size = len(prompts)
                
                # Encode text
                text_emb = text_encoder.encode(prompts, convert_to_tensor=True).to(device)
                
                # Get Latent Centers (mu)
                mu, _ = vae.encode(coords, features, current_batch_size)
                mu_cpu = mu.cpu().numpy()
                
                for i in range(current_batch_size):
                    latents.append(mu_cpu[i])
                    raw_prompt = str(prompts[i])
                    if raw_prompt.lower() == 'nan' or raw_prompt.strip() == '':
                        primary_label = "unlabeled"
                    else:
                        primary_label = raw_prompt.split(",")[0].strip()
                    labels.append(primary_label)
                
                samples_processed += current_batch_size
                if samples_processed % 200 == 0:
                    print(f"  Extracted {samples_processed}/{MAX_SAMPLES}...")

        # PCA
        latents_matrix = np.array(latents)
        pca = PCA(n_components=2)
        latents_2d = pca.fit_transform(latents_matrix)
        
        var_explained = sum(pca.explained_variance_ratio_) * 100
        x_min, x_max = latents_2d[:, 0].min(), latents_2d[:, 0].max()
        y_min, y_max = latents_2d[:, 1].min(), latents_2d[:, 1].max()
        
        # Write to Report
        report_file.write(f"Epoch {epoch_num}:\n")
        report_file.write(f"  - Variance Explained: {var_explained:.2f}%\n")
        report_file.write(f"  - X-Axis Spread: {x_min:.2f} to {x_max:.2f}\n")
        report_file.write(f"  - Y-Axis Spread: {y_min:.2f} to {y_max:.2f}\n")
        report_file.write(f"  - Mean/Center: ({np.mean(latents_2d[:, 0]):.4f}, {np.mean(latents_2d[:, 1]):.4f})\n\n")

        # Plot on Grid
        ax = axes[idx]
        unique_labels = list(set(labels))
        
        try:
            cmap = plt.colormaps.get_cmap('tab20')
        except AttributeError:
            cmap = plt.cm.get_cmap('tab20', len(unique_labels)) 
        
        for i, label in enumerate(unique_labels):
            indices = [j for j, x in enumerate(labels) if x == label]
            ax.scatter(
                latents_2d[indices, 0], latents_2d[indices, 1], 
                label=label, color=cmap(i % 20), alpha=0.6, edgecolors='none', s=15
            )

        ax.set_title(f"Epoch {epoch_num}", fontsize=14, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.3)
        # Fix the axes limits to slightly wider than max bounds so we can visually compare shrinkage
        ax.set_xlim(x_min * 1.2, x_max * 1.2)
        ax.set_ylim(y_min * 1.2, y_max * 1.2)

        # Clear VAE from VRAM to prevent Out of Memory errors during loop
        del vae
        torch.cuda.empty_cache()

    # Clean up unused empty subplots if milestones < a multiple of 5
    for i in range(len(checkpoints), len(axes)):
        fig.delaxes(axes[i])

    # Add a unified legend to the last plot or outside
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.15, 0.5), ncol=2)

    plt.tight_layout()
    plt.savefig("latent_evolution_grid.png", dpi=200, bbox_inches='tight')
    report_file.close()
    
    print("\n✅ DONE!")
    print("Created 'latent_evolution_grid.png' and 'latent_analysis_report.txt'")

if __name__ == "__main__":
    main()