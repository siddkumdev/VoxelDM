"""
profile_vram_granular.py — The Synchronized X-Ray Scanner
"""

import time
import torch
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer

from dataset import MinecraftSparseDataset, sparse_collate_fn
from model import Minecraft3DVAE

def get_vram_gb():
    """Returns current VRAM allocated in GB"""
    return torch.cuda.memory_allocated() / (1024**3)

def get_peak_vram_gb():
    """Returns peak VRAM allocated in GB since last reset"""
    return torch.cuda.max_memory_allocated() / (1024**3)

def main():
    device = torch.device("cuda")
    print("Loading Sparse Dataset…")
    dataset = MinecraftSparseDataset(
        csv_file="minecraft_filename_labels_final.csv",
        h5_dir="Data/processed_builds/processed_builds_final",
        air_id=18, 
    )

    dataloader = DataLoader(
        dataset, batch_size=4, shuffle=True, drop_last=True, 
        num_workers=0, pin_memory=True, collate_fn=sparse_collate_fn 
    )

    print("Loading Text Encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2').to(device)

    print("Building Model...")
    model = Minecraft3DVAE(num_classes=1185, embed_dim=64, latent_dim=1024, spatial_shape=(48, 48, 48)).to(device)  # Match train.py defaults
    model.train()
    
    print("\n" + "="*50)
    print("🔥 WARMING UP GPU (Skipping 3 batches...)")
    print("="*50)

    for batch_idx, (coords, features, prompts) in enumerate(dataloader):
        if features.shape[0] <= 1: continue 
            
        # --- WARMUP ---
        if batch_idx < 10:
            coords, features = coords.to(device), features.to(device)
            safe_prompts = [p if isinstance(p, str) else "" for p in prompts]
            text_emb = text_encoder.encode(safe_prompts, convert_to_tensor=True).to(device)
            
            with autocast("cuda", dtype=torch.bfloat16):
                mu, logvar = model.encode(coords, features, len(prompts))
                z = model.reparameterize(mu, logvar)
                recon_logits = model.decode(z, text_emb)
                dense_target = torch.full((len(prompts), 48, 48, 48), fill_value=18, dtype=torch.long, device=device)            
                dense_target[coords[:, 0].long(), coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()] = features
                loss = F.cross_entropy(recon_logits, dense_target, reduction="mean")
            loss.backward()
            continue

        # --- THE X-RAY PROFILER (Batch 4) ---
        print("\n🕵️ X-RAY DIAGNOSTICS (Tracking True Time & Memory Spikes)")
        torch.cuda.reset_peak_memory_stats() 
        baseline_vram = get_vram_gb()
        print(f"  -> Baseline (Model + Weights Loaded): {baseline_vram:.2f} GB")

        # 1. Data Loading
        coords, features = coords.to(device), features.to(device)
        safe_prompts = [p if isinstance(p, str) else "" for p in prompts]
        text_emb = text_encoder.encode(safe_prompts, convert_to_tensor=True).to(device)
        print(f"  -> After Data transferred to GPU:     {get_vram_gb():.2f} GB")

        # --- SYNC BEFORE FORWARD TIMER ---
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        with autocast("cuda", dtype=torch.bfloat16):
            # 2. Sparse Encoder
            mu, logvar = model.encode(coords, features, len(prompts))
            z = model.reparameterize(mu, logvar)
            print(f"  -> After Sparse Encoder:              {get_vram_gb():.2f} GB")

            # 3. Dense Decoder
            recon_logits = model.decode(z, text_emb)
            print(f"  -> After Dense Decoder (Logits generated): {get_vram_gb():.2f} GB")
            print(f"     [!] Peak spike during Decoder math: {get_peak_vram_gb():.2f} GB")

            # 4. Loss Calculation
            dense_target = torch.full((len(prompts), 48, 48, 48), fill_value=18, dtype=torch.long, device=device)            
            dense_target[coords[:, 0].long(), coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()] = features
            loss = F.cross_entropy(recon_logits, dense_target, reduction="mean")
            print(f"  -> After Target Prep & Loss Calc:     {get_vram_gb():.2f} GB")

        # --- SYNC BEFORE BACKWARD TIMER ---
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        # 5. Backward Pass
        loss.backward()
        print(f"  -> After Backward Pass (Grads calc'd): {get_vram_gb():.2f} GB")
        print(f"     [!] Peak spike during Backward math:{get_peak_vram_gb():.2f} GB")

        # --- SYNC END OF TIMER ---
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        print("\n⏱️ TRUE TIME PROFILER:")
        print(f"  -> Forward Pass:   {t2 - t1:.4f} seconds")
        print(f"  -> Backward Pass:  {t3 - t2:.4f} seconds")
        print(f"  -> Total Time:     {t3 - t1:.4f} seconds per house")

        print("="*50 + "\n")
        break 

if __name__ == "__main__":
    main()