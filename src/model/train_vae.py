import os
import json
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast
import glob 
import re   
import csv  
import sys
from torch.utils.data import DataLoader, Subset

# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.extend([SCRIPT_DIR, MODEL_DIR, SRC_DIR])

# --- IMPORT THE SPARSE CLASSES ---
from dataset.dataset import MinecraftSparseDataset, sparse_collate_fn
from model.vae_model import Minecraft3DVAE
import config
from utils.core_utils import load_reverse_mapping

DEBUG_MODE = False  # Set to False when you want to train for real

def find_latest_checkpoint(weights_dir="weights"):
    if not os.path.exists(weights_dir):
        return None, 0
    
    checkpoints = glob.glob(os.path.join(weights_dir, "vae_epoch_*.pth"))
    if not checkpoints:
        return None, 0
    
    latest_ckpt = None
    max_epoch = 0
    
    for ckpt in checkpoints:
        match = re.search(r'vae_epoch_(\d+)\.pth', ckpt)
        if match:
            ep = int(match.group(1))
            if ep > max_epoch:
                max_epoch = ep
                latest_ckpt = ckpt
                
    return latest_ckpt, max_epoch

def get_kl_weight(epoch: int) -> float:
    return config.KL_WEIGHT_MAX * min(epoch / max(config.KL_WARMUP_EPOCHS, 1), 1.0)

def vae_loss(recon_logits, target, mu, logvar, class_weights, kl_weight):
    # Loss is now executed within the autocast context
    recon = F.cross_entropy(
        recon_logits, target, weight=class_weights, reduction="mean"
    )
    # Cast mu/logvar up to float32 explicitly for the delicate KL math
    mu_f, lv_f = mu.float(), logvar.float()
    kl = -0.5 * torch.mean(1.0 + lv_f - mu_f.pow(2) - lv_f.exp())
    total = recon + kl_weight * kl
    return total, recon, kl

def main():
    print("Initializing PyTorch CUDA Engine...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True # Hardware Acceleration ON
    
    if device.type == "cpu":
        print("WARNING: No GPU found — aborting.")
        return
    print(f"✅ Training on: {torch.cuda.get_device_name(0)}")

    _, num_classes = load_reverse_mapping(config.JSON_MAPPING)

    class_weights = torch.ones(num_classes, dtype=torch.float32, device=device)
    
    print("Loading Sparse Dataset…")
    dataset = MinecraftSparseDataset(
        csv_file="clean_prompts2.csv",
        h5_dir="Data/processed_builds/filtered_h5_48",
        air_id=18, 
    )

    if DEBUG_MODE:
        dataset = Subset(dataset, range(200)) 
        print(f"🛠️ DEBUG MODE ON: Shrinking dataset to {len(dataset)} items!")

    dataloader = DataLoader(
        dataset,
        batch_size=config.VAE_BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=8, 
        persistent_workers=True, 
        pin_memory=True,
        collate_fn=sparse_collate_fn 
    )

    print(f"Building Sparse VAE ({num_classes} block classes)…")
    model = Minecraft3DVAE(
        num_classes=num_classes,
        embed_dim=config.EMBED_DIM,
        latent_dim=config.VAE_LATENT_DIM,
        spatial_shape=config.SPATIAL_SHAPE,
    ).to(device)


    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {n_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=config.VAE_LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.VAE_EPOCHS, eta_min=1e-6
    )

    log_file = "training_metrics.csv"
    if not os.path.exists(log_file):
        with open(log_file, mode="w", newline="") as f:
            csv.writer(f).writerow(["Epoch", "Total_Loss", "Recon_Loss", "KL_Loss", "LR"])
    
    best_recon_loss = float('inf')

    latest_ckpt, saved_epoch = find_latest_checkpoint()
    start_epoch = config.START_EPOCH
    if latest_ckpt:
        print(f"\n🔄 Found existing brain! Resuming from: {latest_ckpt}")
        checkpoint = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optim_state"])
        
        start_epoch = saved_epoch
        
        for _ in range(start_epoch):
            scheduler.step()
            
        print(f"▶️ Continuing training from Epoch {start_epoch + 1}...")
    else:
        print("\n▶️ No checkpoints found. Starting training from scratch (Epoch 1)...")

    print(f"\n🚀 Training for {config.VAE_EPOCHS} epochs — Full forward pass wrapped in BF16")
    
    for epoch in range(start_epoch, config.VAE_EPOCHS):
        model.train()
        kl_weight    = get_kl_weight(epoch)
        running      = {"total": 0.0, "recon": 0.0, "kl": 0.0}
        nan_count    = 0

        for batch_idx, batch_data in enumerate(dataloader):
            coords = batch_data[0].to(device)
            features = batch_data[1].to(device)
            
            current_batch_size = int(coords[:, 0].max().item() + 1)
            
            # Memory optimization: set_to_none=True avoids keeping zeroed tensors in memory
            optimizer.zero_grad(set_to_none=True)
            
            # --- EXPANDED AMP BUBBLE ---
            # All major operations now happen in bfloat16 to maximize Tensor Core usage
            with autocast("cuda", dtype=torch.bfloat16):
                mu, logvar = model.encode(coords, features, current_batch_size)
                z          = model.reparameterize(mu, logvar)
                recon_logits = model.decode(z)

                dense_target = torch.full((current_batch_size, 48, 48, 48), fill_value=18, dtype=torch.long, device=device)            
                batch_ids = coords[:, 0].long()
                xs = coords[:, 1].long()
                ys = coords[:, 2].long()
                zs = coords[:, 3].long()
                
                dense_target[batch_ids, xs, ys, zs] = features

                loss, r_loss, kl = vae_loss(
                    recon_logits, dense_target, mu, logvar, class_weights, kl_weight
                )

            if not torch.isfinite(loss):
                print(f"  ⚠️  Non-finite loss at epoch {epoch+1} batch {batch_idx} — skipping.")
                nan_count += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running["total"] += loss.item()
            running["recon"] += r_loss.item()
            running["kl"]    += kl.item()

            if batch_idx % 100 == 0: 
                print(
                    f"Epoch [{epoch+1:>2}/{config.VAE_EPOCHS}] "
                    f"Batch [{batch_idx:>4}/{len(dataloader)}] "
                    f"| KL_w: {kl_weight:.5f} "
                    f"| Recon: {r_loss.item():.4f} "
                    f"| KL: {kl.item():.4f}"
                )

        scheduler.step()

        n = max(len(dataloader) - nan_count, 1)
        avg_total = running['total'] / n
        avg_recon = running['recon'] / n
        avg_kl = running['kl'] / n
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"\n📊 Epoch {epoch+1} summary — "
            f"recon: {avg_recon:.4f}  "
            f"kl: {avg_kl:.4f}  "
            f"lr: {current_lr:.2e}\n"
        )

        with open(log_file, mode="a", newline="") as f:
            csv.writer(f).writerow([epoch+1, avg_total, avg_recon, avg_kl, current_lr])

        os.makedirs("weights", exist_ok=True)
        ckpt = {
            "epoch":       epoch + 1,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
        }
        
        current_epoch_path = f"weights/vae_epoch_{epoch+1}.pth"
        torch.save(ckpt, current_epoch_path)
        
        if (epoch + 1) % 100 == 0:
            milestone_path = f"weights/vae_milestone_epoch_{epoch+1}.pth"
            torch.save(ckpt, milestone_path)
            print(f"🏆 Saved persistent milestone: {milestone_path}\n")
        
        old_epoch = (epoch + 1) - 5
        old_ckpt_path = f"weights/vae_epoch_{old_epoch}.pth"
        
        if os.path.exists(old_ckpt_path):
            os.remove(old_ckpt_path)
        
        if avg_recon < best_recon_loss:
            best_recon_loss = avg_recon
            torch.save(ckpt, "weights/vae_best_recon.pth")
            print(f"🌟 New best architecture learned! Saved as vae_best_recon.pth\n")
        else:
            print(f"💾 Saved rolling checkpoint: vae_epoch_{epoch+1}.pth\n")

if __name__ == "__main__":
    main()