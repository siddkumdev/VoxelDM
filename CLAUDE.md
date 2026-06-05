# VoxelDM — Claude Code Context

## Project Goal

Text prompt → valid `.litematic` Minecraft schematic using a sparse VAE + latent diffusion pipeline.

## Pipeline Overview

```
text prompt
    ↓ MiniLM (384D) + structural features (16D) = 400D conditioning
    ↓ MinecraftLatentDiT (DDPM reverse loop, CFG)
    ↓ 1024D latent
    ↓ Minecraft3DVAE decoder
    ↓ 48×48×48 voxel grid
    ↓ array_to_litematic
    .litematic file
```

## Key Files

| File | Purpose |
|------|---------|
| `src/model/config.py` | Central config — all hyperparameters and paths |
| `src/model/train_diffuser.py` | Diffusion training loop with resume logic |
| `src/model/generate_diffusion.py` | Text → .litematic generation script |
| `src/model/model/diffusion_model.py` | `MinecraftLatentDiT` architecture |
| `src/model/model/vae_model.py` | `Minecraft3DVAE` architecture |
| `src/model/extract_latents.py` | Encodes training data into `latent_dataset.pt` |
| `src/data_processing/fix_augmented_prompts.py` | Creates unique prompts per augmented variant → `clean_prompts3.csv` |
| `src/model/utils/xray_diffusiom.py` | Visual diagnostic: real vs. generated latent distributions |

## Weights

| File | Description |
|------|-------------|
| `weights/best_vae.pth` | VAE — epoch 746, ~99.5% reconstruction accuracy. **Use this one.** |
| `weights/diffusion_best.pth` | Diffusion — best checkpoint, pure state dict for generation |
| `weights/diffusion_best_resume.pth` | Diffusion — full training state (epoch, optimizer, scaler) for resuming |

## How to Run

### Resume diffusion training
```bash
python src/model/train_diffuser.py
```
Auto-detects `weights/diffusion_best_resume.pth` and continues. On Windows, set encoding first:
```bash
PYTHONIOENCODING=utf-8 python src/model/train_diffuser.py
```

### Generate a schematic
```bash
python src/model/generate_diffusion.py
```
Edit `config.PROMPTS` to change the prompt.

### Regenerate latent dataset (after changing VAE or prompts)
```bash
python src/model/extract_latents.py
```
Run `fix_augmented_prompts.py` first if using unique prompts (`clean_prompts3.csv`).

## Key Config Values

```python
SCALING_FACTOR = 1.643004   # 1/std of raw latents — computed from dataset
AIR_PENALTY    = 6.0        # subtracted from air logit at decode time
GUIDANCE_SCALE = 5.5        # CFG guidance scale
RESCALE_PHI    = 0.5        # CFG rescaling to prevent oversaturation
TEXT_DIM       = 400        # 384 MiniLM + 16 structural features
LATENT_DIM     = 1024
HIDDEN_DIM     = 1024
TIMESTEPS      = 1000
```

## Important Notes

- `torch.compile` adds `_orig_mod.` key prefix to state dicts. Both `train_diffuser.py` and `generate_diffusion.py` strip this automatically at load time.
- The VAE uses sparse convolutions (`spconv`) for the encoder. `best_vae.pth` (epoch 746) is 10× better than earlier checkpoints — always use it.
- `latent_dataset.pt` contains 17,697 samples with 70% unique text embeddings (structural features differentiate rotation variants). Full uniqueness requires running `fix_augmented_prompts.py` → `extract_latents.py` → retrain from scratch.
- On Windows, use `PYTHONIOENCODING=utf-8` to avoid CP1252 errors from tqdm emoji output.

## Current Training Status

Best diffusion MSE: **0.047644** at epoch 930 (as of 2026-06-05). Resume picks up at epoch 931.
Target: 2,000–3,000 epochs for dense, recognizable structures (≥1,500 non-air blocks per generation).
